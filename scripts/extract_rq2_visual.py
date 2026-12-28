#!/usr/bin/env python3
"""Extract RQ2 visual cue features (E3-E8) for anchor windows.

For each anchor (5 offsets around anchor frame), crops are extracted from the
nearest clean annotation row for the same track (same lookup as tabular
features), then:

  E3 context-only : 3x expanded crop, focal bbox masked black, 5 frames
  E4 tight crop   : 1.2x bbox crop, 5 frames
  E5 expanded crop: 3x bbox crop, 5 frames
  E6 optical flow : Farneback flow between consecutive expanded crops (112px),
                    rendered as 3ch (magnitude, u, v), 4 pairs
  E7/E8           : derived later from E5 features (ordered vs shuffled)

Frozen ImageNet ResNet-18 (512-d) embeds each image. Per-video caches are saved
to analysis/rq2_visual_cache/{stem}.npz (resume-friendly) with global anchor row
indices; use combine script to merge.

Video decoding: ffmpeg select filter via -filter_complex_script outputs only
the needed frames (rgb24 rawvideo pipe). GPU: CUDA if available.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

_WORKER: dict = {}


def _worker_init(
    data_root: str,
    config_path: str,
    rq2_config_path: str,
    anchors_path: str,
    quality_ranges_path: str,
    cache_dir: str,
    batch_size: int,
    overwrite: bool,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(rq2_config_path, "r", encoding="utf-8") as f:
        rq2 = json.load(f)
    anchors = pd.read_parquet(anchors_path)
    bad_by_stem: dict[str, list[tuple[int, int]]] = {}
    qpath = Path(quality_ranges_path)
    if qpath.exists():
        q = pd.read_csv(qpath)
        for _, r in q.iterrows():
            bad_by_stem.setdefault(str(r["stem"]), []).append((int(r["start_frame"]), int(r["end_frame"])))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _WORKER.update(
        {
            "cfg": cfg,
            "rq2": rq2,
            "anchors": anchors,
            "bad_by_stem": bad_by_stem,
            "data_root": Path(data_root),
            "cache_dir": Path(cache_dir),
            "batch_size": batch_size,
            "overwrite": overwrite,
            "device": device,
            "model": load_model(device),
            "offsets": np.array(rq2["anchor"]["window_offsets_frames"], dtype=int),
            "global_row_by_anchor": {int(aid): i for i, aid in enumerate(anchors["anchor_id"].to_numpy())},
        }
    )


def _worker_run(stem: str) -> str:
    w = _WORKER
    extract_one_video(
        stem=stem,
        anchors_stem=w["anchors"][w["anchors"]["stem"] == stem].reset_index(drop=True),
        global_row_by_anchor=w["global_row_by_anchor"],
        data_root=w["data_root"],
        bad_ranges=w["bad_by_stem"].get(stem, []),
        offsets=w["offsets"],
        rq2=w["rq2"],
        model=w["model"],
        device=w["device"],
        cache_dir=w["cache_dir"],
        batch_size=w["batch_size"],
        overwrite=w["overwrite"],
    )
    return stem

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "primary_subset.json"
RQ2_CONFIG = ROOT / "configs" / "rq2_config.json"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(device: torch.device) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def embed_images(images: list[np.ndarray], model: nn.Module, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """images: list of RGB uint8 HxWx3 arrays (224x224). Returns float16 [N,512]."""
    if not images:
        return np.zeros((0, 512), dtype=np.float16)
    out = []
    for i in range(0, len(images), batch_size):
        arr = np.stack(images[i : i + batch_size]).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            f = model(x)
        out.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out, axis=0)


def warp_crop(frame_rgb: np.ndarray, left: float, top: float, right: float, bottom: float, out: int) -> np.ndarray:
    w = max(right - left, 1e-3)
    h = max(bottom - top, 1e-3)
    sx = w / out
    sy = h / out
    # M maps destination pixel (x, y) -> source pixel (left + sx*x, top + sy*y).
    # warpAffine expects the inverse map only when WARP_INVERSE_MAP is set;
    # without it OpenCV inverts M first and samples the wrong (mostly off-frame) region.
    M = np.array([[sx, 0.0, left], [0.0, sy, top]], dtype=np.float32)
    return cv2.warpAffine(
        frame_rgb,
        M,
        (out, out),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def make_flow_image(prev_gray: np.ndarray, next_gray: np.ndarray, scale: float = 5.0) -> np.ndarray:
    flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    mag_n = np.clip(mag / scale, 0.0, 1.0)
    u_n = np.clip((u / scale + 1.0) * 0.5, 0.0, 1.0)
    v_n = np.clip((v / scale + 1.0) * 0.5, 0.0, 1.0)
    img = np.stack([mag_n, u_n, v_n], axis=-1)
    img = (img * 255.0).round().astype(np.uint8)
    return cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)


def probe_video_frames(path: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip().split(",")[0]
    return int(out)


def build_requests_for_video(
    stem: str,
    anchors_stem: pd.DataFrame,
    ann_path: Path,
    bad_ranges: list[tuple[int, int]],
    offsets: np.ndarray,
    global_row_by_anchor: dict[int, int],
    video_frames: int | None = None,
):
    width = int(stem.split("_")[3])
    height = 1520 if width == 2688 else 1080
    df = pd.read_csv(ann_path, usecols=["frame", "track", "x1", "y1", "x2", "y2"], low_memory=False)
    df["frame"] = df["frame"].astype(np.int64)
    df["track"] = df["track"].astype(np.int64)
    bad = df["frame"].to_numpy() < 0
    for a, b in bad_ranges:
        bad |= (df["frame"].to_numpy() >= a) & (df["frame"].to_numpy() <= b)
    if video_frames is not None:
        # A few annotation rows can sit on a frame index that does not exist
        # in the encoded video (e.g. 039 has 41 rows at frame 7445 while the
        # video has frames 0..7444). Exclude them before nearest-row lookup.
        bad |= df["frame"].to_numpy() >= video_frames
    df = df.loc[~bad].sort_values(["track", "frame"], kind="stable")
    groups = {int(t): g for t, g in df.groupby("track", sort=False)}
    requests_by_frame: dict[int, list[dict]] = {}
    local_rows = []
    for _, a in anchors_stem.iterrows():
        g = groups[int(a["track"])]
        frames = g["frame"].to_numpy()
        x1 = g["x1"].to_numpy(dtype=float)
        y1 = g["y1"].to_numpy(dtype=float)
        x2 = g["x2"].to_numpy(dtype=float)
        y2 = g["y2"].to_numpy(dtype=float)
        targets = int(a["anchor_frame"]) + offsets
        pos = np.searchsorted(frames, targets)
        p0 = np.clip(pos - 1, 0, len(frames) - 1)
        p1 = np.clip(pos, 0, len(frames) - 1)
        d0 = np.abs(frames[p0] - targets)
        d1 = np.abs(frames[p1] - targets)
        idx = np.where(d1 < d0, p1, p0)
        gap = np.where(d1 < d0, d1, d0)
        anchor_local = min(max(int(np.searchsorted(frames, int(a["anchor_frame"]))), 0), len(frames) - 1)
        idx = np.where(gap > 15, anchor_local, idx)
        row = global_row_by_anchor[int(a["anchor_id"])]
        local_rows.append(row)
        for oi, (fi, r) in enumerate(zip(frames[idx], idx)):
            actual_frame = int(fi)
            req = {
                "anchor_row": int(row),
                "offset_idx": int(oi),
                "x1": float(x1[r]),
                "y1": float(y1[r]),
                "x2": float(x2[r]),
                "y2": float(y2[r]),
                "width": width,
                "height": height,
            }
            requests_by_frame.setdefault(actual_frame, []).append(req)
    return requests_by_frame, np.array(local_rows, dtype=np.int64)


def iter_selected_frames(video_path: Path, frames_sorted: list[int], width: int, height: int):
    """Yield RGB uint8 frames from ffmpeg for exactly frames_sorted (ascending)."""
    expr = "+".join(f"eq(n\\,{int(f)})" for f in frames_sorted)
    graph = f"[0:v]select='{expr}',setpts=N/FRAME_RATE/TB[out]"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(graph)
        filter_path = tf.name
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-filter_complex_script", filter_path,
        "-map", "[out]", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    errors = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=width * height * 3)
    nbytes = width * height * 3
    try:
        for f in frames_sorted:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                errors.seek(0)
                err = errors.read(500).decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg ended early at frame {f}: {err[:500]}")
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
            yield f, frame
        proc.stdout.close()
        rc = proc.wait()
        errors.seek(0)
        err = errors.read(500).decode("utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}: {err[:500]}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        errors.close()
        Path(filter_path).unlink(missing_ok=True)


def extract_one_video(
    stem: str,
    anchors_stem: pd.DataFrame,
    global_row_by_anchor: dict[int, int],
    data_root: Path,
    bad_ranges: list[tuple[int, int]],
    offsets: np.ndarray,
    rq2: dict,
    model: nn.Module,
    device: torch.device,
    cache_dir: Path,
    batch_size: int = 128,
    overwrite: bool = False,
) -> None:
    out_path = cache_dir / f"{stem}.npz"
    if out_path.exists() and not overwrite:
        print("skip existing", out_path.name, flush=True)
        return
    t0 = time.time()
    width = int(stem.split("_")[3])
    height = 1520 if width == 2688 else 1080
    video_path = data_root / "videos" / f"{stem}.mp4"
    try:
        video_frames = probe_video_frames(video_path)
    except Exception as exc:  # pragma: no cover - fallback if ffprobe is unavailable
        print(f"warning: ffprobe failed for {stem}: {exc}", flush=True)
        video_frames = None
    requests_by_frame, local_rows = build_requests_for_video(
        stem, anchors_stem, data_root / "annotations" / f"{stem}.csv", bad_ranges, offsets, global_row_by_anchor,
        video_frames=video_frames,
    )
    frames_sorted = sorted(requests_by_frame.keys())
    n_video = len(local_rows)
    n_off = len(offsets)
    E3 = np.zeros((len(anchors_stem), n_off, 512), dtype=np.float16)
    E4 = np.zeros((len(anchors_stem), n_off, 512), dtype=np.float16)
    E5 = np.zeros((len(anchors_stem), n_off, 512), dtype=np.float16)
    E6 = np.zeros((len(anchors_stem), n_off - 1, 512), dtype=np.float16)
    row_to_local = {int(r): i for i, r in enumerate(local_rows)}
    gray_cache = None if rq2.get("e5_only", False) else np.zeros((len(anchors_stem), n_off, 112, 112), dtype=np.uint8)

    e5_only = rq2.get("e5_only", False)
    tight_scale = float(rq2["crops"]["tight_scale"])
    expanded_scale = float(rq2["crops"]["expanded_scale"])
    out_size = int(rq2["crops"]["output_size"])
    context_mask = bool(rq2["crops"].get("context_mask_focal", True))

    q_e3, q_e4, q_e5 = [], [], []
    meta_e3, meta_e4, meta_e5 = [], [], []
    processed_frames = 0

    def flush():
        nonlocal q_e3, q_e4, q_e5, meta_e3, meta_e4, meta_e5
        if not q_e5:
            return
        f3 = embed_images(q_e3, model, device, batch_size)
        f4 = embed_images(q_e4, model, device, batch_size)
        f5 = embed_images(q_e5, model, device, batch_size)
        for (loc, oi), vec in zip(meta_e3, f3):
            E3[loc, oi] = vec
        for (loc, oi), vec in zip(meta_e4, f4):
            E4[loc, oi] = vec
        for (loc, oi), vec in zip(meta_e5, f5):
            E5[loc, oi] = vec
        q_e3, q_e4, q_e5 = [], [], []
        meta_e3, meta_e4, meta_e5 = [], [], []

    for f, frame in iter_selected_frames(video_path, frames_sorted, width, height):
        processed_frames += 1
        for req in requests_by_frame[f]:
            loc = row_to_local[req["anchor_row"]]
            oi = req["offset_idx"]
            x1, y1, x2, y2 = req["x1"], req["y1"], req["x2"], req["y2"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = (x2 - x1) * width, (y2 - y1) * height
            if not e5_only:
                tw, th = max(bw * tight_scale, 2.0), max(bh * tight_scale, 2.0)
                tight = warp_crop(frame, (cx * width) - tw / 2, (cy * height) - th / 2, (cx * width) + tw / 2, (cy * height) + th / 2, out_size)
            # expanded crop
            ew, eh = max(bw * expanded_scale, 4.0), max(bh * expanded_scale, 4.0)
            el = cx * width - ew / 2
            et = cy * height - eh / 2
            er = cx * width + ew / 2
            eb = cy * height + eh / 2
            expanded = warp_crop(frame, el, et, er, eb, out_size)
            q_e5.append(expanded)
            meta_e5.append((loc, oi))
            if e5_only:
                if len(q_e5) >= batch_size:
                    flush()
                continue
            if context_mask:
                mx0 = int(np.clip(((x1 * width) - el) / max(er - el, 1e-6) * out_size, 0, out_size))
                mx1 = int(np.clip(np.ceil(((x2 * width) - el) / max(er - el, 1e-6) * out_size), 0, out_size))
                my0 = int(np.clip(((y1 * height) - et) / max(eb - et, 1e-6) * out_size, 0, out_size))
                my1 = int(np.clip(np.ceil(((y2 * height) - et) / max(eb - et, 1e-6) * out_size), 0, out_size))
                masked = expanded.copy()
                masked[my0:my1, mx0:mx1] = 0
            else:
                masked = expanded
            q_e3.append(masked)
            q_e4.append(tight)
            meta_e3.append((loc, oi))
            meta_e4.append((loc, oi))
            # gray expanded crop for flow (from expanded image)
            gray_cache[loc, oi] = cv2.cvtColor(cv2.resize(expanded, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            if len(q_e5) >= batch_size:
                flush()
        if processed_frames % 500 == 0:
            print(f"  {stem}: frame {processed_frames}/{len(frames_sorted)} elapsed {time.time()-t0:.0f}s", flush=True)
    flush()
    if e5_only:
        if not np.isfinite(E5).all() or not E5.any(axis=2).all():
            raise ValueError(f"Invalid E5 embeddings for {stem}")
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez(tmp, anchor_row=local_rows, E5=E5)
        tmp.replace(out_path)
        print(f"done {stem}: anchors={len(E5)}", flush=True)
        return
    # optical flow features per anchor
    flow_imgs, flow_meta = [], []
    for loc in range(len(anchors_stem)):
        for k in range(n_off - 1):
            flow_imgs.append(make_flow_image(gray_cache[loc, k], gray_cache[loc, k + 1], scale=5.0))
            flow_meta.append((loc, k))
            if len(flow_imgs) >= batch_size:
                feats = embed_images(flow_imgs, model, device, batch_size)
                for (l, kk), vec in zip(flow_meta, feats):
                    E6[l, kk] = vec
                flow_imgs, flow_meta = [], []
    if flow_imgs:
        feats = embed_images(flow_imgs, model, device, batch_size)
        for (l, kk), vec in zip(flow_meta, feats):
            E6[l, kk] = vec

    np.savez(
        out_path,
        anchor_row=local_rows,
        E3=E3, E4=E4, E5=E5, E6=E6,
    )
    print(f"done {stem}: anchors={len(anchors_stem)} frames={processed_frames} elapsed={time.time()-t0:.0f}s -> {out_path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "big-broiler")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--rq2-config", type=Path, default=RQ2_CONFIG)
    parser.add_argument("--anchors", type=Path, default=ROOT / "analysis" / "rq2_anchors.parquet")
    parser.add_argument("--quality-ranges", type=Path, default=ROOT / "analysis" / "video_quality_bad_ranges.csv")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "analysis" / "rq2_visual_cache")
    parser.add_argument("--stems", nargs="*", default=None, help="Optional subset of stems (for tests/resume)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.rq2_config, "r", encoding="utf-8") as f:
        rq2 = json.load(f)
    offsets = np.array(rq2["anchor"]["window_offsets_frames"], dtype=int)
    anchors = pd.read_parquet(args.anchors)
    stems = [s for age in sorted(cfg["stems_by_age"], key=int) for s in cfg["stems_by_age"][age]]
    if args.stems:
        stems = [s for s in stems if s in set(args.stems)]

    bad_by_stem: dict[str, list[tuple[int, int]]] = {}
    if args.quality_ranges.exists():
        q = pd.read_csv(args.quality_ranges)
        for _, r in q.iterrows():
            bad_by_stem.setdefault(str(r["stem"]), []).append((int(r["start_frame"]), int(r["end_frame"])))

    # resume-friendly: only run stems whose cache is missing unless overwrite
    if not args.overwrite:
        todo = [s for s in stems if not (args.cache_dir / f"{s}.npz").exists()]
        skipped = [s for s in stems if s not in todo]
        if skipped:
            print("skip existing caches:", len(skipped), flush=True)
        stems = todo
    if not stems:
        print("all caches already exist")
        return

    global_row_by_anchor = {int(aid): i for i, aid in enumerate(anchors["anchor_id"].to_numpy())}
    if args.workers > 1 and len(stems) > 1:
        print(f"starting {args.workers} workers for {len(stems)} stems", flush=True)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_init,
            initargs=(
                str(args.data_root),
                str(args.config),
                str(args.rq2_config),
                str(args.anchors),
                str(args.quality_ranges),
                str(args.cache_dir),
                args.batch_size,
                args.overwrite,
            ),
        ) as ex:
            for done in ex.map(_worker_run, stems):
                print("worker finished", done, flush=True)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(device)
        print("device", device, "anchors", len(anchors), "stems", len(stems), flush=True)
        for stem in stems:
            extract_one_video(
                stem=stem,
                anchors_stem=anchors[anchors["stem"] == stem].reset_index(drop=True),
                global_row_by_anchor=global_row_by_anchor,
                data_root=args.data_root,
                bad_ranges=bad_by_stem.get(stem, []),
                offsets=offsets,
                rq2=rq2,
                model=model,
                device=device,
                cache_dir=args.cache_dir,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
