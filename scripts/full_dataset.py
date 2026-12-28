"""Prepare the labelled Big Broiler v1 release for a video-disjoint GRU experiment."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALL = ROOT / "analysis" / "all102"


def inventory(root):
    if not (root / "dataset_manifest.csv").is_file():
        root = root / "big-broiler"
    manifest = pd.read_csv(root / "dataset_manifest.csv")
    ids = manifest.video_id
    if len(ids) != 102 or set(ids) != set(range(102)) or not manifest.stem.is_unique:
        raise ValueError("Expected Big Broiler v1 video IDs 000 through 101 exactly once")
    if not manifest.video_fps.eq(25).all():
        raise ValueError("RQ2 offsets require 25 fps")
    for row in manifest.itertuples():
        stem = row.stem
        if (Path(stem).name != stem or int(stem.split("_")[2]) != row.age
                or not stem.startswith(f"{row.video_id:03d}_")):
            raise ValueError(stem)
        for folder, ext in (("annotations", ".csv"), ("videos", ".mp4")):
            path = root / folder / (stem + ext)
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
    manifest["split"] = np.select([ids >= 92, ids.between(49, 53)],
                                  ["test", "validation"], default="train")
    return root, manifest.sort_values("video_id")


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script),
                    *map(str, args)], check=True)


def prepare(args):
    root, manifest = inventory(args.data_root)
    print(root, manifest.split.value_counts().to_dict(), flush=True)
    for exe in ("ffprobe", "ffmpeg"):
        if not shutil.which(exe):
            raise FileNotFoundError(exe)
    if args.check_only:
        return
    ALL.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(ALL / "splits.csv", index=False)
    cfg = ALL / "all_videos.json"
    config = {"stems_by_age": {str(age): g.stem.tolist()
                               for age, g in manifest.groupby("age")}}
    cfg.write_text(json.dumps(config, indent=2))
    rq = json.loads((ROOT / "configs/rq2_config.json").read_text(encoding="utf8"))
    rq["e5_only"] = True
    rq_path = ALL / "e5.json"
    rq_path.write_text(json.dumps(rq, indent=2))
    common = ["--config", cfg, "--data-root", root]
    quality = ALL / "video_quality_bad_ranges.csv"
    anchors = ALL / "rq2_anchors.parquet"
    cache = ALL / "e5_cache"
    # Only reuse caches from an unchanged dataset and preprocessing setup.
    sources = [root / folder / (s + suffix) for s in manifest.stem
               for folder, suffix in (("videos", ".mp4"), ("annotations", ".csv"))]
    state = json.dumps([config, rq, [[p.stat().st_size, p.stat().st_mtime_ns]
                                     for p in sources]])
    stamp = ALL / "inputs.json"
    if stamp.exists() and stamp.read_text() != state and not args.rebuild:
        raise ValueError("Dataset or settings changed. Re-run with --rebuild.")
    if args.rebuild or not stamp.exists():
        stamp.unlink(missing_ok=True)
        run("video_quality_scan.py", *common, "--out-dir", ALL, "--workers", args.workers)
        run("build_rq2_anchors.py", *common, "--out-dir", ALL, "--quality-ranges", quality)
        # Invalidate prior embeddings before marking the new inputs ready.
        for stem in manifest.stem:
            (cache / (stem + ".npz")).unlink(missing_ok=True)
        stamp.write_text(state)
    a = pd.read_parquet(anchors)
    if set(a.stem) != set(manifest.stem) or not np.array_equal(a.anchor_id, np.arange(len(a))):
        raise ValueError("Expected anchors for every video with contiguous IDs")
    run("extract_rq2_visual.py", *common, "--anchors", anchors, "--quality-ranges", quality,
        "--cache-dir", cache, "--rq2-config", rq_path, "--batch-size", args.batch_size,
        "--workers", args.workers)
    x = np.empty((len(a), 5, 512), dtype=np.float16)
    for stem, group in a.groupby("stem"):
        with np.load(cache / (stem + ".npz")) as z:
            if not np.array_equal(z["anchor_row"], group.index):
                raise ValueError(f"Stale cache for {stem}. Re-run with --rebuild.")
            x[group.index] = z["E5"]
    a["split"] = a.stem.map(manifest.set_index("stem").split)
    return a, x
