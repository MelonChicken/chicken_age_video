"""Validation-selected GRU training for the full release. No test inputs here."""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn


class ActionGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(128, 64, batch_first=True)
        self.head = nn.Linear(64, 7)

    def forward(self, x):
        return self.head(self.rnn(x)[1][-1])


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.inference_mode()
def predict(model, x, batch_size):
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(batch.to(device)).cpu()
                      for batch in torch.as_tensor(x).split(batch_size)])


def write_history(folder, history, best_epoch):
    df = pd.DataFrame(history)
    df.to_csv(folder / "history.csv", index=False)
    # Standalone SVG, including on servers without matplotlib.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="440" '
           'viewBox="0 0 800 440" font-family="sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>']
    def xpos(epoch):
        return 65 + (epoch - 1) * 700 / max(1, len(df) - 1)

    for top, keys, ceiling in [(46, ["train_loss", "val_loss"],
                                max(0.01, df[["train_loss", "val_loss"]].max().max() * 1.05)),
                               (253, ["val_macro_f1"], 1.0)]:
        for i in range(5):
            y = top + i * 35
            svg.append(f'<path d="M65 {y}h700" stroke="#dde3ec"/>'
                       f'<text x="8" y="{y+4}">{ceiling*(4-i)/4:.3f}</text>')
        svg.append(f'<path d="M{xpos(best_epoch)} {top}v140" stroke="#07805c" stroke-dasharray="4 3"/>')
        for j, key in enumerate(keys):
            color = ["#2154ac", "#bf4912"][j]
            svg.append(f'<text x="{65+150*j}" y="{top-15}" fill="{color}">{key}</text>')
            pts = [(xpos(e), top + 140 * (1 - v / ceiling)) for e, v in zip(df.epoch, df[key])]
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x, y in pts:
                svg.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{color}"/>')
    for e in range(1, len(df)+1, max(1, (len(df)+9)//10)):
        svg.append(f'<text x="{xpos(e)}" y="415" text-anchor="middle">{e}</text>')
    svg.append(f'<text x="600" y="31" fill="#07805c">Best epoch: {best_epoch}</text>'
               '<text x="390" y="435">Epoch</text></svg>')
    (folder / "curves.svg").write_text("\n".join(svg), encoding="utf8")


def train_selected(x, y, val_x, val_y, folder, config, device, resume):
    folder.mkdir(exist_ok=True, parents=True)
    last = folder / "last.pt"
    batch = config["batch_size"]
    torch.manual_seed(config["seed"])
    model = ActionGRU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    x = torch.as_tensor(x)
    target = torch.as_tensor(y, dtype=torch.long)
    weights = torch.bincount(target, minlength=7).clamp_min(1).float().reciprocal()
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    history, best = [], None
    if resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(f"Incompatible checkpoint {last}. Check data and training options.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        torch.set_rng_state(state["rng"])
        print(folder.name, "restored epoch", len(history), flush=True)

    for epoch in range(len(history)+1, config["epochs"]+1):
        if best and len(history) - best["epoch"] >= config["patience"]:
            break
        model.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(y)).split(batch):
            labels = target[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[idx].to(device)), labels)
            loss.backward()
            opt.step()
            total += loss.detach() * criterion.weight[labels].sum()
        train_loss = float(total.cpu() / weights[target].sum())
        logits = predict(model, val_x, batch)
        val_loss = float(nn.functional.cross_entropy(logits, torch.as_tensor(val_y), weight=weights))
        score = float(f1_score(val_y, logits.argmax(1).numpy(), average="macro",
                               labels=list(range(6)), zero_division=0))
        if not np.isfinite([train_loss, val_loss, score]).all():
            raise ValueError("Non-finite training metrics")
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_macro_f1=score))
        if best is None or score > best["score"]:
            best = dict(epoch=epoch, score=score, model=deepcopy(model.state_dict()), config=config)
            save_checkpoint(folder / "best.pt", best)
        # The GRU has no dropout. Only CPU minibatch permutations consume RNG after init.
        save_checkpoint(last, dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                                   best=best, history=history, rng=torch.get_rng_state()))
        write_history(folder, history, best["epoch"])
        print(f"{folder.name} epoch={epoch} train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
              f"val_macro_f1={score:.5f} best={best['epoch']}", flush=True)

    # Repair derived outputs even if interrupted immediately after writing last.pt.
    save_checkpoint(folder / "best.pt", best)
    write_history(folder, history, best["epoch"])
    model.load_state_dict(best["model"])
    return model, best["epoch"], len(history)
