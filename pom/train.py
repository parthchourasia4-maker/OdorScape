"""Train an ensemble of MPNN-POM models on the curated GoodScents + Leffingwell dataset.

Usage:  python -m pom.train --n-models 10 --epochs 62
Outputs go to artifacts/: model checkpoints, split indices and a training log.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from skmultilearn.model_selection import IterativeStratification

from .featurize import featurize
from .model import DEFAULT_CONFIG, GraphBatch, MPNNPOM, pom_loss, regularization

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "openpom/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
OUT = ROOT / "artifacts"


def load_data():
    df = pd.read_csv(DATA)
    tasks = [c for c in df.columns if c not in ("nonStereoSMILES", "descriptors")]
    graphs, keep = [], []
    for i, s in enumerate(df["nonStereoSMILES"]):
        try:
            graphs.append(featurize(s))
            keep.append(i)
        except ValueError:
            pass
    df = df.iloc[keep].reset_index(drop=True)
    return df, tasks, graphs, df[tasks].to_numpy(np.float32)


def iterative_split(y, seed=0):
    """80/10/10 split with 2nd-order iterative stratification (as in the paper/OpenPOM)."""
    X = np.arange(len(y)).reshape(-1, 1)
    s1 = IterativeStratification(n_splits=2, order=2, sample_distribution_per_fold=[0.2, 0.8])
    train, other = next(s1.split(X, y))
    s2 = IterativeStratification(n_splits=2, order=2, sample_distribution_per_fold=[0.5, 0.5])
    a, b = next(s2.split(X[other], y[other]))
    return np.sort(train), np.sort(other[a]), np.sort(other[b])


def macro_auroc(y, p):
    scores = [roc_auc_score(y[:, t], p[:, t]) for t in range(y.shape[1]) if 0 < y[:, t].sum() < len(y)]
    return float(np.mean(scores))


@torch.no_grad()
def predict(model, graphs, device, bs=512):
    model.eval()
    probs, embs = [], []
    for i in range(0, len(graphs), bs):
        p, _, e = model(GraphBatch(graphs[i:i + bs], device))
        probs.append(p.cpu())
        embs.append(e.cpu())
    return torch.cat(probs).numpy(), torch.cat(embs).numpy()


def train_one(graphs, y, tr, va, task_w, args, seed, device, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MPNNPOM(y.shape[1], **DEFAULT_CONFIG).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # DeepChem ExponentialDecay(staircase): halve the LR every 640 optimizer steps
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=640, gamma=0.5)
    yt = torch.from_numpy(y).to(device)
    hist = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            if len(idx) < 2:
                continue
            _, logits, _ = model(GraphBatch([graphs[j] for j in idx], device))
            loss = pom_loss(logits, yt[idx], task_w) + regularization(model)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        pv, _ = predict(model, [graphs[j] for j in va], device)
        va_auc = macro_auroc(y[va], pv)
        hist.append({"epoch": epoch, "loss": tot / nb, "valid_auroc": va_auc})
        log(f"  seed {seed} epoch {epoch:3d}  loss {tot / nb:8.3f}  valid AUROC {va_auc:.4f}")
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9", help="comma-separated model seeds")
    ap.add_argument("--epochs", type=int, default=62)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    (OUT / "models").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    df, tasks, graphs, y = load_data()
    split_file = OUT / "split.npz"
    if split_file.exists():  # all ensemble members share one fixed split
        sp = np.load(split_file)
        tr, va, te = sp["train"], sp["valid"], sp["test"]
    else:
        np.random.seed(0)  # skmultilearn breaks ties with the global RNG
        tr, va, te = iterative_split(y)
        np.savez(split_file, train=tr, valid=va, test=te)
    print(f"{len(df)} molecules, {len(tasks)} odor labels | train {len(tr)} valid {len(va)} test {len(te)}", flush=True)

    counts = y[tr].sum(0)
    task_w = torch.log1p(torch.tensor(counts / counts.max(), dtype=torch.float32)).to(device)

    for seed in [int(s) for s in args.seeds.split(",")]:
        t0 = time.time()
        model, hist = train_one(graphs, y, tr, va, task_w, args, seed=seed, device=device,
                                log=lambda s: print(s, flush=True))
        torch.save({"state_dict": model.state_dict(), "config": DEFAULT_CONFIG, "tasks": tasks},
                   OUT / "models" / f"model_{seed}.pt")
        pt, _ = predict(model, [graphs[j] for j in te], device)
        score = macro_auroc(y[te], pt)
        json.dump({"seed": seed, "history": hist, "test_auroc": score, "seconds": time.time() - t0,
                   "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr},
                  open(OUT / "models" / f"model_{seed}.json", "w"), indent=1)
        print(f"model {seed}: test AUROC {score:.4f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
