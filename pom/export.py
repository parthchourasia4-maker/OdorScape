"""Evaluate the trained ensemble and export everything the web UI needs.

Usage:  python -m pom.export
Writes  web/data/results.json  (metrics, curves, per-label scores, baselines)
        web/data/molecules.json (map coordinates, labels, predictions for all molecules)
        artifacts/umap.pkl, artifacts/index.npz (used by the live-prediction server)
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .model import MPNNPOM
from .train import OUT, ROOT, load_data, macro_auroc, predict

WEB = ROOT / "web" / "data"

# Coarse odor families, used only to colour the map.
FAMILIES = {
    "fruity": ["fruity", "apple", "apricot", "banana", "berry", "black currant", "cherry", "grape", "melon", "peach",
               "pear", "pineapple", "plum", "raspberry", "strawberry", "tropical", "juicy", "ripe", "fruit skin", "coconut"],
    "citrus": ["citrus", "lemon", "orange", "grapefruit", "bergamot", "aldehydic", "clean", "soapy", "waxy", "fresh", "ozone"],
    "floral": ["floral", "rose", "jasmin", "lily", "muguet", "violet", "geranium", "hyacinth", "lavender", "orangeflower",
               "orris", "chamomile", "hawthorn", "powdery", "honey"],
    "green": ["green", "grassy", "leafy", "herbal", "cucumber", "vegetable", "hay", "tea", "weedy", "celery", "tomato",
              "mint", "cooling", "camphoreous", "pine", "terpenic", "fresh"],
    "woody": ["woody", "cedar", "sandalwood", "vetiver", "amber", "musk", "earthy", "mushroom", "musty", "tobacco",
              "leathery", "smoky", "dry", "balsamic", "animal"],
    "sweet": ["sweet", "vanilla", "caramellic", "creamy", "buttery", "milky", "dairy", "lactonic", "coumarinic",
              "chocolate", "cocoa", "almond", "anisic", "cinnamon", "spicy", "clove", "warm", "coffee", "nutty", "hazelnut", "malty"],
    "savory": ["sulfurous", "alliaceous", "garlic", "onion", "cabbage", "meaty", "beefy", "savory", "roasted", "burnt",
               "popcorn", "potato", "cooked", "fishy", "cheesy", "sweaty", "fatty", "oily", "radish", "gassy", "metallic"],
    "ethereal": ["ethereal", "alcoholic", "winey", "brandy", "cognac", "rummy", "fermented", "solvent", "pungent",
                 "sharp", "sour", "phenolic", "medicinal", "ketonic", "bitter", "odorless", "natural", "aromatic", "cortex"],
}


def label_family(tasks):
    fam = {}
    for f, labels in FAMILIES.items():
        for l in labels:
            fam.setdefault(l, f)
    return {t: fam.get(t, "ethereal") for t in tasks}


def load_models(tasks, device="cpu"):
    models, metas = [], []
    for ck in sorted((OUT / "models").glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        ckpt = torch.load(ck, map_location=device)
        m = MPNNPOM(len(tasks), **ckpt["config"]).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
        metas.append(json.load(open(ck.with_suffix(".json"))))
    return models, metas


def morgan(smiles, n=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n)
    return np.stack([gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32) for s in smiles])


def r(x, d=4):
    return float(round(float(x), d))


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    df, tasks, graphs, y = load_data()
    split = np.load(OUT / "split.npz")
    tr, va, te = split["train"], split["valid"], split["test"]
    models, metas = load_models(tasks)
    print(f"loaded {len(models)} models")

    # ---- ensemble predictions on every molecule
    all_probs, all_embs = [], []
    for m in models:
        p, e = predict(m, graphs, "cpu")
        all_probs.append(p)
        all_embs.append(e)
    all_probs = np.stack(all_probs)            # [M, N, T]
    ens = all_probs.mean(0)                    # [N, T]

    per_model = [macro_auroc(y[te], all_probs[i][te]) for i in range(len(models))]
    ens_auc = macro_auroc(y[te], ens[te])
    ens_curve = [macro_auroc(y[te], all_probs[:k + 1, te].mean(0)) for k in range(len(models))]

    per_label = []
    for t, name in enumerate(tasks):
        yt, pt = y[te, t], ens[te, t]
        if 0 < yt.sum() < len(yt):
            fpr, tpr, _ = roc_curve(yt, pt)
            idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int))
            per_label.append({"label": name, "auroc": r(roc_auc_score(yt, pt)), "auprc": r(average_precision_score(yt, pt)),
                              "n_test_pos": int(yt.sum()), "n_total": int(y[:, t].sum()),
                              "roc": [[r(fpr[i], 3), r(tpr[i], 3)] for i in idx]})
    print(f"ensemble test AUROC {ens_auc:.4f}  (single models {np.mean(per_model):.4f} ± {np.std(per_model):.4f})")

    # ---- baseline: Morgan count fingerprints + random forest, same split
    print("training Morgan-fingerprint random-forest baseline...")
    X = morgan(df["nonStereoSMILES"])
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, min_samples_leaf=1)
    rf.fit(X[tr], y[tr])
    rf_p = np.stack([pp[:, 1] if pp.shape[1] == 2 else np.zeros(len(te)) for pp in rf.predict_proba(X[te])], 1)
    rf_auc = macro_auroc(y[te], rf_p)
    print(f"RF baseline test AUROC {rf_auc:.4f}")

    # ---- odor map: UMAP of the POM embedding of the best-on-validation model
    best = int(np.argmax([mt["history"][-1]["valid_auroc"] for mt in metas]))
    emb = all_embs[best]
    import umap
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="cosine", random_state=7)
    xy = reducer.fit_transform(emb)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    pickle.dump({"reducer": reducer, "min": reducer.embedding_.min(0), "max": reducer.embedding_.max(0)},
                open(OUT / "umap.pkl", "wb"))
    np.savez(OUT / "index.npz", emb=emb, best=best)

    fam = label_family(tasks)
    fam_names = list(FAMILIES)
    split_of = np.empty(len(df), dtype=object)
    split_of[tr], split_of[va], split_of[te] = "train", "valid", "test"
    mols = []
    for i, s in enumerate(df["nonStereoSMILES"]):
        labels = np.flatnonzero(y[i]).tolist()
        # dominant family = family with highest summed label count (fallback: top prediction)
        fc = {}
        for l in labels:
            fc[fam[tasks[l]]] = fc.get(fam[tasks[l]], 0) + 1
        f = max(fc, key=fc.get) if fc else fam[tasks[int(ens[i].argmax())]]
        top = np.argsort(-ens[i])[:6]
        mols.append({"s": s, "x": r(xy[i, 0]), "y": r(xy[i, 1]), "f": fam_names.index(f), "l": labels,
                     "p": [[int(t), r(ens[i, t], 3)] for t in top], "sp": {"train": "tr", "valid": "va", "test": "te"}[split_of[i]]})

    results = {
        "dataset": {"name": "Curated GoodScents + Leffingwell (OpenPOM)", "n_molecules": len(df), "n_labels": len(tasks),
                    "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
                    "label_counts": {t: int(y[:, i].sum()) for i, t in enumerate(tasks)}},
        "tasks": tasks, "families": fam_names, "label_family": fam,
        "metrics": {"ensemble_auroc": r(ens_auc), "single_auroc_mean": r(np.mean(per_model)),
                    "single_auroc_std": r(np.std(per_model)), "per_model_auroc": [r(a) for a in per_model],
                    "ensemble_size_curve": [r(a) for a in ens_curve], "rf_baseline_auroc": r(rf_auc),
                    "reference": {"openpom_5fold_cv": 0.8872}},  # from the OpenPOM README benchmark table
        "per_label": sorted(per_label, key=lambda d: -d["auroc"]),
        "histories": [mt["history"] for mt in metas],
        "train_seconds_per_model": r(np.mean([mt["seconds"] for mt in metas]), 1),
        "config": metas[0] | {"history": None},
        "map_model": best,
    }
    json.dump(results, open(WEB / "results.json", "w"), separators=(",", ":"))
    json.dump(mols, open(WEB / "molecules.json", "w"), separators=(",", ":"))
    print("wrote", WEB / "results.json", WEB / "molecules.json")
    update_readme(results)


def update_readme(res):
    m, d = res["metrics"], res["dataset"]
    n = len(m["per_model_auroc"])
    pl = res["per_label"]
    robust = [x for x in pl if x["n_test_pos"] >= 10]
    best = ", ".join(f"{x['label']} ({x['auroc']:.2f})" for x in robust[:5])
    worst = ", ".join(f"{x['label']} ({x['auroc']:.2f})" for x in robust[-5:])
    block = f"""Held-out test set: {d['n_test']} molecules never seen in training (iterative-stratified 80/10/10 split).
Metric: ROC-AUC averaged over all {d['n_labels']} odor labels.

| Model | Test ROC-AUC |
|---|---|
| Morgan fingerprint + random forest (baseline, same split) | {m['rf_baseline_auroc']:.3f} |
| Single MPNN (mean ± sd over {n} seeds) | {m['single_auroc_mean']:.3f} ± {m['single_auroc_std']:.3f} |
| **{n}-model MPNN ensemble** | **{m['ensemble_auroc']:.3f}** |
| OpenPOM reported (5-fold CV, 10-model ensembles; different protocol) | {m['reference']['openpom_5fold_cv']:.3f} |

- The graph network beats the fingerprint baseline by {m['ensemble_auroc'] - m['rf_baseline_auroc']:+.3f} ROC-AUC.
- Ensembling adds {m['ensemble_auroc'] - m['single_auroc_mean']:+.3f} over a single model.
- Easiest notes (≥10 test positives): {best}.
- Hardest notes: {worst}.
"""
    readme = ROOT / "README.md"
    txt = readme.read_text()
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in txt and b in txt:
        txt = txt[:txt.index(a) + len(a)] + "\n" + block + txt[txt.index(b):]
        readme.write_text(txt)
        print("updated README results")


if __name__ == "__main__":
    main()
