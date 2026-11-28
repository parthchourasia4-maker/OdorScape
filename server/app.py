"""Odorscape API — live odor prediction with the trained MPNN-POM ensemble.

Run:  uvicorn server.app:app --port 8000      (from the project root)
Serves the web UI at /  and  POST /api/predict {"smiles": "..."}
"""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"

try:
    import json
    import pickle
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    from pom.export import load_models
    from pom.featurize import featurize
    from pom.model import GraphBatch

    torch.set_num_threads(2)
    results = json.load(open(ROOT / "web/data/results.json"))
    TASKS = results["tasks"]
    MODELS, _ = load_models(TASKS)
    INDEX = np.load(ART / "index.npz")
    MAP_MODEL = int(INDEX["best"])
    EMB = INDEX["emb"]
    EMB_N = EMB / (np.linalg.norm(EMB, axis=1, keepdims=True) + 1e-9)
    UMAP = pickle.load(open(ART / "umap.pkl", "rb"))
    MOLS = json.load(open(ROOT / "web/data/molecules.json"))
    CANON = {}
    for i, m in enumerate(MOLS):
        mol = Chem.MolFromSmiles(m["s"])
        if mol is not None:
            CANON[Chem.MolToSmiles(mol)] = i
    HAS_MODELS = True
except Exception as e:
    HAS_MODELS = False
    _load_error = str(e)

app = FastAPI(title="Odorscape API")


@app.middleware("http")
async def no_stale_assets(request, call_next):
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-cache"  # always revalidate the front end and data files
    return resp


class Query(BaseModel):
    smiles: str


@app.get("/api/health")
def health():
    if not HAS_MODELS:
        return {"ok": False, "models": 0, "error": _load_error}
    return {"ok": True, "models": len(MODELS)}


@app.post("/api/predict")
def predict(q: Query):
    if not HAS_MODELS:
        raise HTTPException(503, f"Model backend unavailable ({_load_error}). In static mode, use the map to explore all 4,983 dataset molecules.")
    smi = q.smiles.strip()
    with torch.no_grad():
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            raise HTTPException(422, "That SMILES string couldn't be parsed. Check brackets, ring numbers and atom symbols.")
        canon = Chem.MolToSmiles(mol)
        g = GraphBatch([featurize(canon)])
        probs, emb = [], None
        for i, m in enumerate(MODELS):
            p, _, e = m(g)
            probs.append(p[0].numpy())
            if i == MAP_MODEL:
                emb = e[0].numpy()
        probs = np.stack(probs)
        mean, std = probs.mean(0), probs.std(0)

        xy = UMAP["reducer"].transform(emb[None])[0]
        xy = (xy - UMAP["min"]) / (UMAP["max"] - UMAP["min"])

        sims = EMB_N @ (emb / (np.linalg.norm(emb) + 1e-9))
        known = CANON.get(canon)
        order = [int(j) for j in np.argsort(-sims) if j != known][:6]

        return {
            "smiles": canon,
            "known_index": known,
            "properties": {
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "mw": round(Descriptors.MolWt(mol), 2),
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "logp": round(Descriptors.MolLogP(mol), 2),
            },
            "predictions": [{"label": TASKS[t], "p": round(float(mean[t]), 4), "sd": round(float(std[t]), 4)}
                            for t in np.argsort(-mean)],
            "xy": [float(np.clip(xy[0], -0.05, 1.05)), float(np.clip(xy[1], -0.05, 1.05))],
            "neighbors": [{"index": j, "similarity": round(float(sims[j]), 3)} for j in order],
        }


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
