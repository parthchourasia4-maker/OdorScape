# Odorscape: predicting smell from molecular structure

A graph neural network that predicts what a molecule smells like. It reproduces the
**Principal Odor Map** (Lee et al., *Science* 2023) via the open-source
[OpenPOM](https://github.com/BioMachineLearning/openpom) implementation, ported to plain PyTorch.
An interactive web app lets you explore the learned odor space and predict new molecules live.

![Odorscape screenshot](docs/screenshot.jpg)

## What it does

- **Learns an odor space.** A message-passing neural network trained on 4,983 molecules labelled with
  138 odor descriptors (GoodScents + Leffingwell). Its 256-d penultimate layer is the
  "principal odor map", where molecules that smell alike sit close together.
- **Predicts new molecules.** Enter any SMILES string to get probabilities for all 138 notes from a
  10-model ensemble, with the spread across models as uncertainty. You also see where the molecule
  lands on the map and which known molecules smell most similar.
- **Shows the evidence.** Held-out test ROC-AUC compared against a fingerprint baseline, training
  curves for every ensemble member, and a per-label ROC browser.

## Results

<!-- RESULTS:START -->
Held-out test set: 498 molecules never seen in training (iterative-stratified 80/10/10 split).
Metric: ROC-AUC averaged over all 138 odor labels.

| Model | Test ROC-AUC |
|---|---|
| Morgan fingerprint + random forest (baseline, same split) | 0.836 |
| Single MPNN (mean ± sd over 10 seeds) | 0.868 ± 0.003 |
| **10-model MPNN ensemble** | **0.878** |
| OpenPOM reported (5-fold CV, 10-model ensembles; different protocol) | 0.887 |

- The graph network beats the fingerprint baseline by +0.042 ROC-AUC.
- Ensembling adds +0.010 over a single model.
- Easiest notes (≥10 test positives): alcoholic (0.99), sulfurous (0.99), coffee (0.97), garlic (0.97), onion (0.97).
- Hardest notes: animal (0.75), musty (0.74), berry (0.73), metallic (0.70), grape (0.68).
<!-- RESULTS:END -->

## Architecture

```
SMILES ─RDKit─▶ graph (134-d atoms, 6-d bonds)
       ─▶ 5 × [edge-conditioned NNConv + GRU]          (100-d atom states)
       ─▶ atom ⊕ Σ incoming bond embeddings           (200-d)
       ─▶ Set2Set (3 steps, 2-layer LSTM)              (400-d molecule vector)
       ─▶ FFN 392 → 392 → 256  ◀── principal odor map
       ─▶ 138 sigmoid outputs
```

Loss is OpenPOM's class-imbalance-weighted multi-label cross-entropy, plus an L1+L2 weight penalty.
Optimiser is Adam (lr 1e-3, halved every 640 steps), batch size 128, 62 epochs, ensemble of 10 seeds.

### What I changed vs. the reference implementation

| | OpenPOM | This project |
|---|---|---|
| Graph library | DGL + dgl-lifesci + DeepChem | Pure PyTorch (`index_add_`, segment softmax) |
| Hardware | CUDA GPU | Windows laptop CPU: 10 models in ~1.5 h, several training in parallel |
| Interface | Tkinter demo | Web app: odor map, live prediction, evaluation dashboard |

The port replicates DeepChem's behaviour of passing raw **logits** (not sigmoid probabilities) to
the loss. Getting this detail wrong leaves validation ROC-AUC stuck near 0.55.

## Project layout

```
pom/featurize.py   RDKit → graph featurizer (134 atom / 6 bond features)
pom/model.py       MPNN-POM: NNConv, GRU, Set2Set, FFN, loss
pom/train.py       iterative-stratified split + ensemble training
pom/export.py      evaluation, RF baseline, UMAP odor map → web/data/*.json
server/app.py      FastAPI: /api/predict + serves the web app
web/               static front end (vanilla JS, canvas, RDKit.js)
openpom/           upstream repository (dataset + reference code)
```

## Run it

```bash
# Windows (Python 3.13+)
git clone https://github.com/parthchourasia4-maker/OdorScape.git
cd OdorScape
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Download the dataset used by the training pipeline
git clone https://github.com/BioMachineLearning/openpom.git   # dataset

python -m pom.train --seeds 0,1,2,3,4,5,6,7,8,9   # ~2 h on CPU (run several processes in parallel)
python -m pom.export                               # metrics, baseline, odor map
uvicorn server.app:app --port 8000                 # open http://localhost:8000
```

The `web/` folder also works as a static site (e.g. GitHub Pages). Without the API it still
supports exploring the map and looking up any dataset molecule. Only predicting new molecules
needs the server.

## Credits

- Lee, B. K. et al. "A principal odor map unifies diverse tasks in olfactory perception." *Science* 381, 999–1006 (2023).
- Barsainyan, A. A., Kumar, R., Saha, P. & Schmuker, M. *OpenPOM: Open Principal Odor Map* (2023). Dataset curation and reference implementation.

## Author

Built by **Parth Chourasia** — [GitHub](https://github.com/parthchourasia4-maker)
