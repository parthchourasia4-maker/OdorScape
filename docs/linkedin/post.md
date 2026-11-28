Can a neural network smell? 👃

We can predict a molecule's boiling point or toxicity from its structure. Smell has always been harder: two molecules that look almost identical can smell completely different, and two that look nothing alike can both smell of vanilla.

In 2023, a team led by Brian K. Lee and Alexander Wiltschko published a paper in Science, "A Principal Odor Map", showing that a graph neural network can learn a map of smell. On that map, molecules that smell alike sit close together. I wanted to understand how it works, so I rebuilt it from the ground up and trained it on my laptop.

🧪 What I built: Odorscape
• You type in any molecule and it predicts how it smells across 138 descriptors: fruity, musky, garlic, vanilla and more
• It shows where the molecule lands on a map of ~5,000 perfumery molecules, and which known molecules smell most similar
• Diacetyl, the molecule behind the smell of butter, was held out of training entirely. The model still predicted "caramellic, sweet, buttery, creamy", which matches 4 of the 5 notes perfumers assigned it, and its nearest neighbours on the map are all other buttery molecules

📊 Results (on 498 molecules the model never saw during training)
• 10-model ensemble: 0.878 ROC-AUC averaged across 138 odor labels
• Classic fingerprint + random-forest baseline: 0.836
• The open-source reference implementation (OpenPOM) reports 0.887 using a different evaluation, so I'm comparable without claiming a head-to-head win

🔧 What I actually learned
1. I rewrote the model in plain PyTorch: message passing, GRU updates and Set2Set pooling, with no graph library. The original depends on DGL + CUDA, which wouldn't run on my Mac, and porting it forced me to understand every layer.
2. My first version trained without errors but learned nothing (stuck at 0.55, basically random guessing). The cause was one line: the original framework feeds raw logits into the loss, and I was feeding probabilities. Small detail, huge effect.
3. My parallel training runs were quietly getting different train/test splits, because the splitting algorithm breaks ties randomly. I caught it, fixed the split and retrained everything, so every number above is measured on the same held-out molecules.
4. Averaging 10 models beats any single model (0.868 → 0.878), and the map really does organise itself by scent: highlight "musk" and the musky molecules cluster together.

🛠️ Stack: PyTorch · RDKit · scikit-learn · UMAP · FastAPI · vanilla JS + Canvas

Huge credit to Lee et al. for the original research and to the OpenPOM team (Barsainyan, Kumar, Saha & Schmuker) for the curated dataset and open-source reference implementation.

If you work on ML for chemistry, fragrance or sensory science, I'd love to hear what you'd build on top of an odor map. Happy to share a demo.

#MachineLearning #DeepLearning #GraphNeuralNetworks #PyTorch #Cheminformatics #AI #DataScience #Olfaction #PortfolioProject

---
Suggested image order (LinkedIn carousel, up to 20 images):
1. 1_cover_vanillin.png – the app, predicting vanillin
2. 2_prediction_diacetyl_test_set.png – prediction for diacetyl, a molecule held out from training
3. 3_map_musk.png – the odor map with every "musk" molecule highlighted
4. 4_results.png – ROC-AUC vs. baseline + training curves
5. 5_per_label_roc.png – per-label scores and ROC curve
6. 6_how_it_works.png – the model pipeline
