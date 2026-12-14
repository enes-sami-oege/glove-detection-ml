# Glove Detection on Industrial Machines

Image classifier that detects whether a worker wears protective gloves at an industrial machine.
Built as a team project of three students in the module **Prototyping of AI Systems**
(B.Sc. AI Engineering, Otto von Guericke University Magdeburg, summer semester 2026).
I led the team and presented the algorithm explanations in our project reviews.

## Problem

- Binary classification: glove worn (1) or no glove (0)
- Small, imbalanced dataset: 132 training images (92 × no glove, 40 × glove) and 35 test images
- Images resized to 64 × 64 grayscale
- The dataset belongs to the course and is **not included** in this repository

## Approach

The project was split into work packages, each building on the previous one:

| Step | What we did | Notebook / script |
|---|---|---|
| Baseline | Decision tree and random forest on raw pixels, stratified 5-fold cross-validation | `src/baseline_models.py` |
| Hyperparameter search | Optuna with a quasi-Monte Carlo (QMC) sampler, 50 trials per model | `notebooks/01_hyperparameter_search_qmc.ipynb`, `src/hyperparameter_search.py` |
| Feature extraction | ORB keypoints, blob detection (Difference of Gaussians) and a Bag of Visual Words (k-means) | `notebooks/02_feature_extraction_orb_blobs_bovw.ipynb` |
| Data augmentation | Albumentations (posterize, perspective): 132 → 792 training images, test set kept unaugmented | `notebooks/03_data_augmentation.ipynb`, `notebooks/04_training_pipeline_kfold.ipynb` |
| Ensemble methods | Gradient boosting compared with decision tree and random forest | `notebooks/05_gradient_boosting.ipynb` |

## Results

| Model / setup | CV accuracy | Test accuracy |
|---|---|---|
| Random forest, raw pixels (baseline) | 0.886 | 0.800 |
| Random forest, Optuna (QMC) | 0.932 | 0.771 |
| Random forest, BoVW-50 + blobs + pixels | – | **0.886** |
| Best model with augmented data | – | 0.771 |
| Gradient boosting | 0.941 | 0.743 |

**Key lesson:** with such a small dataset, a higher cross-validation score did not mean better
generalization. Hand-crafted features (Bag of Visual Words + blobs) helped more than
hyperparameter tuning or augmentation.

## Tech stack

Python · scikit-learn · Optuna · scikit-image · Albumentations · NumPy · Matplotlib · Jupyter

## Run it

```bash
pip install -r requirements.txt
```

Place the images in `data/train` and `data/test` (file names ending in `_True.jpg` or `_False.jpg`),
then open the notebooks in order. Comments and explanations in the notebooks are in German.
