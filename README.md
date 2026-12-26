# Omani Cuisine AI

An image-recognition demo for 20 Omani and Oman-style dishes. The Streamlit app uses a frozen CLIP ViT-B/16 image encoder and a trained linear classifier to show the closest dish matches, vegetarian category, and available recipe details.

## Current model

The model supports 10 vegetarian and 10 non-vegetarian dishes. It was trained on 990 curated images.

| Split | Images | Accuracy | Macro accuracy |
|---|---:|---:|---:|
| Validation | 101 | 85.15% | 85.14% |
| Held-out test | 199 | 79.90% | 75.80% |

The test split is held out from model selection, but it comes from the same supplied image collections, not an independent real-world evaluation. Scores are relative model outputs, not calibrated probabilities.

An optional set of 48 attributed training images from MENA-150 is kept in `dataset_external_train/`. Adding it lowered validation macro accuracy, so it is not used by the saved model. See [`results/additional_training_experiment.json`](results/additional_training_experiment.json).

## Run the app

Use Python 3.11. From PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The checked-in model is loaded from `results/omani_food_clip.pt`. The first run downloads the pretrained CLIP weights and needs internet access.

## Train the model

Image datasets are deliberately excluded from this GitHub repository to keep it manageable. To train, provide a local dataset with `veg/<dish>/` and `non_veg/<dish>/` directories:

```powershell
python train.py --data-dir .\dataset_macro
```

To run the optional additional-image experiment while preserving the existing validation and test splits:

```powershell
python train.py --data-dir .\dataset_macro --additional-train-dir .\dataset_external_train
```

The trained model and detailed metrics are written to `results/`. Training uses a deterministic per-class train/validation/test split, exact-duplicate checks, and validation-based model selection. The test split is not used to select training settings.

## Data workflow

- `combine_datasets.py` creates a combined copy and records image provenance.
- `curate_dataset.py` creates a separate curated copy, excluding low-count classes and reviewed images.
- `collect_images.py` and `auto_collect.py` can download candidate photos. Search results and matching titles are not proof of correct labels; visually review every image and its license before training.
- `dataset_external_train/provenance_manifest.csv` records the optional MENA-150 images. The source dataset is licensed CC BY 4.0: https://doi.org/10.5281/zenodo.10646737.

Dataset folders and virtual environments are excluded by `.gitignore`; they remain on the local machine. The repository includes the trained model, source code, recipe catalog, and reports.

## Project files

- `app.py` — Streamlit upload and prediction interface.
- `train.py` — CLIP feature extraction, linear-classifier training, and evaluation.
- `recipes.json` and `food_classes.csv` — dish and recipe catalogs.
- `results/omani_food_clip.pt` — current model checkpoint.
- `results/training_report.json` — current training and evaluation metrics.
- `PROJECT_REPORT.md` and `RESEARCH_PAPER.md` — project write-ups.

## Limitations

Visually similar dishes can be confused, and performance may vary on images from new restaurants, cameras, or lighting conditions. Recipe ingredients are catalog information, not visual ingredient detection or allergen verification. Do not use predictions for food-safety decisions.
