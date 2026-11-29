# DiseaseNet

An educational machine-learning project that compares Random Forest, XGBoost and SVM for two classification datasets:
- UCI Heart Disease (Cleveland and other UCI instances returned by dataset ID 45)
- Breast Cancer Wisconsin Diagnostic (scikit-learn dataset)

The training script selects one model per dataset using mean stratified 5-fold cross-validation recall (F1 is used as a tie-breaker), then evaluates that selected model once on a held-out test set. The Streamlit app loads the saved model; changing user inputs changes the prediction, not the selected algorithm.

## Setup (Python 3.10 or 3.11 recommended)

Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train models
Internet is required the first time to fetch the UCI Heart Disease data:
```bash
python train_models.py
```
Trained pipelines are saved in `models/`. Leaderboards and held-out metrics are saved in `results/`.

## Run the web app
```bash
streamlit run app.py
```
Live Deployed https://praveenhcr2-dis-diseasenet-updated-final-v2diseasenetapp-evftpp.streamlit.app/

## Dataset details
- Heart Disease: UCI dataset ID 45. The original target values 0–4 are converted to binary: 0 = no disease; 1–4 = disease present. Rows with missing targets are removed; feature missing values are imputed inside the training pipeline.
- Breast Cancer Wisconsin Diagnostic: 569 observations, 30 numeric cell-nuclei features. The positive class is malignant; benign is negative.

## Important limitations
This is a student learning prototype, not a medical device or diagnostic tool. It has not been clinically validated, calibrated for clinical decisions, tested for fairness, or evaluated prospectively. Never use its output to diagnose, treat, or make healthcare decisions. The example datasets are small and may not represent current clinical populations.

The heart dataset has a compact set of clinical fields. The breast-cancer dataset requires 30 measurements extracted from cell nuclei; these are not ordinary patient vitals. The app therefore asks for the dataset's actual feature values rather than pretending a few generic vitals are sufficient.


## Redesigned UI update
- Dark navy / cyan research-studio theme.
- Sidebar navigation uses clickable buttons rather than radio controls.
- Diagnosis forms show a small set of key features first; remaining required model features are tucked into an Advanced inputs expander and default to training-set medians.
- Training bundles now save median defaults for each feature.
- The separate `DiseaseNet_UI_Preview.html` is a browser-only clickable design preview. It does not run the trained ML models.


## Graphs and visualizations

After training, open **Model Comparison** in the Streamlit app to view:
- 5-fold cross-validation comparison of Recall, F1-score and ROC-AUC for Random Forest, XGBoost and SVM
- Held-out test metrics chart for the selected model
- Confusion matrix heatmap
- ROC curve for the selected model

The Dashboard also shows an evaluation snapshot for both datasets. These charts use the actual saved training/evaluation results; they are not sample or hard-coded scores.

If you already trained the previous version, run `python train_models.py` again so the updated report includes ROC curve coordinates.
