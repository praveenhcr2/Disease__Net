# DiseaseNet UI and usability updates

- Reworked the dashboard to explain held-out test metrics and show the selected model for each dataset.
- Reworked model comparison with a ranked cross-validation leaderboard for both datasets.
- Reduced confusion-matrix and ROC plot dimensions and added plain-language interpretations.
- Improved page header spacing and smooth scroll-to-top when changing navigation pages.
- Updated numeric input formatting; integer-valued Heart fields display without decimal places.
- Heart sex input follows the Cleveland dataset encoding: 0 = female, 1 = male. Values 2 and 3 are not valid in this dataset.
- Breast Cancer page explains benign/malignant output labels and the cell-nuclei nature of the 30 features.
- Model probability bands are descriptive likelihood bands only, not calibrated medical risk levels.

## Important
This ZIP contains the application and training source, but the uploaded archive did not contain trained model files or generated result JSON/CSV files. Run `python train_models.py` to generate those artifacts before opening prediction and evaluation results.
