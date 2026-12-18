# Student Final Grade Predictor

Streamlit app for the final exam of **Introduction to Machine Learning** (Team 71).

It predicts a student's final Portuguese grade **G3 (0–20)** from background, study habits and lifestyle,
using our best project model: **SVR (RBF, C = 3)** in a scikit-learn Pipeline with scaling.
First- and second-period grades (G1, G2) are not used, so the model can warn early in the year.

| Metric (test set, 130 students) | Value |
|---|---|
| RMSE | 2.85 |
| MAE | 2.08 |
| R² | 0.17 |

## Files
- `app.py` – the Streamlit app (loads the saved model, never retrains)
- `model.joblib` – the trained Pipeline + feature list + default values
- `features.py` – the same feature preparation as in Weeks 2–4
- `train_model.py` – re-creates `model.joblib` from `student-por.csv`
- `student-por.csv` – UCI Student Performance dataset (Cortez & Silva, 2008), Portuguese course

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Team 71.
