"""Train and save the final model for the Streamlit app (Project 71).

Same data preparation, split and model as the Week 4 final analysis:
SVR (RBF, C=3) inside a Pipeline that scales the numeric columns.
Run:  python train_model.py   ->  writes model.joblib
"""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from features import NUM_COLS, RAW_COLS, prepare

SEED = 42

raw = pd.read_csv("student-por.csv", sep=";")
X = prepare(raw[RAW_COLS])
y = raw["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

pipe = Pipeline([
    ("scale", ColumnTransformer([("scale", StandardScaler(), NUM_COLS)], remainder="passthrough")),
    ("model", SVR(kernel="rbf", C=3)),
])
pipe.fit(X_train, y_train)
p = pipe.predict(X_test)
metrics = {
    "rmse": float(np.sqrt(mean_squared_error(y_test, p))),
    "mae": float(mean_absolute_error(y_test, p)),
    "r2": float(r2_score(y_test, p)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}
print(metrics)

# typical values (from the training students) used as defaults in the app
train_raw = raw.loc[X_train.index, RAW_COLS]
defaults = {}
for c in RAW_COLS:
    s = train_raw[c]
    defaults[c] = int(s.median()) if pd.api.types.is_numeric_dtype(s) else str(s.mode()[0])

joblib.dump({"model": pipe, "columns": list(X.columns), "defaults": defaults,
             "metrics": metrics, "sklearn": sklearn.__version__}, "model.joblib")
print("saved model.joblib")
