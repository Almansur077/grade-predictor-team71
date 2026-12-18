"""Feature preparation shared by train_model.py and app.py (same as Weeks 2-4)."""
import numpy as np
import pandas as pd

RAW_COLS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
            "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
            "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
            "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]

NUM_COLS = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
            "freetime", "goout", "Dalc", "Walc", "health", "alc_total", "absences_log"]

# binary columns: the alphabetically first value -> 0, the second -> 1 (as in the notebook)
BINARY = {"school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"],
          "famsize": ["GT3", "LE3"], "Pstatus": ["A", "T"]}
for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]:
    BINARY[c] = ["no", "yes"]

# one-hot columns with drop_first=True (the first category is the reference)
ONEHOT = {"Mjob": ["at_home", "health", "other", "services", "teacher"],
          "Fjob": ["at_home", "health", "other", "services", "teacher"],
          "reason": ["course", "home", "other", "reputation"],
          "guardian": ["father", "mother", "other"]}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["alc_total"] = df["Dalc"] + df["Walc"]
    df["absences_log"] = np.log1p(df["absences"])
    df = df.drop(columns=["absences"])
    for c, (a, b) in BINARY.items():
        df[c] = df[c].map({a: 0, b: 1}).astype(int)
    for c, cats in ONEHOT.items():
        for v in cats[1:]:
            df[f"{c}_{v}"] = (df[c] == v).astype(int)
        df = df.drop(columns=[c])
    return df
