from flask import Flask, render_template, request, jsonify
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

app = Flask(__name__)

# ==============================
# Path dataset (AMAN)
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_data.csv")

# ==============================
# Load dataset (WAJIB pakai CSV kamu)
# ==============================
df = pd.read_csv(DATA_PATH)

# Pastikan kolom G3 ada
if "G3" not in df.columns:
    raise ValueError("Dataset tidak memiliki kolom 'G3'. Pastikan memakai student_data.csv yang benar.")

# Target: 1 jika tidak lulus (G3 < 10), 0 jika lulus
df["target_tidak_lulus"] = (df["G3"] < 10).astype(int)

# Fitur untuk model: drop G3 & target
feature_cols = [c for c in df.columns if c not in ["G3", "target_tidak_lulus"]]

X = df[feature_cols].copy()
y = df["target_tidak_lulus"].values

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

# ==============================
# Train model (sekali saat app start)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

neg = int((y_train == 0).sum())
pos = int((y_train == 1).sum())
scale_pos_weight = (neg / pos) if pos > 0 else 1.0

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    scale_pos_weight=scale_pos_weight
)

pipe = Pipeline([
    ("prep", preprocess),
    ("model", model)
])

pipe.fit(X_train, y_train)

# ==============================
# Dropdown rows (TAMPILKAN SEMUA DATASET)
# ==============================
dropdown_df = df.reset_index(drop=True)

def make_row_label(i: int, row: pd.Series) -> str:
    parts = []
    for key in ["school", "sex", "age", "G1", "G2", "G3"]:
        if key in row.index:
            parts.append(f"{key}={row[key]}")
    joined = " | ".join(parts) if parts else "row"
    return f"#{i} | {joined}"

row_labels = [make_row_label(i, dropdown_df.loc[i]) for i in range(len(dropdown_df))]
print("Jumlah data di dropdown:", len(dropdown_df))  # biasanya 396

def safe_float(v, default=0.0):
    try:
        if v is None:
            return default
        s = str(v).strip()
        if s == "":
            return default
        return float(s)
    except:
        return default

# ==============================
# ROUTES
# ==============================
@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        show_g3=True,
        dropdown_rows=row_labels,
        result=None,
        prob=None,
        form_data={}
    )

@app.route("/api/row/<int:row_id>", methods=["GET"])
def api_row(row_id: int):
    if row_id < 0 or row_id >= len(dropdown_df):
        return jsonify({"error": "row_id tidak valid"}), 400

    row = dropdown_df.loc[row_id].to_dict()

    # HAPUS label target (hindari bocor jawaban)
    row.pop("target_tidak_lulus", None)

    # Convert numpy types -> python native (JSON aman)
    for k, v in list(row.items()):
        if isinstance(v, (np.integer,)):
            row[k] = int(v)
        elif isinstance(v, (np.floating,)):
            row[k] = float(v)
        elif pd.isna(v):
            row[k] = ""

    return jsonify(row)

# ✅ API prediksi LIVE untuk grafik (tanpa simpan gambar)
@app.route("/api/predict_live", methods=["POST"])
def predict_live():
    payload = request.get_json(silent=True) or {}

    row = {}
    for c in feature_cols:
        if c in cat_cols:
            row[c] = str(payload.get(c, "")).strip()
        else:
            row[c] = safe_float(payload.get(c, ""), 0.0)

    X_input = pd.DataFrame([row])

    prob_tidak_lulus = float(pipe.predict_proba(X_input)[:, 1][0])
    prob_lulus = 1.0 - prob_tidak_lulus

    pred = int(prob_tidak_lulus >= 0.5)
    hasil = "TIDAK LULUS (1)" if pred == 1 else "LULUS (0)"

    return jsonify({
        "prob_tidak_lulus": prob_tidak_lulus,
        "prob_lulus": prob_lulus,
        "pred": pred,
        "hasil": hasil
    })

@app.route("/predict", methods=["POST"])
def predict():
    row = {}
    for c in feature_cols:
        if c in cat_cols:
            row[c] = request.form.get(c, "").strip()
        else:
            row[c] = safe_float(request.form.get(c, ""), 0.0)

    X_input = pd.DataFrame([row])

    prob_tidak_lulus = float(pipe.predict_proba(X_input)[:, 1][0])
    pred = int(prob_tidak_lulus >= 0.5)
    hasil = "TIDAK LULUS (1)" if pred == 1 else "LULUS (0)"

    form_data = dict(row)

    # Jika user pilih data dari dropdown, G3 ikut terkirim sebagai info (bukan fitur)
    g3_val = request.form.get("G3", None)
    if g3_val is not None:
        form_data["G3"] = g3_val

    return render_template(
        "index.html",
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        show_g3=True,
        dropdown_rows=row_labels,
        result=hasil,
        prob=prob_tidak_lulus,
        form_data=form_data
    )

if __name__ == "__main__":
    app.run(debug=True)