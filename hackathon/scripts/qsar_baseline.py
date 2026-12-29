#!/usr/bin/env python3
"""Lightweight QSAR baseline: regress GSK3B IC50 (pIC50) from SMILES.

Target: pIC50 (log-scale). Features: Morgan fingerprints + RDKit descriptors.
Model: Ridge on fingerprints + descriptors (with a RandomForest comparison),
evaluated by 5-fold CV. Outputs a ranked CSV of predictions.
"""
from pathlib import Path
import csv
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.ML.Descriptors import MoleculeDescriptors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict, cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression

BASE = Path(__file__).resolve().parent.parent
CSV_PATH = str(BASE / "data" / "gsk3b_ic50.csv")
OUT_DIR = str(BASE / "data")

def load():
    rows = list(csv.DictReader(open(CSV_PATH)))
    df = pd.DataFrame(rows)
    df["IC50_nM"] = df["IC50_nM"].astype(float)
    df["pIC50"] = df["pIC50"].astype(float)
    return df

def featurize(smiles_list):
    fps = []
    descs = []
    mols = []
    bad = []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is None:
            bad.append((i, s))
            mols.append(None)
            fps.append(None)
            descs.append(None)
            continue
        mols.append(m)
        fps.append(fpgen.GetFingerprint(m))
        descs.append([
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            Descriptors.NumRotatableBonds(m),
            Descriptors.FractionCSP3(m),
            Descriptors.RingCount(m),
            Descriptors.HeavyAtomCount(m),
            Descriptors.NHOHCount(m),
            Descriptors.NumAromaticRings(m),
            Descriptors.qed(m) if hasattr(Descriptors, "qed") else 0.0,
        ])
    if bad:
        print(f"WARNING: {len(bad)} unparseable SMILES: {bad[:5]}")
    return mols, fps, descs

from rdkit.Chem import rdFingerprintGenerator
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def main():
    df = load()
    print(f"Loaded {len(df)} rows")

    mols, fps, descs = featurize(df["SMILES"].tolist())
    keep = [i for i, m in enumerate(mols) if m is not None]
    df = df.iloc[keep].reset_index(drop=True)
    fps = [fps[i] for i in keep]
    descs = np.array([descs[i] for i in keep])
    print(f"Usable: {len(df)} rows (dropped {len(mols)-len(df)} unparseable)")

    fp_matrix = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, fp in enumerate(fps):
        arr = np.zeros((2048,), dtype=np.float32)
        for b in fp.GetOnBits():
            arr[b] = 1.0
        fp_matrix[i] = arr

    X_desc = descs
    X_fp = fp_matrix
    X = np.hstack([X_fp, X_desc])
    y = df["pIC50"].values

    # Split: keep rows with all-finite features
    mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y, idx = X[mask], y[mask], np.where(mask)[0]
    df_ok = df.iloc[idx].reset_index(drop=True)
    print(f"Final: {len(y)} rows, pIC50 range [{y.min():.2f}, {y.max():.2f}]")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Ridge baseline
    ridge = Pipeline([
        ("scale", StandardScaler()),
        ("sel", SelectKBest(f_regression, k=300)),
        ("ridge", Ridge(alpha=10.0)),
    ])
    pred_ridge = cross_val_predict(ridge, X, y, cv=kf)
    print("\n--- Ridge (5-fold CV) ---")
    print(f"  MAE  = {mean_absolute_error(y, pred_ridge):.3f}")
    print(f"  RMSE = {math.sqrt(mean_squared_error(y, pred_ridge)):.3f}")
    print(f"  R2   = {r2_score(y, pred_ridge):.3f}")

    # RandomForest comparison
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1)
    pred_rf = cross_val_predict(rf, X, y, cv=kf)
    print("\n--- RandomForest (5-fold CV) ---")
    print(f"  MAE  = {mean_absolute_error(y, pred_rf):.3f}")
    print(f"  RMSE = {math.sqrt(mean_squared_error(y, pred_rf)):.3f}")
    print(f"  R2   = {r2_score(y, pred_rf):.3f}")

    # Fit final model on all data, predict, rank
    ridge.fit(X, y)
    df_ok["pred_pIC50_ridge"] = ridge.predict(X)
    df_ok["residual_ridge"] = df_ok["pIC50"] - df_ok["pred_pIC50_ridge"]
    rf.fit(X, y)
    df_ok["pred_pIC50_rf"] = rf.predict(X)
    df_ok["residual_rf"] = df_ok["pIC50"] - df_ok["pred_pIC50_rf"]
    df_ok = df_ok.sort_values("pred_pIC50_ridge", ascending=False).reset_index(drop=True)
    df_ok.insert(0, "rank_ridge", range(1, len(df_ok) + 1))
    df_ok.insert(1, "rank_rf", df_ok["pred_pIC50_rf"].rank(ascending=False).astype(int))

    out_csv = os.path.join(OUT_DIR, "gsk3b_ic50_ranked.csv")
    df_ok.to_csv(out_csv, index=False)
    print(f"\nSaved ranked predictions: {out_csv}")

    summary = {
        "n_rows": int(len(df_ok)),
        "ridge_cv": {
            "mae": float(mean_absolute_error(y, pred_ridge)),
            "rmse": float(math.sqrt(mean_squared_error(y, pred_ridge))),
            "r2": float(r2_score(y, pred_ridge)),
        },
        "rf_cv": {
            "mae": float(mean_absolute_error(y, pred_rf)),
            "rmse": float(math.sqrt(mean_squared_error(y, pred_rf))),
            "r2": float(r2_score(y, pred_rf)),
        },
        "y_range": [float(y.min()), float(y.max())],
    }
    with open(os.path.join(OUT_DIR, "gsk3b_qsar_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {os.path.join(OUT_DIR, 'gsk3b_qsar_summary.json')}")
    print("\nTop 10 by predicted pIC50 (ridge):")
    print(df_ok[["rank_ridge", "SMILES", "pIC50", "pred_pIC50_ridge", "pred_pIC50_rf"]].head(10).to_string(index=False))

if __name__ == "__main__":
    main()
