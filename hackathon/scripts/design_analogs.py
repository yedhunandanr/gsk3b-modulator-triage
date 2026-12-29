#!/usr/bin/env python3
"""Pharmacophore-based analog design around the top-25 cluster's lead series.

Series B (ranks 3,5,7,13): pyrrole-oxindole + furan-CH2OH + aryl tail
Series A (ranks 1,8):     fused benzofuran-oxindole + furan-CH2OH

Enumerate analogs, score with the retrained QSAR (ridge + RF), compare to triage.
"""
from pathlib import Path
import csv
import json
import math
import os

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem import rdFMCS  # noqa: F401
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
import joblib

BASE = Path(__file__).resolve().parent.parent
CSV_PATH = str(BASE / "data" / "gsk3b_ic50.csv")
OUT_DIR = str(BASE / "data")
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def featurize_rows(smiles_list):
    mols, fps, descs = [], [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        mols.append(m)
        if m is None:
            fps.append(None); descs.append(None); continue
        fps.append(fpgen.GetFingerprint(m))
        descs.append([
            Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
            Descriptors.NumRotatableBonds(m), Descriptors.FractionCSP3(m),
            Descriptors.RingCount(m), Descriptors.HeavyAtomCount(m),
            Descriptors.NHOHCount(m), Descriptors.NumAromaticRings(m),
            Descriptors.qed(m) if hasattr(Descriptors, "qed") else 0.0,
        ])
    fp_mat = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, f in enumerate(fps):
        if f is None: continue
        for b in f.GetOnBits():
            fp_mat[i, b] = 1.0
    desc_arr = np.array([d if d is not None else [np.nan]*10 for d in descs], dtype=np.float32)
    return mols, np.hstack([fp_mat, desc_arr])

def build_models(df):
    _, X = featurize_rows(df["SMILES"].tolist())
    mask = np.isfinite(X).all(axis=1)
    Xf, y = X[mask], df["pIC50"].values[mask]
    ridge = Pipeline([
        ("scale", StandardScaler()),
        ("sel", SelectKBest(f_regression, k=300)),
        ("ridge", Ridge(alpha=10.0)),
    ])
    ridge.fit(Xf, y)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2,
                              random_state=42, n_jobs=-1)
    rf.fit(Xf, y)
    return ridge, rf

TAIL_SUBS = ["H", "F", "Cl", "Br", "I", "CN", "CF3", "OCH3", "OH", "CH2OH", "CH3", "NH2", "SO2CH3", "NO2", "OCF3", "CH2CN"]
FURAN_SUBS = ["CO", "COc", "CN", "CCN", "CCF3", "CCl"]
N_SUBS = ["Cn", "[nH]", "CCn"]

def series_b(tail, furan, nsub):
    furan_atom = {
        "CO": "CO", "COc": "COC", "CN": "CN", "CCN": "CCN", "CCF3": "CC(F)(F)F", "CCl": "CCl"
    }[furan]
    tail_atom = {
        "H": "", "F": "F", "Cl": "Cl", "Br": "Br", "I": "I", "CN": "C#N", "CF3": "C(F)(F)F",
        "OCH3": "OC", "OH": "O", "CH2OH": "CO", "CH3": "C", "NH2": "N", "SO2CH3": "S(=O)(=O)C",
        "NO2": "[N+](=O)[O-]", "OCF3": "OC(F)(F)F", "CH2CN": "CC#N"
    }[tail]
    tail_smiles = f"c2cc({tail_atom})ccc21" if tail != "H" else "c2ccccc21"
    n_atom = {"Cn": "Cn1", "[nH]": "[nH]1", "CCn": "CCn1"}[nsub]
    return f"{n_atom}cc(C2=C(c3coc4cc({furan_atom})ccc34)C(=O)NC2=O){tail_smiles}"

def series_a(core, furan, nsub):
    furan_atom = {
        "CO": "CO", "COc": "COC", "CN": "CN", "CCN": "CCN", "CCF3": "CC(F)(F)F", "CCl": "CCl"
    }[furan]
    n_atom = {"Cn": "cn(C)", "[nH]": "c[nH]", "Bn": "cn(Cc3ccccc3)"}[nsub]
    core_map = {
        "OCH3": "COCc1cccc2c(C3=C(c4coc5cc({f})ccc45)C(=O)NC3=O){n}c12",
        "OCH2CH3": "CCOCc1cccc2c(C3=C(c4coc5cc({f})ccc45)C(=O)NC3=O){n}c12",
        "OCF3": "C(F)(F)(F)Oc1cccc2c(C3=C(c4coc5cc({f})ccc45)C(=O)NC3=O){n}c12",
        "H": "c1cccc2c(C3=C(c4coc5cc({f})ccc45)C(=O)NC3=O){n}c12",
    }
    return core_map[core].format(f=furan_atom, n=n_atom)

def main():
    df = pd.read_csv(CSV_PATH)
    ridge, rf = build_models(df)

    analogs = []
    for tail in TAIL_SUBS:
        for furan in FURAN_SUBS:
            for nsub in N_SUBS:
                s = series_b(tail, furan, nsub)
                analogs.append(("B", tail, furan, nsub, s))
    for core in ["OCH3", "OCH2CH3", "OCF3", "H"]:
        for furan in FURAN_SUBS:
            for nsub in ["Cn", "[nH]", "Bn"]:
                s = series_a(core, furan, nsub)
                analogs.append(("A", core, furan, nsub, s))

    rows = []
    for series, a, b, c, s in analogs:
        m = Chem.MolFromSmiles(s)
        rows.append({"series": series, "var1": a, "var2": b, "var3": c, "SMILES": s, "valid": m is not None})
    adf = pd.DataFrame(rows)
    print(f"Enumerated {len(adf)} analogs, {adf.valid.sum()} parse")

    adf = adf[adf.valid].reset_index(drop=True)
    _, X = featurize_rows(adf["SMILES"].tolist())
    adf["pred_pIC50_ridge"] = ridge.predict(X)
    adf["pred_pIC50_rf"] = rf.predict(X)
    adf = adf.sort_values("pred_pIC50_ridge", ascending=False).reset_index(drop=True)
    adf.insert(0, "rank", range(1, len(adf) + 1))

    adf.to_csv(os.path.join(OUT_DIR, "gsk3b_designed_analogs.csv"), index=False)

    # compare with triage
    triage = pd.read_csv(os.path.join(OUT_DIR, "gsk3b_ic50_ranked.csv"))
    top1_pred = triage["pred_pIC50_ridge"].max()
    top25_pred = triage["pred_pIC50_ridge"].iloc[24]
    beat_top1 = (adf["pred_pIC50_ridge"] > top1_pred).sum()
    beat_top25 = (adf["pred_pIC50_ridge"] > top25_pred).sum()
    print(f"\nTriage top-1 pred (ridge): {top1_pred:.2f}   top-25 cutoff pred: {top25_pred:.2f}")
    print(f"Designed analogs beating triage top-1: {beat_top1}  /  beating top-25 cutoff: {beat_top25}  (of {len(adf)})")
    print("\nTop 20 designed analogs:")
    print(adf[["rank","series","var1","var2","var3","pred_pIC50_ridge","pred_pIC50_rf","SMILES"]].head(20).to_string(index=False))

    summary = {
        "n_designed": int(len(adf)),
        "triage_top1_pred_ridge": float(top1_pred),
        "triage_top25_cutoff_pred_ridge": float(top25_pred),
        "n_beat_top1": int(beat_top1),
        "n_beat_top25": int(beat_top25),
        "best_designed_ridge": float(adf["pred_pIC50_ridge"].max()),
        "best_designed_rf": float(adf["pred_pIC50_rf"].max()),
    }
    with open(os.path.join(OUT_DIR, "gsk3b_design_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {OUT_DIR}/gsk3b_designed_analogs.csv")
    print(f"Saved: {OUT_DIR}/gsk3b_design_summary.json")

if __name__ == "__main__":
    main()
