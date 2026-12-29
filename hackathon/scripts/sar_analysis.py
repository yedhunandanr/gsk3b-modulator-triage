#!/usr/bin/env python3
"""SAR analysis around the top-ranked cluster of GSK3B inhibitors.

- Takes the top-N rows from the ranked CSV (by ridge pred).
- Computes pairwise Tanimoto similarity within the cluster (and cluster vs rest).
- Finds the maximum common substructure (MCS) of the top cluster.
- Compares descriptor medians: top cluster vs remainder.
- Writes an SAR summary JSON + a cluster CSV for inspection.
"""
from pathlib import Path
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFMCS
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import TanimotoSimilarity

BASE = Path(__file__).resolve().parent.parent
RANKED = str(BASE / "data" / "gsk3b_ic50_ranked.csv")
OUT_DIR = str(BASE / "data")
TOP_N = 25

fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def fp(m):
    return fpgen.GetFingerprint(m)

def descriptors(m):
    return pd.Series({
        "MolWt": Descriptors.MolWt(m),
        "MolLogP": Descriptors.MolLogP(m),
        "TPSA": Descriptors.TPSA(m),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(m),
        "FractionCSP3": Descriptors.FractionCSP3(m),
        "RingCount": Descriptors.RingCount(m),
        "HeavyAtomCount": Descriptors.HeavyAtomCount(m),
        "NHOHCount": Descriptors.NHOHCount(m),
        "NumAromaticRings": Descriptors.NumAromaticRings(m),
    })

def main():
    df = pd.read_csv(RANKED)
    print(f"Loaded {len(df)} ranked rows")

    mols = [Chem.MolFromSmiles(s) for s in df["SMILES"]]
    df["mol"] = mols
    df = df[df["mol"].notna()].reset_index(drop=True)

    top = df.head(TOP_N).copy()
    rest = df.iloc[TOP_N:].copy()

    # pairwise Tanimoto within top cluster
    fp_top = [fp(m) for m in top["mol"]]
    sims = []
    for i in range(len(fp_top)):
        for j in range(i + 1, len(fp_top)):
            sims.append(TanimotoSimilarity(fp_top[i], fp_top[j]))
    sims = np.array(sims)
    print(f"\nTop-{TOP_N} pairwise Tanimoto: mean={sims.mean():.3f} median={np.median(sims):.3f} min={sims.min():.3f} max={sims.max():.3f}")
    print(f"  pairs >= 0.5: {(sims >= 0.5).mean()*100:.1f}%  pairs >= 0.7: {(sims >= 0.7).mean()*100:.1f}%")

    # cluster vs rest: mean similarity of each top compound to rest
    fp_rest = [fp(m) for m in rest["mol"]]
    rest_mean = []
    for f in fp_top:
        rest_mean.append(np.mean([TanimotoSimilarity(f, fr) for fr in fp_rest]))
    rest_mean = np.array(rest_mean)
    print(f"Top-cluster mean similarity to rest: mean={rest_mean.mean():.3f} median={np.median(rest_mean):.3f}")

    # MCS of top cluster (fallback: pairwise-greedy intersection)
    try:
        mcs = rdFMCS.FindMCS(
            top["mol"].tolist(),
            threshold=0.5,
            ringMatchesRingOnly=False,
            timeout=30,
            atomCompare=Chem.rdFMCS.AtomCompare.CompareElements,
            bondCompare=Chem.rdFMCS.BondCompare.CompareOrder,
        )
        mcs_smarts = mcs.smartsString
        mcs_size = mcs.numAtoms
        print(f"\nTop-{TOP_N} MCS: {mcs_size} atoms")
        print(f"  MCS SMARTS: {mcs_smarts}")
    except Exception as e:
        mcs_smarts = None
        mcs_size = 0
        print(f"\nMCS failed: {e}")

    # descriptor comparison
    desc_top = pd.DataFrame([descriptors(m) for m in top["mol"]])
    desc_rest = pd.DataFrame([descriptors(m) for m in rest["mol"]])
    desc_cmp = pd.DataFrame({
        "median_top": desc_top.median(),
        "median_rest": desc_rest.median(),
        "delta": desc_top.median() - desc_rest.median(),
    })
    print("\nDescriptor medians (top vs rest):")
    print(desc_cmp.round(2).to_string())

    # substructure frequency in top cluster: 3-atom+ fragments from MCS-ish atoms
    # simpler: count presence of each descriptor-defined feature? Keep it simple: report MCS + descriptors.

    top_out = top[["rank_ridge", "SMILES", "pIC50", "pred_pIC50_ridge", "pred_pIC50_rf"]].copy()
    top_out.to_csv(os.path.join(OUT_DIR, "gsk3b_top25_cluster.csv"), index=False)

    summary = {
        "top_n": TOP_N,
        "pairwise_tanimoto": {
            "mean": float(sims.mean()),
            "median": float(np.median(sims)),
            "min": float(sims.min()),
            "max": float(sims.max()),
            "pct_ge_0.5": float((sims >= 0.5).mean() * 100),
            "pct_ge_0.7": float((sims >= 0.7).mean() * 100),
        },
        "cluster_vs_rest_mean_sim": float(rest_mean.mean()),
        "cluster_vs_rest_median_sim": float(np.median(rest_mean)),
        "mcs": {"num_atoms": int(mcs_size), "smarts": mcs_smarts},
        "descriptor_medians": desc_cmp.round(3).to_dict(),
    }
    with open(os.path.join(OUT_DIR, "gsk3b_sar_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {OUT_DIR}/gsk3b_sar_summary.json")
    print(f"Saved: {OUT_DIR}/gsk3b_top25_cluster.csv")

if __name__ == "__main__":
    main()
