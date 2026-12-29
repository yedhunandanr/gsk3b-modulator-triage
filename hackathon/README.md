# GSK3B → HSP production — small-molecule inhibitor design

Hackathon project: design small-molecule GSK3B inhibitors that increase HSP production in human cells (in vitro).

Pipeline: QSAR triage → SAR analysis → pharmacophore-based analog design → property/toxicity/gap filters → docking.

## Layout

```
data/        input dataset + all triage / design / docking outputs (CSV/JSON)
scripts/     pipeline scripts (qsar_baseline.py, sar_analysis.py, design_analogs.py)
docking/     3I4B receptor prep, ligand PDBQTs, docking results
```

## Pipeline

1. **QSAR baseline** — `python scripts/qsar_baseline.py`
   Ridge + RandomForest on 895 IC50 values (RDKit descriptors + Morgan FP).
   Outputs: `data/gsk3b_ic50_ranked.csv`, `data/gsk3b_qsar_summary.json`
   (Ridge R² ≈ 0.41 / RF R² ≈ 0.54, 5-fold CV).
2. **SAR analysis** — `python scripts/sar_analysis.py`
   Top-25 cluster membership + scaffold analysis.
   Outputs: `data/gsk3b_top25_cluster.csv`, `data/gsk3b_sar_summary.json`
3. **Pharmacophore design** — `python scripts/design_analogs.py`
   Series A (fused benzofuran-oxindole) + Series B (pyrrole-oxindole + aryl tail), 360 analogs.
   Outputs: `data/gsk3b_designed_analogs.csv`, `data/gsk3b_design_summary.json`
4. **Filters** — nitro-free / property / Ridge-vs-RF gap filters →
   `data/gsk3b_designed_analogs_nitro_free.csv`, `data/gsk3b_designed_analogs_gap.csv`,
   `data/gsk3b_property_comparison.csv`
5. **Docking** — top 10 nitro-free analogs vs 3I4B chain A (2.3 Å):
   `data/gsk3b_docking_summary.csv`, `docking/results/docking_results.json`

## Docking

```
uv venv --python 3.12 .venv-dock
uv pip install --python .venv-dock/bin/python vina openmm pdbfixer meeko rdkit numpy scipy
# receptor: 3I4B chain A, heterogens removed, chain-A only, 24 Å box on Z48
# ligands:  PDBQT via meeko mk_prepare_ligand.py
# dock:     vina 1.2.7, exhaustiveness 8, 5 poses
```

Top docking hits (Vina affinity):

| # | Analog | QSAR ridge | Vina |
|---|--------|-----------|------|
| 1 | top08 B CF₃/CH₂OH/N-Et | 9.30 | -9.152 |
| 2 | top07 B CN/CH₂OH/N-H | 9.32 | -8.704 |
| 3 | top05 B CN/CH₂OH/N-Et | 9.34 | -8.567 |
| 4 | top04 B CH₂OH/CH₂OCH₃/N-H | 9.41 | -8.359 |
| 5 | top09 B OCF₃/CH₂OH/N-Et | 9.28 | -8.250 |

## Caveats

- QSAR predictions are triage signals (CV R² ≈ 0.4–0.5), not validated activity.
- Vina scores are docking triaging, not measured affinity.
- HSP-production link is not modeled — GSK3B IC50 only.
- All candidates are for synthesis + assay, not confirmed inhibitors.
