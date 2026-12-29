# GSK3B → HSP production — small-molecule inhibitor design

Hackathon project: design small-molecule GSK3B inhibitors that increase HSP production in human cells (in vitro).

Pipeline: QSAR triage → SAR analysis → pharmacophore-based analog design → property/toxicity/gap filters → docking.

## Biological Rationale: Why GSK3β → HSPs?

Alzheimer’s disease (AD) is driven in part by protein misfolding—specifically the toxic accumulation of amyloid-β (Aβ) oligomers and hyperphosphorylated tau tangles alongside a declining cellular proteotoxic stress response. Heat Shock Proteins (HSPs), especially **HSP70**, act as molecular chaperones that help neurons maintain proteostasis by refolding damaged proteins, preventing Aβ and tau aggregation, and routing irreparable aggregates for degradation. **GSK3β** sits at a critical upstream bottleneck: overactive GSK3β in AD not only drives tau hyperphosphorylation, it also phosphorylates and represses **HSF1** (Heat Shock Factor 1), the master transcription factor responsible for turning on HSP production. By inhibiting GSK3β, the goal is to relieve that repression on HSF1 and restore protective HSP levels

## References
- GSK3β & tau pathology: https://pmc.ncbi.nlm.nih.gov/articles/PMC7089874/
- HSP70 & proteostasis in AD: https://pmc.ncbi.nlm.nih.gov/articles/PMC11864251/ and https://www.frontiersin.org/journals/aging-neuroscience/articles/10.3389/fnagi.2026.1711422/full
- GSK3β inhibitors in AD models: https://pmc.ncbi.nlm.nih.gov/articles/PMC10676556/ and https://pmc.ncbi.nlm.nih.gov/articles/PMC4313761/
- Docking structure (PDB 3I4B): https://www.rcsb.org/structure/3i4b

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
