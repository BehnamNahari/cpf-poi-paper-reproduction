# Reproduction figures

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m visualization.create_paper_figures
```

The script validates that the primary result CSVs contain finite metrics and
the same client/test-sample population before comparing them. It writes the
figures to `results/paper_analysis/figures`, plus validated aggregate results,
runtime-proxy data, embedding-distance statistics, and a figure-coverage
report alongside them. The generator compares the local CPF-POI metrics with
the paper's GeoLife CPF-POI row from Table III; it records the different cohort
sizes and does not compare the local-model FedAvg variants with paper baselines
that use different local architectures.

The figures use the corrected v2 noisy/recovered sequences. The project has
124 trainable clients and 121 clients with test samples; this cohort is retained
and reported rather than silently filtered to the paper's 86-user setup.
Per-FedAvg uses `beta=1e-4` in the saved experiments, which differs from the
paper setup. Figure 6 is not generated because it is Gowalla-specific and no
validated Gowalla results are available. Figure 9 is partial (K=20 and
gamma=1e-6 are missing). Figure 10 compares only the one configured
distance-noise and random-noise conditions, not a multi-level severity sweep.
Figure 11 uses GeoLife checkpoint write-time intervals as an explicitly
labelled proxy; it is not comparable to the paper's Gowalla timing benchmark.

Figure 8 selects two POIs shared across four clients in two clusters and
compares same-POI embedding Euclidean distances within and across clusters.
Use `--skip-embedding-analysis` to omit this checkpoint-heavy diagnostic.

`training/train_adaptive_cpf_poi.py` is the active adaptive-clustering trainer.
`training/train_cpf_poi.py` remains the no-clustering ablation and should not be
used as the full CPF-POI training entry point.

The script does not infer unavailable paper table values, invent missing
baselines, or treat historical non-v2 results as comparable.
