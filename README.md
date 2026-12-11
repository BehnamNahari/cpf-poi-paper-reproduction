# CPF-POI: GeoLife Reproduction

An independent implementation and **partial reproduction** of the GeoLife
experiments from *Adaptive Clustering Based Personalized Federated Learning
Framework for Next POI Recommendation With Location Noise* (CPF-POI).

This repository contains the project code, tests, selected experiment results,
and generated figures. It does **not** contain the GeoLife dataset, processed
location data, or model checkpoints. The work is limited to GeoLife; Gowalla
experiments were intentionally not run.

For the detailed pipeline, reproduction commands, experiment settings,
result interpretation, and limitations, see
[`reproduction.md`](reproduction.md).

## What this project does

The implementation covers a next point-of-interest (POI) recommendation
pipeline with federated personalization and location noise:

1. Parse GeoLife trajectories, extract stay points and POIs, and build
   per-client sequences.
2. Create distance-dependent and random location-noise variants, then apply
   local KNN-based location recovery.
3. Train a POI-sequence model with POI/time embeddings, attention, a GRU, and
   temporal/spatial weighting.
4. Train personalized clients using the CPF-POI adaptive clustering and
   alternative-optimization approach; compare with local-model FedAvg,
   Per-FedAvg, and project ablations.
5. Evaluate per-client ranking metrics and produce analysis figures.

Main code areas:

| Area | Contents |
|---|---|
| `datasets/`, `experiments/` | GeoLife parsing, sequence preparation, and pipeline orchestration |
| `noise/`, `recovery/` | Location perturbation and recovery |
| `models/` | Recommendation model components |
| `federated/`, `clustering/` | Federated clients/servers and adaptive clustering |
| `training/` | Training entry points and baselines |
| `evaluation/` | Evaluation and ranking metrics |
| `analysis/`, `visualization/` | Paper-result analysis and figure generation |
| `tests/` | Unit and pipeline tests |

`training/train_adaptive_cpf_poi.py` is the full adaptive-clustering trainer.
`training/train_cpf_poi.py` is the **no-clustering ablation**, not the full
CPF-POI entry point.

## Results

The checked-in result tables and plots are under
[`results/paper_analysis/`](results/paper_analysis/). For example:

- [Validated main results](results/paper_analysis/validated_main_results.csv)
- [Paper Table III comparison](results/paper_analysis/table3_cpf_comparison.csv)
- [Experiment coverage and deviations](results/paper_analysis/figure_coverage.csv)
- [Generated figures](results/paper_analysis/figures/)

The following are sample-weighted local metrics (percent) on the distance-
recovered GeoLife test set. All three methods use this project's CPF local
recommendation model; the comparison isolates the available aggregation /
personalization variants, not the different local architectures used by all
paper baselines.

| Method | Acc@1 | Acc@5 | MRR |
|---|---:|---:|---:|
| CPF-POI adaptive clustering | 2.1305 | 6.7562 | 4.9645 |
| Same local model + Per-FedAvg | 0.9631 | 4.3339 | 3.0691 |
| Same local model + FedAvg | 0.5545 | 2.3785 | 1.8051 |

CPF-POI is higher than these two local-model baselines on all three reported
metrics in this experiment. This is evidence for the implementation's local
comparison, **not** evidence that it outperforms every baseline in the paper.

The paper reports CPF-POI GeoLife Table III scores of 3.4677% Acc@1, 8.7231%
Acc@5, and 5.6555% MRR on its 86 selected users. The corresponding local
distance-recovered scores are 2.1305%, 6.7562%, and 4.9645% on 121 test
clients. The different cohort and sample-weighted local aggregation mean this
is not an apples-to-apples replication; the local scores are also below the
paper's reported values.

### Scope and known differences from the paper

- **Partial reproduction, not an exact or complete reproduction.** The
  implementation follows the CPF-POI pipeline, but does not reproduce every
  experiment, baseline, or selected-user protocol in the paper.
- GeoLife has 124 training clients and 121 test clients here, versus the
  paper's 86 selected users.
- Gowalla was not run. Paper Figure 6 and its Gowalla results are absent.
- Available baselines are FedAvg and Per-FedAvg using this project's CPF local
  model. The paper's GRU/Flashback/DeepMove, CFL, PriRec, and PMF comparisons
  are not reproduced. The saved CFL assignments were excluded because they
  were highly imbalanced and included non-converged runs.
- The project has a no-clustering CPF variant, but it is not equivalent to all
  of the paper's Table V aggregation ablations.
- The local K/gamma sweep is incomplete: K=20 and gamma=1e-6 are missing.
  Figure 10 has no multi-level noise-severity sweep. Figure 11 is explicitly a
  GeoLife checkpoint-write-time proxy, not the paper's Gowalla runtime
  benchmark.
- The local Per-FedAvg configuration differs from the paper. Refer to the
  coverage report and experiment manifests before interpreting comparisons.

For these reasons, describe this publicly as a **GeoLife-only partial
reproduction / independent implementation**, and state the cohort and baseline
limitations alongside any result claim.

## Setup

Use Python with the dependencies in [`requirements.txt`](requirements.txt).
PyTorch is installed separately so that you can select the appropriate CPU or
CUDA build for your machine:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch
```

For GPU training, install the PyTorch build that matches your CUDA environment
using the official PyTorch installation selector.

### Data

The source dataset and all derived data are excluded from Git. Obtain GeoLife
from its authorized source and follow its terms; do not upload user location
data or derived private trajectories to this repository. Prepare the expected
processed/noisy/recovered files using the scripts in `datasets/` and
`experiments/`. The project expects files under paths such as
`data/processed/geolife/` and `data/noisy/geolife/`; these directories are
intentionally not included in a fresh clone. Check each script's `--help` and
defaults for its inputs and outputs.

### Train

After preparing the recovered sequence file, a new run can be started from the
project root. Choose a new label so existing local outputs are not overwritten:

```powershell
python -m training.train_adaptive_cpf_poi `
  --sequence-file data/noisy/geolife/sequences/geolife_distance_recovered_sequences_v2.npz `
  --label my_distance_reproduction `
  --rounds 15 `
  --local-epochs 1 `
  --batch-size 20 `
  --lr 1e-4 `
  --gamma 1e-4 `
  --clusters 10
```

Inspect `python -m training.train_adaptive_cpf_poi --help` for the other
clustering and client options. Training from scratch can be expensive.

### Tests and figures

Run the test suite from the project root:

```powershell
python -m pytest tests -v
```

The generated figures are included under
[`results/paper_analysis/figures/`](results/paper_analysis/figures/). Running
`python -m visualization.create_paper_figures` validates the experiment
outputs and regenerates them, but requires the local experiment result files
and checkpoints. Those large inputs are deliberately not published; therefore
a fresh clone can inspect the committed figures and tables but cannot regenerate
all figures or reproduce trained results without obtaining the data and
rerunning or otherwise supplying the experiments. The optional
`--skip-embedding-analysis` flag skips the checkpoint-heavy Figure 8 analysis.

## Data and checkpoint publishing policy

Do **not** commit the dataset, processed data, or model checkpoints. Root
checkpoints alone occupy roughly 107 GB; the extra patch/sweep bundle occupies
roughly 74.5 GB, and the local virtual environment is roughly 4.6 GB. These
are expensive local artifacts, not source files. `.gitignore` excludes these
along with backups, scratch inventories, and the redundant
`cpf_poi_pipeline_fix/` bundle. They are left on disk; ignoring them keeps
GitHub uploads small without deleting local training history.

The compact result CSVs, reports, tests, and generated figures are retained.
If sharing a checkpoint is necessary for a specific follow-up, publish only a
selected checkpoint through an appropriate artifact host after checking its
size, provenance, and access terms; do not put multi-gigabyte training
checkpoints in ordinary Git history.

## Reference

Z. Ye, X. Zhang, X. Chen, H. Xiong, and D. Yu, “Adaptive Clustering Based
Personalized Federated Learning Framework for Next POI Recommendation With
Location Noise,” *IEEE Transactions on Knowledge and Data Engineering*,
vol. 36, no. 5, pp. 1843–1856, May 2024.
[doi:10.1109/TKDE.2023.3312511](https://doi.org/10.1109/TKDE.2023.3312511).

The paper and GeoLife dataset retain their respective copyrights and terms.
This project is licensed under the MIT License; see LICENSE. The CPF-POI paper and GeoLife dataset are not covered by this license and remain subject to their respective copyrights and terms.
