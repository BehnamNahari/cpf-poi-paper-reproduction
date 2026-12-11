# CPF-POI GeoLife Reproduction Guide

This document records what this repository implements, how to rerun its
GeoLife pipeline, how the saved results were evaluated, and where this work
differs from the paper. Read it alongside the project overview in
[`README.md`](README.md).

## 1. Project scope and reproduction status

This is an independent implementation and **partial reproduction** of:

> Z. Ye, X. Zhang, X. Chen, H. Xiong, and D. Yu, “Adaptive Clustering Based
> Personalized Federated Learning Framework for Next POI Recommendation With
> Location Noise,” *IEEE Transactions on Knowledge and Data Engineering*,
> vol. 36, no. 5, pp. 1843–1856, May 2024.
> [https://doi.org/10.1109/TKDE.2023.3312511](https://doi.org/10.1109/TKDE.2023.3312511)

The project implements the main CPF-POI ideas on **GeoLife only**: sequence
preparation, location noise and recovery, a POI recommendation model, local
personalized training with adaptive client clustering, evaluation, and
selected paper-inspired analyses. Gowalla is intentionally out of scope.

The code and saved results do not reproduce the paper’s complete experimental
suite. In particular, this is not an exact reproduction of all paper tables,
datasets, user-selection procedures, or baseline models. Use the phrase
“GeoLife-only partial reproduction” when describing the project.

## 2. Pipeline at a glance

The primary path through the project is:

```text
GeoLife GPS trajectories
  -> parsed user trajectories
  -> stay points
  -> rounded-coordinate POIs and user check-ins
  -> chronological next-POI windows and metadata
  -> per-user chronological train/test split
  -> optional synthetic location noise
  -> KNN-based location recovery
  -> recovered/noisy sequence files
  -> per-client CPF-POI training
  -> per-client evaluation and aggregate reports
  -> figures and paper comparison tables
```

Relevant implementation areas:

| Responsibility | Main files |
|---|---|
| GeoLife parsing, stay points, POI IDs, sequences, and splits | `datasets/geolife_parser.py`, `datasets/stay_points.py`, `datasets/build_pois.py`, `datasets/sequence_builder.py`, `datasets/build_client_splits.py` |
| Noise, candidate set, and KNN recovery | `noise/location_noise.py`, `recovery/location_recovery.py`, `experiments/build_geolife_noisy_recovered.py` |
| Recovered and unrecovered sequence files | `datasets/build_recovered_sequences.py`, `datasets/build_noisy_sequences.py` |
| Model, personalized client objective, and clustering | `models/`, `federated/personalized_client.py`, `clustering/cpf_adaptive_clustering.py` |
| Main adaptive trainer and evaluation | `training/train_adaptive_cpf_poi.py`, `evaluation/evaluate_personalized_cpf.py` |
| Analysis and paper-inspired figures | `analysis/build_paper_analysis.py`, `visualization/create_paper_figures.py` |

`training/train_adaptive_cpf_poi.py` is the full adaptive-clustering entry
point. `training/train_cpf_poi.py` is the no-clustering ablation; it is not the
full CPF-POI trainer.

## 3. Dataset preparation

### 3.1 Obtain and place GeoLife

Obtain GeoLife from its authorized source and follow its terms. Extract it so
that a directory named `Data` is somewhere below:

```text
data/raw/geolife/
```

`datasets/geolife_parser.py` searches below that root for the first `Data`
directory, reads users’ `.plt` trajectories, and writes per-user CSV files
under `data/processed/geolife/raw_points/`. The raw data and every derived
dataset are excluded from Git by `.gitignore`; a clone therefore does not
contain the inputs needed to rerun this pipeline.

### 3.2 Parse trajectories and build sequences

Run commands from the project root. With the extracted data in place:

```powershell
python -m datasets.geolife_parser
python -m datasets.stay_points --max-users 0 --distance-m 200 --min-minutes 15
python -m datasets.build_pois --precision 4
python -m datasets.sequence_builder --sequence-length 20
python -m datasets.add_timestamp_sequences
python -m datasets.build_client_splits --test-ratio 0.2
```

The `--max-users 0` option is important: the stay-point script otherwise
defaults to processing only three users. Its stay-point rule uses a 200 m
radius and a minimum 15-minute duration. POI IDs are built by rounding
coordinates to four decimal places, sorting unique coordinate keys, and
assigning IDs. Sequences are length-20 sliding windows over each user’s
chronologically sorted check-ins; windows are not reset at individual
trajectory-file boundaries. The next check-in is the target.

The timestamp feature is the integer hour-of-week ID (0–167); the model embeds
it. Each user’s samples are split chronologically, with the final 20% held out
for testing. A user with only one sample keeps it in training and has no test
sample. The split script **removes old `user_*.csv` files in its train/test
output folders before writing new splits**. Back up any custom splits before
rerunning it.

The resulting split population in the saved experiments is 124 training
clients and 121 clients with test data. That differs from the paper’s 86
selected GeoLife users.

### 3.3 Generate location noise and recovery data

The following examples use the project’s saved distance-noise setting and the
paper’s GeoLife random-noise radius:

```powershell
python -m experiments.build_geolife_noisy_recovered `
  --noise-type distance --zeta 1e4 --samples-per-poi 20 --knn-k 15 --seed 42

python -m experiments.build_geolife_noisy_recovered `
  --noise-type random --radius-m 60 --samples-per-poi 20 --knn-k 15 --seed 42
```

The script reads `poi_checkins.csv` and `poi_profile.csv`, then writes noisy
check-ins, candidate locations, and recovered check-ins under
`data/noisy/geolife/`. The distance-noise implementation uses the paper’s
Lambert-W radius parameterization and records physical displacement separately
using haversine distance. Random noise is sampled within a 60 m disk and
applied as a geographic offset. Do not interpret the distance-noise parameter
`zeta` as metres.

For each POI, the candidate set contains 20 synthetic noisy samples by default
(`N* = 20`). The paper does not specify this sample count, so it is an explicit
implementation choice. Recovery queries the 15 nearest candidate locations
using a haversine KNN index, selects the majority POI ID (ties go to the
smallest ID), then uses the nearest matching candidate’s original POI
coordinates. The random seed is 42 by default.

Build the recovered model-input sequences:

```powershell
python -m datasets.build_recovered_sequences

python -m datasets.build_recovered_sequences `
  --input data/noisy/geolife/geolife_checkins_random_recovered.csv.gz `
  --metadata data/processed/geolife/sequences/sequence_metadata.csv `
  --output data/noisy/geolife/sequences/geolife_random_recovered_sequences_v2.npz
```

The default command builds distance-recovered sequences. For both conditions,
the historical input POI IDs and coordinates come from the recovery output;
the next-POI target remains the original clean `poi_id`. This prevents
evaluation from treating a recovery mistake as ground truth.

For the “without location recovery” ablation, build sequences from noisy
coordinates. Example for distance noise:

```powershell
python -m datasets.build_noisy_sequences `
  --input data/noisy/geolife/geolife_checkins_distance_noise.csv.gz `
  --metadata data/processed/geolife/sequences/sequence_metadata.csv `
  --poi-profile data/processed/geolife/poi/poi_profile.csv `
  --output data/noisy/geolife/sequences/geolife_distance_noisy_sequences_v2.npz
```

This ablation assigns input POI IDs from the nearest POI to each noisy
coordinate; its targets are still clean. Keep the per-user split files fixed
across conditions so each model uses the same sample IDs and held-out examples.

## 4. Model and training

### 4.1 Local recommendation model

The local model uses 128-dimensional POI embeddings and 128-dimensional
hour-of-week embeddings. Feature attention combines these representations,
then a GRU with hidden size 512 models the sequence. Temporal/spatial weighting
uses `beta=0.1` and `eta=1000`; a spatial preference term is added to the POI
logits. The model predicts over the project’s encoded POI vocabulary.

### 4.2 Personalized objective and adaptive clustering

Each client keeps its own model state. Local optimization uses cross-entropy
plus a regularization term that pulls the client model toward its assigned
cluster model:

```text
client loss = next-POI cross-entropy + gamma * L2(client parameters, cluster parameters)
```

The implementation uses the L2 distance itself, rather than its square, and
does not divide it by the number of parameters. After local client updates,
the server-side clustering code builds deterministic, memory-bounded
signatures with a default sampling budget of 8,192 model parameters per
client, standardizes them across clients, learns soft client-to-cluster
assignments with Gumbel-Softmax, and forms full cluster model states by
assignment-weighted averaging. The next round uses the cluster models to
guide personalization.

The main saved CPF-POI configuration is:

| Setting | Value |
|---|---:|
| Federated rounds | 15 |
| Local epochs per round | 1 |
| Batch size | 20 |
| Client learning rate | 1e-4 |
| GeoLife gamma | 1e-4 |
| Number of clusters, K | 10 |
| Clustering learning rate | 8e-2 |
| Gumbel-Softmax temperature | 1e-2 |
| Clustering epochs per round | 15 |
| Signature budget | 8,192 |
| Seed | 42 |

The trainer uses fixed round counts; it does not implement the paper’s
early-stopping protocol. Signature sampling and the differentiable
distance-to-soft-centroid objective are implementation choices; the paper’s
pairwise-similarity expression is not sufficiently unambiguous to reproduce
literally.

The saved Per-FedAvg baseline uses `beta=1e-4`, which differs from the paper's
setting. See the [coverage report](results/paper_analysis/figure_coverage.csv)
for this and other experiment-specific caveats.

### 4.3 Train and evaluate a new run

Use a unique label: each new trainer invocation initializes client states from
a fresh common model, so reusing a label overwrites that label’s checkpoint
states. Example:

```powershell
python -m training.train_adaptive_cpf_poi `
  --sequence-file data/noisy/geolife/sequences/geolife_distance_recovered_sequences_v2.npz `
  --label reproduction_distance_run `
  --rounds 15 --local-epochs 1 --batch-size 20 `
  --lr 1e-4 --gamma 1e-4 --clusters 10 `
  --cluster-lr 8e-2 --temperature 1e-2 `
  --cluster-epochs 15 --signature-budget 8192 --seed 42
```

The run writes round metadata below
`checkpoints/cpf_poi/reproduction_distance_run/` and personalized client model
states below its `clients/` subdirectory. To evaluate those client states:

```powershell
python -m evaluation.evaluate_personalized_cpf `
  --checkpoint-root checkpoints/cpf_poi/reproduction_distance_run/clients `
  --sequence-file data/noisy/geolife/sequences/geolife_distance_recovered_sequences_v2.npz `
  --label reproduction_distance_run
```

The evaluator writes per-client metrics, train-size bins, and a summary below
`results/cpf_poi/`. Its label controls the result filenames. Read each script’s
`--help` output before changing paths or parameters. Other trainer/evaluator
entry points exist for the project’s baselines, but those local-model
comparisons are not the complete set of paper baselines.

## 5. Evaluation and result interpretation

The evaluator reports:

- **Acc@1**: fraction of test targets ranked first.
- **Acc@5**: fraction ranked in the top five.
- **MRR**: mean reciprocal rank over the full POI ranking, not just the top
  five.
- **Micro average**: sample-weighted average across test examples.
- **Macro average**: equal-weight average of per-client metrics.

The validated main table uses 121 test clients and 6,853 test samples. The
table below gives the **micro** scores as percentages. Use
[`validated_main_results.csv`](results/paper_analysis/validated_main_results.csv)
for full precision and macro metrics.

| Method / condition | Acc@1 | Acc@5 | MRR |
|---|---:|---:|---:|
| CPF-POI, clean | 2.2618 | 6.9459 | 5.1927 |
| CPF-POI, distance recovered | 2.1305 | 6.7562 | 4.9645 |
| CPF-POI, random recovered | 2.0867 | 6.6540 | 4.9242 |
| CPF-POI without recovery, distance noise | 2.0867 | 6.3768 | 4.9085 |
| CPF-POI without recovery, random noise | 2.1013 | 6.3330 | 4.9415 |
| CPF-POI without clustering, distance recovered | 2.1305 | 6.6394 | 4.9446 |
| Same local model + FedAvg, distance recovered | 0.5545 | 2.3785 | 1.8051 |
| Same local model + Per-FedAvg, distance recovered | 0.9631 | 4.3339 | 3.0691 |
| Same local model + FedAvg, random recovered | 0.4961 | 2.4515 | 1.8143 |
| Same local model + Per-FedAvg, random recovered | 0.9339 | 4.2901 | 3.0539 |

In the saved same-local-model comparisons, CPF-POI has higher scores than
FedAvg and Per-FedAvg on all three listed metrics. This supports that
**within-project comparison only**. It does not show superiority over every
paper baseline, which uses different recommendation architectures and
additional methods.

### Comparison with paper Table III

[`table3_cpf_comparison.csv`](results/paper_analysis/table3_cpf_comparison.csv)
compares the paper’s CPF-POI GeoLife values with local sample-weighted scores:

| Condition | Metric | Paper (%) | Local (%) | Local minus paper (percentage points) |
|---|---|---:|---:|---:|
| Clean | Acc@1 | 3.4677 | 2.2618 | -1.2059 |
| Clean | Acc@5 | 8.7231 | 6.9459 | -1.7772 |
| Clean | MRR | 5.6555 | 5.1927 | -0.4628 |
| Distance recovered | Acc@1 | 3.2709 | 2.1305 | -1.1404 |
| Distance recovered | Acc@5 | 8.3013 | 6.7562 | -1.5451 |
| Distance recovered | MRR | 5.3933 | 4.9645 | -0.4288 |
| Random recovered | Acc@1 | 3.0388 | 2.0867 | -0.9521 |
| Random recovered | Acc@5 | 7.9687 | 6.6540 | -1.3147 |
| Random recovered | MRR | 5.0778 | 4.9242 | -0.1536 |

The paper uses 86 selected users; the local test results use 121 clients. The
local values are micro averages, and the paper’s aggregation protocol may also
differ. These values are useful context, not a controlled, like-for-like
benchmark. Local results are below the paper’s reported values.

## 6. Tables, reports, and figures in this repository

The paper-analysis outputs are in
[`results/paper_analysis/`](results/paper_analysis/). Use the validated CSVs
instead of historical result summaries unless a file is explicitly approved
and validated.

| Artifact | What it contains |
|---|---|
| `validated_main_results.csv` | Validated per-condition/per-method micro and macro metrics |
| `table3_cpf_comparison.csv` | Local CPF-POI metrics versus paper Table III, including cohort and aggregation caveats |
| `figure_coverage.csv` | Status and limitations for each reproduced or partial paper item |
| `experiment_manifest.csv`, `experiment_registry.csv` | Experiment inventory and validation status; quarantined historical runs are not final results |
| `embedding_distance_summary.csv`, `embedding_analysis_clients.csv` | Supporting data for the Figure 8 embedding analysis |
| `checkpoint_runtime_proxy.csv` | Filesystem timestamp-based runtime proxy used for Figure 11 |

Generated visual artifacts under
[`results/paper_analysis/figures/`](results/paper_analysis/figures/):

| Figure/artifact | Interpretation and limitation |
|---|---|
| `main_results.png` | Local main-condition metric comparison |
| `figure5_geolife_client_cdfs.png` | GeoLife client-level CDFs for Acc@1 and MRR; available methods use the CPF local model |
| `figure7_cluster_sizes.png` | Adaptive cluster-size distribution; cluster labels are permutation-invariant |
| `figure8_embedding_distances.png` | Same-POI embedding Euclidean distances within/across two clusters, using four selected clients; descriptive, small-sample analysis |
| `figure9_hyperparameters.png` | Partial K/gamma sweep; K=20 and gamma=1e-6 are missing |
| `figure10_noise_conditions.png` | Available noise-condition comparison, not the paper’s full noise-severity sweep or architecture baselines |
| `figure11_checkpoint_runtime_proxy.png` | GeoLife checkpoint write-time intervals; not the paper’s measured Gowalla runtime benchmark |
| `ablation_comparison.png` | Local recovery and no-clustering ablation comparisons; not equivalent to all paper Table V rows |
| `recovery_diagnostics.png` | Synthetic recovery checks and diagnostics |
| `table3_cpf_comparison.png` | Visual version of the Table III comparison; cohort differs |

Paper Figure 6 is Gowalla-specific and is not reproduced. Paper Table IV’s
exact selected-client IDs are not encoded in this project. The saved CFL
assignments are highly imbalanced and include non-converged runs, so they are
excluded from the validated comparison.

To regenerate the analysis after restoring the needed result files and
checkpoints:

```powershell
python -m visualization.create_paper_figures
```

The Figure 8 diagnostic can be skipped with
`--skip-embedding-analysis`. The generator validates compatible populations
and finite metrics; it does not recreate missing experiments or infer absent
paper values.

## 7. What is and is not included on GitHub

The repository’s `.gitignore` excludes `data/`, `checkpoints/`, `.venv/`,
backups, and the patch bundle. The local checkpoint folders are very large
(about 107 GB in the root checkpoint tree and about 74.5 GB in the extra
patch/sweep bundle). They were kept on disk but should not be committed to
ordinary Git history. Generated figures and compact analysis tables are kept
so readers can inspect the completed analysis without downloading model
states.

Consequently, a fresh GitHub clone can read the code, tests, reports, tables,
and figures, but cannot retrain or regenerate every checkpoint-dependent
figure without separately obtaining GeoLife, rebuilding derived inputs, and
running the experiments. Do not publish raw or derived location data without
confirming its distribution terms and privacy implications. This project is
an experimental implementation, not a privacy certification: federated
training code alone does not provide differential privacy or secure
aggregation.

## 8. Validation and responsible claims

Run tests from the project root:

```powershell
python -m pytest tests -v
```

The saved validation run completed all seven discovered tests. Training
results are hardware-, dependency-, and seed-sensitive; exact numerical
equality with the saved outputs is not guaranteed. The published results
should be described with their condition, metric, cohort, and aggregation
method. Do not present this as a full reproduction of the paper or claim that
CPF-POI beats all of the paper’s methods based only on the local-model
FedAvg/Per-FedAvg comparison.
