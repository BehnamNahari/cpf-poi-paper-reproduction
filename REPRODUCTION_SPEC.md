# CPF-POI Reproduction Specification

Paper: Adaptive Clustering Based Personalized Federated Learning Framework for Next POI Recommendation With Location Noise

## Goal
Independent reimplementation and experimental reproduction of the main CPF-POI pipeline and reported analyses.

## Datasets
- GeoLife: 86 selected users after preprocessing.
- Gowalla: 107 selected clients in the paper's experimental setup.

## Core preprocessing
- GeoLife: keep locations where the user stayed longer than 15 minutes.
- Each client keeps one user's trajectory locally.
- History sequence length: 20.
- Timestamp encoding: one-hot by hour in week = 168 categories.

## Noise
- Distance noise: distance-dependent distribution; smaller distance from the original coordinate has higher probability.
- Random noise: uniform within a preset geographic distance.
- Reported random-noise distances: 60 m for GeoLife, 5000 m for Gowalla.

## Location Recovery
- Build candidate noisy dataset I* from the global location profile.
- Recover a noisy coordinate using KNN over I*.
- KNN neighbors: 15.
- Recovery remains local and is not uploaded because it is parameter-free.

## Local recommendation model
- POI embedding + timestamp embedding.
- Attention-based fusion.
- GRU sequence modeling.
- Temporal-spatial weighting.
- Spatial preference in output layer.
- Hidden dimension: 512.

## Training
- Optimizer: Adam.
- Client learning rate: 1e-4.
- Batch size: 20.
- Client early stopping setting reported by paper: 4.
- Federated-learning early stopping setting reported by paper: 15.
- Temporal decay: 0.1.
- Spatial decay: 1000.
- Paper reports gamma = 1e-5 in the general training setup; later hyperparameter analysis reports best gamma = 1e-5 on Gowalla and 1e-4 on GeoLife.

## Adaptive clustering
- Candidate clusters K: 10 by default.
- Gumbel-Softmax temperature: 1e-2.
- Clustering optimizer: Adam.
- Initial clustering learning rate: 8e-2.
- Learning-rate decay is used.
- Clustering optimization epochs per FL iteration: 15.
- Cluster models are used as regularization guidance, not as a direct replacement for personalized client models.

## Main objective
Client:
L_c = prediction_loss + lambda * distance(local_model, cluster_model)

Server:
- learn client-to-cluster categorical assignments with Gumbel-Softmax.
- form cluster model parameters from clients assigned to each cluster.
- optimize the clustering objective and repeat alternatively with local training.

## Baselines to implement
1. Local POI models: GRU, FlashBack, DeepMove.
2. FL aggregation: FedAvg, PerFedAvg, CFL.
3. Federated POI frameworks: PriRec, PMF.

## Main reproduction experiments
- Main results on original / distance-noise / random-noise data.
- Client-level CDF analysis (Figure 5 / Figure 6).
- Adaptive clustering visualization (Figure 7).
- Selected-client comparison (Table IV).
- Ablation study (Table V).
- Same-POI embedding similarity analysis (Figure 8).
- Hyperparameter analysis for K and gamma (Figure 9).
- Noise-level analysis (Figure 10).
- Runtime / efficiency analysis (Figure 11).

## Reproduction rule
Do not invent unspecified implementation details silently. If a paper detail is underspecified, record it in a decision log and separate paper-faithful behavior from implementation assumptions.
