# Source audit findings

## P0 — Results to quarantine, not delete

The previous noisy/recovered metrics should be preserved as historical logs, but not used as the final comparison table. The defects below affect either input identity, target labels, or the actual noise distribution.

### A. Ground-truth POI leakage in `w/o LocRec`

Old behavior: the noisy sequence input took `poi_sequences` from the unchanged original `poi_id` column. Only coordinates were perturbed. Thus the ablation did not remove access to the true POI identity. It tested “true POI ID + noisy coordinate,” not “unrecovered noisy POI ID + noisy coordinate.”

Replacement behavior: each noisy coordinate is assigned the nearest ID in the POI profile without using the synthetic KNN candidate set or CPF-POI recovery. This is a stated operational assumption because the official repository available online does not publish its preprocessing pipeline. The original `poi_id` remains as the label source.

### B. Recovery output used as target

Old behavior: both historical input IDs and the t+1 target came from `recovered_poi_id`. That makes evaluation score the next-POI prediction against the recovered label rather than the original known target. Replacement behavior uses recovery only on the history input; t+1 target comes from the original `poi_id`. It checks `sequence_metadata.csv:target_poi` whenever present.

### C. Distance-noise scale

Old behavior: the Lambert-W `rho` is applied after being interpreted as metres. The paper equation adds `rho` directly to degree-valued longitude/latitude; with `zeta=10000`, the old code therefore applies the sampled offset at a second smaller scale. Replacement behavior applies `rho` to the coordinate values and computes actual displacement in metres only as a diagnostic.

### D. Same-label retraining could continue stale client states

Old behavior: `initialize_client_states` wrote an initial state only when a user checkpoint didn't exist. Re-running the same label could silently reuse prior client weights while resetting clustering state. Replacement behavior always starts client states from the current fresh model. This matches how the script currently operates because it does not expose a complete resume mode.

## Additional controlled-comparison issues from the run history

- Full CPF-POI was run with `gamma=1e-4`, while the final `w/o LocRec` reruns were marked `gamma1e5` and used `gamma=1e-5`. Use a common value across those conditions.
- Per-FedAvg runs used `meta-lr=1e-4`; the paper's baseline setup reports beta learning rate `0.001`. Existing results are comparable to each other if the same `1e-4` setting is used throughout, but this is a reported deviation from the paper and should be corrected if strict reproduction is the goal.
- The recorded CFL run did not meet the configured convergence condition by round 200 (per the run notes). It should be labelled non-converged/incomplete for comparison, not silently treated as a successful CFL endpoint.

## Minimum retraining after applying the data patch

Since the noise generator, noisy inputs, and target labels are corrected, at least regenerate and retrain:

- full CPF-POI on distance recovered and random recovered data;
- Per-FedAvg on distance recovered and random recovered data;
- FedAvg on the same recovered variants if included in the final table;
- CPF-POI `w/o LocRec` on distance noisy and random noisy data.

Clean-data experiments need not be rerun because the clean sequence files are unchanged. Existing files and checkpoints are not removed by this patch; generated noisy CSVs are backed up by the included rebuild script and v2 NPZs use new names.
