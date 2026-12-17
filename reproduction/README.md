# Reproducing the quantitative results

Use the three checks in the [root guide](../README.md) before rendering tables. Files in this directory read the original evidence and supplement in place. All commands below run from the repository root.

## Source map

Paths without a folder prefix are relative to [evidence](../evidence). The two phase and scored-block files are in [supplement](../supplement).

| Output | Inputs | Interpretation |
|---|---|---|
| State, training and Fig. 1 | model_and_optimizer_parameters.json, training_client_diagnostics.csv, training_reward_feedback.csv | The decision cycle is a schematic. Only the critic is exchanged. Training and evaluation have different update rules. |
| Coverage, Fig. 2 and S-I | detector_counts.csv, offline_detection_rows.csv.gz, hardware_and_action_costs.json | A prefix has four scores. Unknown labels count toward coverage only. Normal has no positive class. Board costs are calibrated estimates in J per window. |
| Fig. 3 and S-VII | simulation_trials.csv | Per-seed rates averaged over nine seeds. The main comparison uses seven methods. Two additional profiles vary participant selection. Modeled FPR on Normal uses its own denominator. |
| Fig. 4, Table III and S-II | paired_contrasts.csv, physical_trials.csv, simulation_trials.csv | F-MAQS minus comparator. Energy in J, simulated F1 and FPR as fractions. Paired intervals are nominal. Exact two-sided sign flips and Holm correction use the actual seed intersections. |
| S-III | physical_missingness.csv, physical_trials.csv | All 15 missing endpoints remain blank. Eight UDP failures, one coverage failure, one TCP timeout and five temperature-range interruptions. The trigger values and directions were unavailable. |
| S-IV | training_accounting.csv, training_participation.csv, training_client_diagnostics.csv | The selection Gini uses client counts within each training group. Frame sizes, TCP totals and workload datagrams have different scopes. Bytes do not identify radio-only energy. |
| S-V | thermal_validation_summary.csv, controlled_diagnostic_summary.json | Distinguish measured temperature under a synthetic workload, simulated thermal masks, synthetic update screening and modeled omissions. |
| S-VI | physical_diagnostics.csv, physical_action_counts.csv, physical_feedback_audit.csv, supplement/physical_energy_by_phase.csv | Action counts cover scored windows. Mask diagnostics and measured replay energy include warm-up. Each valid trial has separate idle, replay and tail records. |
| S-VIII | supplement/physical_scored_block_detection.csv, physical_trials.csv | For each valid trial, use the processing board connected to the meter. Mean rates over available seeds are descriptive. These short workloads differ from full views. |

## Regenerate the numerical LaTeX inputs

```sh
python3 -B reproduction/render_tables.py --matched > matched_rows.tex
python3 -B reproduction/render_tables.py > supplement_data.tex
```

The first command emits the nine paired rows for matched FedAvg. The second produces the detector, calibration, paired, disposition, communication, simulation and descriptive physical tables. It reproduces the numerical inputs, not narrative text. S-V and S-VI also use the scoped summaries listed above.

Each file in [figures](figures) compiles on its own with a standard TeX distribution containing TikZ and geometry. Values and drawing commands are editable in the source. The static plots correspond to this evidence snapshot. Figure 2 contains 20 estimable rates, Fig. 3 contains 42 means and Fig. 4 contains 54 effects with intervals and pair counts.

## Cross-checks

`verify.py` checks 1,656 phase records and the 552 complete replay values against the trial ledger. It also checks frozen evaluation, 11,664 training feedback events, selection Gini for 36 federated groups, physical block rates and action counts. The physical contrasts have 38 sets of nine pairs, 12 of eight and four of seven. Fourteen Holm-adjusted comparisons pass 0.05, all against fixed low-cost. Five show higher measured energy, six lower simulated F1 and three lower simulated FPR for F-MAQS.

The hashes in SHA256SUMS are relative to this directory. The original archives and their checksums remain separate.
