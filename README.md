# F-MAQS IoTJ research evidence

**F-MAQS: Federated Multi-Objective Deep Q-Learning for Resource-Constrained IoT Intrusion Detection**

This repository supports offline verification of the study’s quantitative results. The 17 December 2026 update adds editable figure sources, table generation and cross-checks against the same archived experiments. The sealed evidence files are unchanged.

## Reproduce the analysis

From the repository root, use Python 3.9 or later with assertions enabled. The checks use the standard library and need no device or network access.

```sh
python3 -B evidence/verify_full.py
python3 -B supplement/verify.py
python3 -B reproduction/verify.py
```

- [Result-to-data map and LaTeX table commands](reproduction/README.md)
- [Four editable vector figures](reproduction/figures)
- [Evidence definitions](evidence/README.md), [source index](evidence/SOURCE_INDEX.json) and [evidence limitations](evidence/LIMITATIONS.md)
- [Original numerical archive](archive/FMAQS_Final_Research_Evidence.zip) and [SHA-256](archive/SHA256SUMS)
- [Additional physical and deployment evidence](supplement/README.md)

## What is counted

| Evidence | Unit and scope |
|---|---|
| Training | 54 accepted groups across nine seeds, 11,664 training feedback events and 72 federated rounds. |
| Full-view detector inference | 162,823 eligible prefixes shared by four detectors. Of these, 161,467 have a unique matched label. |
| Full-view policy simulation | 567 primary records and 162 selector-control records. A board name identifies a modeled resource profile. |
| Physical measurement | 567 trials at three meter positions. 552 have valid complete replay energy. Nine exclusions and six discontinued trials remain missing. The 1,656 phase records refer to the same 552 trials. |
| Comparisons | 54 measured energy and 54 simulated quality contrasts in 18 six-comparison Holm families. Valid same-seed intersections determine the pair counts. |

The physical outcome is whole-board input in joules at a single metered endpoint, including replay warm-up. Simulated F1 and false-positive rate describe the named external cases. The two device views in the normal acquisition count as one acquisition. No physical energy value was imputed. The Pi5 sustained thermal check failed the specified criteria. Lack of a corrected difference from matched FedAvg does not establish equivalence.

## Provenance and scope

The evidence was sealed before this repository was created. The historical repository-status entry inside the archive describes the information available at sealing. The repository is an analysis snapshot, not the original acquisition environment. Raw network traffic, private laboratory traces, full training weights, editorial correspondence and submission files are outside this release. The offline checks start with archived numeric outputs. They neither rerun the experiments nor independently calibrate the meter.
