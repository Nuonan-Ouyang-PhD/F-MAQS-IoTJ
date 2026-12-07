# F-MAQS IoTJ research evidence

This private research repository accompanies **F-MAQS: Federated Multi-Objective Deep Q-Learning for Resource-Constrained IoT Intrusion Detection** (IoT-71527-2026). The evidence snapshot is dated 7 December 2026.

- [Evidence guide and field definitions](evidence/README.md)
- [Original 67-file evidence archive](archive/FMAQS_Final_Research_Evidence.zip) and [SHA-256](archive/SHA256SUMS)
- [Source index](evidence/SOURCE_INDEX.json) and [evidence limitations](evidence/LIMITATIONS.md)

The snapshot contains 54 accepted training groups, 567 registered physical trials with 552 valid complete energy measurements, 729 policy simulations, 162,823 offline detector score rows, and 108 paired contrasts. Fifteen trials lack complete energy. Measured energy, offline detector scoring, simulated policy outcomes and developmental diagnostics retain their original evidence classifications.

## Reproduce the numerical checks

Use Python 3.9 or later. The verifier uses the standard library.

```sh
python3 -B evidence/verify_full.py
```

The verifier checks the archived file digests, detector confusion matrices, simulated records, training and physical trial ledgers, paired intervals, exact sign-flip tests and Holm corrections. The deployed experiment source is identified by the original sealed hashes. This repository archives the reproduction bundle after the trials.

The evidence bundle was sealed before this repository was created. Its repository-verification note describes the provenance available at the time of sealing.

## Additional physical and deployment evidence

The [supplement](supplement/README.md) provides the three separate power phases per valid trial, physical block confusion counts, frozen eligibility addenda, board archive checksums and exact source matches for 27 board/module bindings.

```sh
python3 -B supplement/verify.py
```
