# Additional sealed evidence

This supplement adds derived tables and source bindings from the sealed lab runs. The original evidence ZIP remains byte-identical.

| File | Grain and units |
|---|---|
| `physical_energy_by_phase.csv` | 552 valid episodes × idle, replay, tail on the metered board. J, seconds and average input W (J/s). Sampling-quality columns describe the entire meter capture and repeat across the three phases. The primary outcome is the complete replay phase, including configured warm-up. |
| `physical_scored_block_detection.csv` | 552 valid episodes × three processing boards. Confusion counts and rates on the registered hardware blocks, conditional on eligible matched labels. These observations reuse the same acquisitions. Use the separate full-view offline detector or simulation files for full Gotham comparisons. |
| `physical_source_index.json` | One project-relative sealed metrics source and SHA-256 per valid trial. |
| `physical_archive_seals.json` | Three original board-batch archive hashes and recorded disposition counts. |
| `prescore_protocol_addenda.json` | Frozen block eligibility criteria, causal checkpoint amendment and independent data gate. |
| `deployed_module_mapping.json` | SHA-256 matches for nine algorithm modules against each of the three physical deployment manifests. `deployed_modules/` stores one copy of each exact matching version. The deployment records are distinct from the Git snapshot made after the study. |

Missing episodes remain absent from the phase and scored-block tables and are described in the main disposition ledger. Blank rates are undefined. The supplementary verifier checks file integrity, replay energy against the canonical ledger, confusion matrix counts, and deployed code digests. It works on exported data and requires Python 3.9 or later.
