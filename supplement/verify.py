"""Verify derived physical data and archived deployed code against the sealed bundle."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8)


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert digest(ROOT / name) == expected, name
    sources = {(r["meter_position"], str(r["slot"])): r["sha256"] for r in read("physical_source_index.json")}
    trials = {(r["board"], r["slot"]): r for r in rows("../evidence/physical_trials.csv") if r["status"] == "VALID"}
    assert set(sources) == set(trials) and len(trials) == 552
    phases = defaultdict(set)
    for record in rows("physical_energy_by_phase.csv"):
        key = record["meter_position"], record["slot"]
        phase = record["phase"]
        assert phase not in phases[key]
        phases[key].add(phase)
        assert record["source_sha256"] == sources[key]
        assert close(record["mean_input_w"], float(record["energy_j"]) / float(record["elapsed_s"]))
        assert phase != "replay" or close(trials[key]["energy_j"], record["energy_j"])
    assert set(phases) == set(trials) and all(p == {"idle", "replay", "tail"} for p in phases.values())
    processing = defaultdict(set)
    for record in rows("physical_scored_block_detection.csv"):
        key = record["meter_position"], record["slot"]
        board = record["processing_board"]
        assert board not in processing[key]
        processing[key].add(board)
        assert record["source_sha256"] == sources[key]
        count = [int(record[x]) for x in ("tp", "fp", "tn", "fn", "unknown")]
        assert sum(count) == int(record["eligible"])
        assert close(record["coverage"], (sum(count) - count[-1]) / int(record["eligible"]))
    assert set(processing) == set(trials)
    assert all(p == {"pi4b", "pi4b8g", "pi5"} for p in processing.values())
    modules = read("deployed_module_mapping.json")
    assert len(modules) == 27 and len({(m["processing_board"], m["module"]) for m in modules}) == 27
    for module in modules:
        assert digest(ROOT / module["included_path"]) == module["deployed_sha256"]
    print("PASS: all 1,656 measured energy phases, 1,656 physical scored-block confusion records and 27 board/module bindings.")


if __name__ == "__main__":
    main()
