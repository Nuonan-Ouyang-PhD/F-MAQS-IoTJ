"""Verify existing F-MAQS numerical evidence without device or network access."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from verify import main as verify_paired

ROOT = Path(__file__).resolve().parent
ACTIONS = ("TinyDL", "FFNN", "CNN", "FISVDD")


def rows(name):
    with (ROOT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read(name):
    return json.loads((ROOT / name).read_text())


def verify_manifest():
    entries = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", maxsplit=1)
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT)
        assert not path.is_symlink() and name not in entries
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        entries[name] = digest
    actual = {f.relative_to(ROOT).as_posix() for f in ROOT.rglob("*") if f.is_file()}
    assert actual - {"SHA256SUMS"} == set(entries)


def verify_detection():
    matrices = defaultdict(Counter)
    views = defaultdict(set)
    row_number = 0
    with gzip.open(ROOT / "offline_detection_rows.csv.gz", "rt", newline="") as stream:
        for row_number, row in enumerate(csv.DictReader(stream), 1):
            assert int(row["row"]) == row_number
            case, y = row["case"], int(row["label"])
            assert y in (-1, 0, 1)
            views[case].add(row["view_code"])
            for detector in ACTIONS:
                score = float(row[detector])
                assert 0 <= score <= 1 and math.isfinite(score)
                counts = matrices[case, detector]
                counts["eligible"] += 1
                outcome = "unknown" if y == -1 else (
                    ("tp" if score >= 0.5 else "fn") if y == 1 else ("fp" if score >= 0.5 else "tn")
                )
                counts[outcome] += 1
    assert row_number == 162823 and len(matrices) == 12
    assert {case: len(v) for case, v in views.items()} == {"benign": 2, "merlin": 1, "mirai-infection": 1}
    for row in rows("detector_counts.csv"):
        counts = matrices[row["case"], row["detector"]]
        assert all(counts[field] == int(row[field]) for field in ("eligible", "unknown", "tp", "tn", "fp", "fn")), row


def verify_training_and_resources():
    training = read("training_checkpoint_index.json")
    assert len(training) == 54 and len(read("training_attempts_not_accepted.json")) == 6
    by_seed = defaultdict(set)
    for row in training:
        by_seed[row["seed"]].add((row["initial_critic_sha256"], row["input_inventory_sha256"]))
        assert len(row["clients"]) == 3 and len(row["proof"]["sha256"]) == 64
    assert len(by_seed) == 9 and all(len(v) == 1 for v in by_seed.values())
    learning = rows("training_reward_feedback.csv")
    assert len(learning) == 11664
    for r in learning:
        assert int(r["due_window"]) - int(r["observed_window"]) == 2
        if r["total_reward"]:
            assert math.isclose(float(r["total_reward"]),
                sum(float(r[k]) for k in ("utility", "energy", "latency", "thermal", "switch")), abs_tol=1e-12)
    assert len(read("federated_rounds.json")) == 72
    missing = read("physical_dispositions.json")
    assert len(missing) == 15 and all(r["energy_j"] is None for r in missing)
    registered = {(r["board"], int(r["slot"]), r["status"], r["reason"]) for r in rows("physical_missingness.csv")}
    assert registered == {(r["meter_position"], r["slot"], r["status"], r["reason"]) for r in missing}
    counts = rows("physical_action_counts.csv")
    assert len(counts) == 1656 and all(sum(int(r[f"action_{i}"]) for i in range(4)) == int(r["scored_windows"]) for r in counts)
    assert all(int(r["any_action_masked"]) == 0 and int(r["confidence_fallback_recorded"]) == 0 for r in counts)
    timeline = rows("physical_feedback_audit.csv")
    assert len(timeline) == 1656 and all(r["optimizer_updates"] == "0" and r["logical_delay_windows"] == "2" for r in timeline)


def verify_simulation():
    original = read("simulation_full_records.json")
    expected = {}
    for r in original:
        key = r["case"], r["board_resource_proxy"], r["method"], r["selector"], r["seed"]
        assert key not in expected
        expected[key] = r["score"]
        assert sum(r["actions"].values()) == r["admitted_windows"]
    assert len(expected) == 729
    assert Counter(k[3] == "resource_fair" for k in expected) == {True: 567, False: 162}
    for r in rows("simulation_trials.csv"):
        key = r["case"], r["board"], r["method"], r["selector"], int(r["seed"])
        score = expected[key]
        assert all(score[k] == int(r[k]) for k in ("eligible", "unknown", "tp", "tn", "fp", "fn"))
        assert math.isclose(score[r["endpoint"]], float(r["value"]), abs_tol=1e-12)


if __name__ == "__main__":
    verify_manifest()
    verify_detection()
    verify_simulation()
    verify_training_and_resources()
    verify_paired()
    print("PASS: 162,823 detector rows, 12 matrices, 729 simulations, 54 checkpoint proofs, 11,664 feedback rows, 72 rounds, all physical dispositions and 108 contrasts.")
