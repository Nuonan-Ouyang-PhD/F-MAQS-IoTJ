"""Check the derived F-MAQS reproduction bundle entirely offline (Python 3.9+)."""
from collections import Counter, defaultdict
import csv
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
REFERENCE = "fmaqs_shield"
T95 = {7: 2.446912, 8: 2.364624, 9: 2.306004}


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build_values():
    measured, modeled = {}, {}
    trials = read("physical_trials.csv")
    status = Counter(t["status"] for t in trials)
    assert status == dict(VALID=552, EXCLUDED=9, ABORTED_ORIGINAL_PROTOCOL=1, ABORTED_AUTHOR_DECISION=5)
    expected = {(r["board"], r["case"], r["method"], r["seed"]) for r in trials}
    assert len(expected) == len(trials) == 567
    for trial in trials:
        if trial["status"] == "VALID":
            key = tuple(trial[k] for k in ("board", "case", "method", "seed"))
            measured[key] = float(trial["energy_j"])
        else:
            assert trial["energy_j"] == ""
    simulated = read("simulation_trials.csv")
    assert len(simulated) == 729
    assert len({tuple(r[k] for k in ("board", "case", "method", "seed", "selector")) for r in simulated})==729
    for trial in simulated:
        if trial["selector"] == "resource_fair":
            key = tuple(trial[k] for k in ("board", "case", "method", "seed"))
            modeled[key] = float(trial["value"])
    assert len(modeled) == 567
    return measured, modeled, status


def equal(a, b):
    assert isclose(a, float(b), rel_tol=0.0, abs_tol=1e-10), (a,b)


def verify_pair_metrics(measured, modeled):
    families = defaultdict(list)
    for row in read("paired_contrasts.csv"):
        dataset = measured if row["outcome"] == "whole_board_dc_j" else modeled
        prefix = row["board"], row["case"]
        reference = (*prefix, REFERENCE)
        comparator = (*prefix, row["comparator"])
        seeds = [str(i) for i in range(101, 110) if (*reference,str(i)) in dataset and (*comparator,str(i)) in dataset]
        n = len(seeds)
        assert n == int(row["n"]) and " ".join(seeds) == row["paired_seeds"] and row["planned_n"] == "9"
        differences = [dataset[(*reference,s)] - dataset[(*comparator,s)] for s in seeds]
        effect = mean(differences)
        width = T95[n] * stdev(differences) / n**.5
        equal(effect, row["mean_difference"])
        equal(effect-width, row["ci_low"])
        equal(effect+width, row["ci_high"])
        ranked = (abs(sum(d*s for d,s in zip(differences,signs))/n) for signs in product((-1,1), repeat=n))
        p = sum(x >= abs(effect)-1e-12 for x in ranked)/2**n
        equal(p, row["p_sign_flip"])
        families[(*prefix,row["outcome"])].append((p,row["p_holm"]))
    assert len(families) == 18
    for tests in families.values():
        assert len(tests) == 6
        running = 0
        for rank,(p,adjusted) in enumerate(sorted(tests)):
            running = max(running,min(1,(6-rank)*p))
            equal(running, adjusted)


def main():
    source = read("detector_counts.csv")
    assert len(source)==12
    eligible = {}
    for r in source:
        tp,fn,fp,tn,unknown,total = (int(r[k]) for k in ("tp","fn","fp","tn","unknown","eligible"))
        assert tp+fn+fp+tn+unknown==total
        eligible[r["case"]]=total
        print(r["case"],r["detector"],"recall",f"{tp/(tp+fn):.6f}" if tp+fn else "N/A",
              "FPR",f"{fp/(fp+tn):.6f}","coverage",f"{(total-unknown)/total:.6f}")
    assert sum(eligible.values())==162823
    measured,modeled,status=build_values()
    verify_pair_metrics(measured,modeled)
    print("Verified:",dict(status),"and 108 contrasts across 18 Holm families")


if __name__ == "__main__":
    main()
