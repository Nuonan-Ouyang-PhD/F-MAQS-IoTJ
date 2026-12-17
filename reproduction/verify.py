"""Check the derived F-MAQS reproduction bundle entirely offline (Python 3.9+)."""
from collections import Counter, defaultdict
import csv
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "fmaqs_shield"
T95 = {7: 2.446912, 8: 2.364624, 9: 2.306004}


def read(name):
    folder = "supplement" if name in {"physical_energy_by_phase.csv", "physical_scored_block_detection.csv"} else "evidence"
    with (ROOT / folder / name).open(newline="", encoding="utf-8") as stream:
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



def verify_physical_blocks():
    boards = ("pi4b", "pi4b8g", "pi5")
    support = {"benign": (0, 1946, 6), "merlin": (4282, 38, 0),
               "mirai-infection": (4297, 23, 0)}
    trials = read("physical_trials.csv")
    assert [r for r in trials if r["status"] != "VALID"] == read("physical_missingness.csv")
    expected = {
        (r["board"], r["slot"], r["case"], r["method"], r["seed"], processor)
        for r in trials if r["status"] == "VALID" for processor in boards
    }
    fields = ("meter_position", "slot", "case", "method", "seed", "processing_board")
    actions = read("physical_action_counts.csv")
    detection = read("physical_scored_block_detection.csv")
    for records in (actions, detection):
        keys = {tuple(r[k] for k in fields) for r in records}
        assert keys == expected and len(records) == len(keys) == 1656

    for r in actions:
        scored, warmup = (33, 0) if r["case"] == "benign" else (72, 12)
        counts = [int(r[f"action_{i}"]) for i in range(4)]
        assert min(counts) >= 0 and sum(counts) == int(r["scored_windows"]) == scored
        assert int(r["warmup_windows"]) == warmup and int(r["windows"]) == scored + warmup
        if r["method"] in ("fixed_high_quality", "rule_shield"):
            assert counts[0] == scored
        if r["method"] == "fixed_low_cost":
            assert counts[3] == scored

    groups = defaultdict(list)
    for r in detection:
        tp, fn, fp, tn, unknown = (int(r[k]) for k in ("tp", "fn", "fp", "tn", "unknown"))
        assert min(tp, fn, fp, tn, unknown) >= 0
        assert (tp + fn, fp + tn, unknown) == support[r["case"]]
        matched = tp + fn + fp + tn
        assert matched + unknown == int(r["eligible"])
        equal(matched / (matched + unknown), r["coverage"])
        equal(fp / (fp + tn), r["fpr"])
        if tp + fn:
            equal(tp / (tp + fn), r["recall"])
            equal(tp / (tp + fp), r["precision"])
            equal(2 * tp / (2 * tp + fp + fn), r["f1"])
        else:
            assert r["recall"] == r["f1"] == r["precision"] == ""
        if r["processing_board"] == r["meter_position"]:
            metric = "fpr" if r["case"] == "benign" else "f1"
            groups[r["meter_position"], r["case"], r["method"]].append(float(r[metric]))

    assert sum(map(len, groups.values())) == 552
    print("S-VIII means and n: F-MAQS, fixed low-cost, matched FedAvg")
    for board in boards:
        for case in support:
            values = []
            for method in (REFERENCE, "fixed_low_cost", "matched_fedavg_shield"):
                rates = groups[board, case, method]
                values.append(f"{mean(rates):.5f} ({len(rates)})")
            print(board, case, *values)
    print("Verified 1,656 physical scored-block records and 1,656 action records.")



def verify_support():
    phases = read("physical_energy_by_phase.csv")
    valid = {(t["board"],t["slot"]):t for t in read("physical_trials.csv") if t["status"]=="VALID"}
    assert len(valid) == 552
    assert len(phases) == 1656
    assert {(r["meter_position"],r["slot"],r["phase"]) for r in phases} == {
        (b,s,p) for b,s in valid for p in ("idle","replay","tail")}
    for r in phases:
        t = valid[r["meter_position"],r["slot"]]
        assert all(t[k] == r[k] for k in ("seed","method","case"))
        equal(float(r["energy_j"]) / float(r["elapsed_s"]), r["mean_input_w"])
        if r["phase"]=="replay":
            equal(float(t["energy_j"]),r["energy_j"])
    feedback = read("physical_feedback_audit.csv")
    assert len(feedback)==1656 and all(f["optimizer_updates"]=="0" and f["logical_delay_windows"]=="2" for f in feedback)
    clients = read("training_client_diagnostics.csv")
    assert len(clients)==162 and all(t["windows"]=="72" and t["optimizer_steps"]=="11" and float(t["epsilon"])==1 for t in clients)
    assert sum(int(t["feedback_events"]) for t in clients)==11664
    assert all(t["logical_label_delay_windows"]=="2" and t["tail_feedback_events"]=="2" for t in clients)
    groups = defaultdict(list)
    for r in read("training_participation.csv"):
        groups[r["seed"],r["method"],r["selector"]].append(r)
    assert len(groups)==36
    for rows in groups.values():
        x = [int(r["selected"]) for r in rows]
        assert len(rows)==3 and sum(x)==4
        gini = sum(abs(a-b) for a in x for b in x)/(2*len(x)*sum(x))
        for r in rows:
            equal(gini,r["selected_gini_group"])
            assert r["selected"]==r["accepted"] and r["installed"]=="2"
    print("Verified 1,656 phase records, 552 replay integrals against the trial table, frozen evaluation, 11,664 training feedback events and 36 participation groups.")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    verify_support()
    verify_physical_blocks()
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
    contrasts = read("paired_contrasts.csv")
    hits = Counter((r["outcome"], r["comparator"], float(r["mean_difference"]) > 0)
                   for r in contrasts if float(r["p_holm"]) < .05)
    assert hits == {("whole_board_dc_j","fixed_low_cost",True):5,
                    ("modeled_f1","fixed_low_cost",False):6,
                    ("modeled_fpr","fixed_low_cost",False):3}
    assert Counter(int(r["n"]) for r in contrasts if r["outcome"]=="whole_board_dc_j") == {9:38,8:12,7:4}
    print("Holm < .05 vs fixed low-cost: 5 higher measured energy, 6 lower simulated F1, 3 lower simulated FPR.")
    print("Verified:",dict(status),"and 108 contrasts across 18 Holm families")


if __name__ == "__main__":
    main()
