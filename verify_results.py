"""Cross-check default results with a scalar posterior and independent scoring."""
from collections import Counter
from itertools import groupby
from random import Random
from statistics import mean, stdev
from math import sqrt, isclose
import json
from pathlib import Path
from simulate import generate_game

with (Path(__file__).resolve().parent / "results.json").open() as source:
    result = json.load(source)
meta = result["experiment"]
N = meta["games_per_scale"]
R = meta["rolls_per_game"]
B = meta["batches_per_scale"]
assert (N, R, B, meta["seed"]) == (1000, 1000, 5, 20261203), "Run the default experiment before this check."
for item in result["settings"]:
    c = item["true_scale"]
    paired = []
    tallies = {}
    rules = {"matched": (c, .5), "baseline": (1, .5), "roll_only": None}
    if c == .5:
        rules.update({"low": (c, .3), "high": (c, .7)})
    for rule in rules:
        tallies[rule] = Counter()
    for batch in range(B):
        rng = Random(meta["seed"] + int(10*c)*1000 + batch)
        for _ in range(N//B):
            states, faces = generate_game(rng, c, R)
            posterior = {}
            for scale in {v[0] for v in rules.values() if v}:
                p = 1/3
                probs = []
                for i, face in enumerate(faces):
                    q = p if i == 0 else .05*scale+(1-.15*scale)*p
                    p = 3*q/(1+2*q) if face == 6 else 3*q/(5-2*q)
                    probs.append(p)
                posterior[scale] = probs
            # Find consecutive loaded runs using groupby, independently of full_episodes.
            episodes = []
            for state, grp in groupby(enumerate(states), key=lambda e:e[1]):
                indices = [i for i, _ in grp]
                if state and indices[0] > 0 and indices[-1] < R-1:
                    episodes.append(indices)
            accuracies = {}
            for rule, param in rules.items():
                pred = [x==6 for x in faces] if param is None else [p>param[1] for p in posterior[param[0]]]
                counts = tallies[rule]
                conf = Counter(zip(states,pred))
                counts.update(conf)
                accuracies[rule] = (conf[0,False]+conf[1,True])/R
                for ep in episodes:
                    band = "1–3" if len(ep)<=3 else "4–7" if len(ep)<=7 else "8+"
                    counts["episodes"] += 1
                    counts[band] += 1
                    hits = [i for i in ep if pred[i]]
                    if hits:
                        counts["hits"] += 1
                        counts["delay_sum"] += hits[0]-ep[0]
                    else:
                        counts["misses"] += 1
                        counts["miss"+band] += 1
            paired.append(accuracies["matched"]-accuracies["baseline"])
    for rule,counts in tallies.items():
        if rule=="low":
            exp = item["threshold_sensitivity"][0]
        elif rule=="high":
            exp = item["threshold_sensitivity"][2]
        else:
            exp = item[rule]
        calc = {
            "accuracy": (counts[0,False]+counts[1,True])/(N*R),
            "loaded_recall": counts[1,True]/(counts[1,True]+counts[1,False]),
            "fair_false_alarm": counts[0,True]/(counts[0,True]+counts[0,False]),
            "miss_rate": counts["misses"]/counts["episodes"],
            "delay_detected": counts["delay_sum"]/counts["hits"],
            "loaded_fraction": (counts[1,True]+counts[1,False])/(N*R),
            "complete_episodes": counts["episodes"],
        }
        for k,v in calc.items():
            assert isclose(v,exp[k],rel_tol=1e-10,abs_tol=1e-12),(c,rule,k,v,exp[k])
        for band in ("1–3","4–7","8+"):
            assert counts[band] == exp["miss_by_length"][band]["episodes"]
            assert isclose(counts["miss"+band]/counts[band],exp["miss_by_length"][band]["miss_rate"])
    d = mean(paired)
    se = stdev(paired) / sqrt(N)
    assert isclose(d,item["paired_accuracy_difference"],abs_tol=1e-12)
    for a,b in zip([d-1.96*se,d+1.96*se],item["paired_accuracy_95_interval"]):
        assert isclose(a,b,abs_tol=1e-12)
    print(f"Scale {c:g}: all rules, roll metrics, episode metrics, bins and paired intervals checked.")
print("Independent audit passed.")
