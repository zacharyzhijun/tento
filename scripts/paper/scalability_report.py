#!/usr/bin/env python3
"""The numbers of the two scalability experiments (workload.SCALABILITY), from the records that
run_tento.py wrote to ~/lbug_data/paper_eval/scalability: the median over the runs of each
configuration, as text and as scalability.csv beside the records.

HOPk (the routes of W1 with 1..k flights): calls, cost, seconds, the routes and end airports that
the query returns, and the F1 score of the end airports. The reference for 1..3 is W1's (Claude
Opus 5.5, reference/W1.json). For the other bounds it is derived from that one: the airports of
the reference that 1..k flights reach from New York's airports through airports of the reference.
From 1..3 on this is the reference itself, since no further airport of it is reached.

SGk (a subgraph of growing size as the input of the LLM): per subgraph, the input and output
tokens, the cost and the seconds, and the quality: the share of the (up to three) named friends
that are right, a friend being right if they have friendships among the others, at least as many
as the friend with the third most. The rule of the central members of W10, with one difference:
the share is taken of the number of friends that can be right when fewer than three can (a small
subgraph in which only one or two friends have a friendship), and a subgraph without any
friendship is left out.

Usage: scalability_report.py [--models h55 g38]
"""
import argparse
import collections
import csv
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload import SCALABILITY, SG_PERSONS  # noqa: E402

E = os.path.expanduser("~/lbug_data/paper_eval")
OUT = os.path.join(E, "scalability")
PRICE = {"g38": (0.825e-6, 4.125e-6), "h55": (0.10e-6, 0.50e-6)}  # as make_eval_table.PRICE
NYC = ["JFK", "LGA", "EWR"]


def rows_of(name):
    return list(csv.DictReader(open(os.path.join(E, "export", name))))


def f1(got, truth):
    got, truth = set(got), set(truth)
    hit = len(got & truth)
    if not hit:
        return 0.0
    p, r = hit / len(got), hit / len(truth)
    return 2 * p * r / (p + r)


def hop_truth():
    """For each bound k, the end airports of the reference that 1..k flights reach."""
    accepted = set(json.load(open(os.path.join(E, "reference", "W1.json")))["rows"][0][2])
    adj = collections.defaultdict(set)
    for f in rows_of("flight.csv"):
        adj[f["src"]].add(f["dst"])
    truth, frontier, reached = {}, set(NYC), set()
    for k in range(1, 10):
        frontier = {v for u in frontier for v in adj[u] if v in accepted}
        reached |= frontier
        truth[k] = set(reached)
    return truth


def friends_truth():
    nbr = collections.defaultdict(set)
    for k in rows_of("ldbc_knows.csv"):
        a, b = int(k["src"]), int(k["dst"])
        nbr[a].add(b)
        nbr[b].add(a)
    name = {int(p["id"]): f'{p["firstName"]} {p["lastName"]}' for p in rows_of("ldbc_person.csv")}
    return nbr, name


def central_score(rows, nbr, name):
    """The mean over the subgraphs of the share of right names among those that can be right."""
    total, scored = 0.0, 0
    for row in rows:
        p, answer = row[0], row[-1]
        friends = nbr[p] - {p}
        own = {f: len(nbr[f] & (friends - {f})) for f in friends}
        degree = collections.defaultdict(int)  # by full name: the best of the friends of that name
        for f, d in own.items():
            degree[name[f]] = max(degree[name[f]], d)
        least = max(sorted(own.values(), reverse=True)[2], 1)
        possible = min(3, sum(1 for d in own.values() if d >= least))
        if not possible:
            continue
        names = {str(n).strip() for n in (answer or [])} if isinstance(answer, list) else set()
        hits = sum(1 for n in names if degree.get(n, 0) >= least)
        total += min(hits, possible) / possible
        scored += 1
    return total / scored if scored else None


def runs(name, config, model):
    out = []
    for path in sorted(glob.glob(os.path.join(OUT, f"{name}-{config}-{model}-run*.json"))):
        d = json.load(open(path))
        if d.get("timeout"):
            out.append({"timeout": True})
        elif "error" in d or "seconds" not in d:
            out.append({"error": d.get("error", "")[:120]})
        else:
            u = d["usage"]
            pin, pout = PRICE[model]
            out.append({"seconds": d["seconds"], "calls": u["calls"], "inputs": u["llm_rows"],
                        "tokens_in": u["prompt_tokens"], "tokens_out": u["completion_tokens"],
                        "cost": u["prompt_tokens"] * pin + u["completion_tokens"] * pout,
                        "rows": d["results"][-1][-1]["rows"]})
    return out


def median(rs, key):
    return statistics.median(r[key] for r in rs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["h55", "g38"])
    args = parser.parse_args()
    truth = hop_truth()
    nbr, name = friends_truth()
    table = []
    for model in args.models:
        for q, spec in SCALABILITY.items():
            configs = ["default"] + list(spec.get("ablations", {})) if "hops" in spec else ["default"]
            for config in configs:
                rs = runs(q, config, model)
                ok = [r for r in rs if "seconds" in r]
                if not rs:
                    continue
                line = {"query": q, "config": config, "model": model, "runs": len(ok),
                        "timeouts": sum(1 for r in rs if r.get("timeout")),
                        "errors": sum(1 for r in rs if "error" in r)}
                if ok:
                    for key in ("calls", "inputs", "tokens_in", "tokens_out", "cost", "seconds"):
                        line[key] = median(ok, key)
                    if "hops" in spec:
                        line["hops"] = spec["hops"]
                        line["routes"] = statistics.median(r["rows"][0][0] for r in ok)
                        line["end_airports"] = statistics.median(r["rows"][0][1] for r in ok)
                        line["quality"] = statistics.median(
                            f1(r["rows"][0][2] or [], truth[spec["hops"]]) for r in ok)
                    else:
                        n = SG_PERSONS
                        line["friends"] = statistics.mean(row[1] for row in ok[0]["rows"])
                        line["friendships"] = statistics.mean(row[2] or 0 for row in ok[0]["rows"])
                        line["subgraphs"] = len(ok[0]["rows"])
                        for key in ("tokens_in", "tokens_out", "cost", "seconds"):
                            line[key + "_per_subgraph"] = line[key] / n
                        line["quality"] = statistics.median(
                            central_score(r["rows"], nbr, name) for r in ok)
                table.append(line)
    keys = []
    for line in table:
        keys += [k for k in line if k not in keys]
    with open(os.path.join(OUT, "scalability.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    for line in table:
        if "hops" in line:
            print(f'{line["query"]:5} {line["config"]:16} {line["model"]}: runs {line["runs"]} '
                  f'(timeouts {line["timeouts"]}, errors {line["errors"]})'
                  + (f' calls {line["calls"]:.0f} inputs {line["inputs"]:.0f} '
                     f'cost ${line["cost"]:.3f} {line["seconds"]:.1f} s routes {line["routes"]:,.0f} '
                     f'ends {line["end_airports"]:.0f} F1 {line["quality"]:.3f}' if line["runs"] else ""))
        else:
            print(f'{line["query"]:5} {line["model"]}: runs {line["runs"]} '
                  f'(timeouts {line["timeouts"]}, errors {line["errors"]})'
                  + (f' friends {line["friends"]:.1f} friendships {line["friendships"]:.1f} '
                     f'calls {line["calls"]:.0f} cost ${line["cost"]:.4f} {line["seconds"]:.1f} s; '
                     f'per subgraph: {line["tokens_in_per_subgraph"]:.0f} in, '
                     f'{line["tokens_out_per_subgraph"]:.0f} out, '
                     f'${line["cost_per_subgraph"]:.5f}; quality {line["quality"]:.3f}'
                     if line["runs"] else ""))
    print("wrote", os.path.join(OUT, "scalability.csv"))


if __name__ == "__main__":
    main()
