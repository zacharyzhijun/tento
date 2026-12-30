#!/usr/bin/env python3
"""Runs the paper's workload on Tentō and records model usage, time and the returned rows.

Each run uses a fresh copy of the database from --data, with saved answers off, so that every run
starts from nothing. One process runs the models of one platform (the engine reads one API key per
process): give it OPENROUTER_API_KEY for the OpenRouter models, or only LLM_API_KEY (and no
OPENROUTER_API_KEY) for the REALLMS models. The runs are ordered run by run, then query by query,
then model by model, so that drift over time is spread over the models.

One JSON file per run: <out>/<query>-<config>-<model>-run<k>.json. Existing files are skipped, so a
stopped run can be restarted with the same command.

With --proxy and --proxy-log the requests go through scripts/paper/usage_proxy.py, as those of the
other systems do, and the calls and tokens of a record are counted there: one call per request
that the proxy sent upstream, without the requests refused with HTTP 429 (rate limit) and sent
again. The engine's own counts, which include every request it sent, are kept in "engine_usage".
One proxy serves one runner at a time (the proxy keeps one tag for all callers).

Usage:
    OPENROUTER_API_KEY=... python3 scripts/paper/run_tento.py --models g38 h55 \\
        --data ~/lbug_data/demo --out ~/lbug_data/paper_eval/tento
    env -u OPENROUTER_API_KEY LLM_API_KEY=$REALLMS_API_KEY python3 scripts/paper/run_tento.py \\
        --models r_gemma r_gptoss r_qwen ...
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from workload import (MODELS, SCALABILITY, SEMBENCH_ECOMM, SEMBENCH_MOVIE, WORKLOAD,  # noqa: E402
                      macro_statement)

# The default workload and, when named, SemBench's queries (SM1-SM10, SE1-SE14) and the queries of
# the scalability experiments (HOP1-HOP5, SG1-SG5).
QUERIES = {**WORKLOAD, **SEMBENCH_MOVIE, **SEMBENCH_ECOMM, **SCALABILITY}

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "python_api", "build"))
import ladybug  # noqa: E402

# The rows kept in a record. SemBench's SM7 returns some 32,000 pairs, which 20,000 cut short, so its
# quality counted too few pairs (2026-11-17).
MAX_ROWS = 100000


def execute(conn, statement):
    result = conn.execute(statement)
    results = result if isinstance(result, list) else [result]
    out = []
    for r in results:
        columns = r.get_column_names()
        rows = []
        while r.has_next():
            rows.append(r.get_next())
        out.append({"columns": columns, "rows": rows[:MAX_ROWS], "num_rows": len(rows)})
    return out


def usage(conn):
    [r] = execute(conn, "CALL llm_usage() RETURN *;")
    return dict(zip(r["columns"], r["rows"][0]))


def posts(args, spec):
    """The start posts of a query that needs them (W6), computed once per database."""
    db = os.path.join(args.work, "posts", spec["db"])
    shutil.rmtree(os.path.dirname(db), ignore_errors=True)
    os.makedirs(os.path.dirname(db))
    shutil.copy(os.path.join(args.data, spec["db"]), db)
    conn = ladybug.Connection(ladybug.Database(db))
    [r] = execute(conn, spec["posts"])
    return "[" + ", ".join(str(row[0]) for row in r["rows"]) + "]"


def set_tag(proxy, tag):
    """Tells the proxy which run the following requests belong to."""
    base = proxy[:-len("/v1")] if proxy.endswith("/v1") else proxy
    req = urllib.request.Request(base + "/_tag", data=json.dumps({"tag": tag}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=10).read()


def proxy_usage(log, tag):
    """The requests that the proxy logged under a run's tag (every attempt is one line), counted as
    run_baselines.usage_of counts those of the other systems."""
    calls = failed = rate_limited = prompt = completion = reasoning = 0
    if os.path.exists(log):
        with open(log) as f:
            for line in f:
                e = json.loads(line)
                if e.get("tag") != tag:
                    continue
                calls += 1
                failed += e.get("status") != 200 or "unreadable" in e
                rate_limited += e.get("status") == 429
                prompt += e.get("prompt_tokens") or 0
                completion += e.get("completion_tokens") or 0
                reasoning += e.get("reasoning_tokens") or 0
    return {"calls": calls, "failed_calls": failed, "rate_limited_calls": rate_limited,
            "prompt_tokens": prompt, "completion_tokens": completion,
            "reasoning_tokens": reasoning}


def proxy_tags(log, stem):
    """The tags in the proxy's log that start with stem."""
    tags = set()
    if os.path.exists(log):
        with open(log) as f:
            for line in f:
                tag = json.loads(line).get("tag") or ""
                if tag.startswith(stem):
                    tags.add(tag)
    return tags


def counted_at_proxy(engine, proxy):
    """A record's usage with the calls and tokens that the proxy counted: the requests it sent
    upstream without those refused with HTTP 429. The other fields are the engine's."""
    usage = dict(engine or {})
    usage.update({"calls": proxy["calls"] - proxy["rate_limited_calls"],
                  "prompt_tokens": proxy["prompt_tokens"],
                  "completion_tokens": proxy["completion_tokens"],
                  "reasoning_tokens": proxy["reasoning_tokens"],
                  "failed_calls": proxy["failed_calls"],
                  "rate_limited_calls": proxy["rate_limited_calls"],
                  "counted_at": "proxy"})
    return usage


def macro_through(args, m):
    """The macro of a model; with --proxy its requests go to the proxy."""
    statement = macro_statement(m)
    if not args.proxy or MODELS[m]["platform"] != "openrouter":
        return statement
    fields = [f"model: '{MODELS[m]['model']}'", "temperature: 0", f"base_url: '{args.proxy}'"]
    if "threads" in MODELS[m]:
        fields.append(f"threads: {MODELS[m]['threads']}")
    return f"CREATE MACRO {m}() AS {{{', '.join(fields)}}};"


def run_one(args, name, spec, config, model, k, commit, extra):
    work = os.path.join(args.work, f"{name}-{config}-{model}-run{k}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    db = os.path.join(work, spec["db"])
    shutil.copy(os.path.join(args.data, spec["db"]), db)
    record = {"query": name, "feature": spec.get("feature"), "config": config, "model": model,
              "model_id": MODELS[model]["model"], "run": k, "commit": commit,
              "started": datetime.datetime.now().isoformat(timespec="seconds")}
    # The tag of this run's requests at the proxy; the time makes it unique when a run is repeated.
    tag = f"{name}-{config}-{model}-run{k}-{record['started']}"
    if args.proxy:
        record["proxy_tag"] = tag
    try:
        database = ladybug.Database(db)
        conn = ladybug.Connection(database)
        for m in MODELS:
            if MODELS[m]["platform"] == MODELS[model]["platform"]:
                execute(conn, macro_through(args, m))
        # Each request may take up to 600 s, as for the baselines (LiteLLM's and the usage
        # proxy's timeout): the engine's default of 120 s cut off gemma's slow replies on the
        # shared REALLMS server ("Failed to read connection"), every time for W1, W3, W5
        # and W11 (2026-11-13). No OpenRouter run reached 120 s, so earlier runs are unaffected.
        # TENTO_MAX_CALLS lowers the cap for test runs (2026-11-18, the SemBench ecomm translations
        # on Haiku); the paper's runs leave it unset.
        settings = ["CALL llm_persistent_cache=false;",
                    f"CALL llm_max_calls={int(os.environ.get('TENTO_MAX_CALLS', 100000))};",
                    "CALL llm_timeout_ms=600000;"]
        settings += spec.get("ablations", {}).get(config, [])
        # {EXT}: this repository's extensions (W22 loads the vector extension).
        for s in settings + spec.get("setup", []):
            execute(conn, s.replace("{EXT}", os.path.join(REPO, "extension")))
        record["settings"] = settings
        statements = [s.replace("{M}", model).replace("{POSTS}", extra.get("posts", ""))
                      for s in spec["query"]]
        record["statements"] = statements
        usage(conn)
        if args.proxy:
            set_tag(args.proxy, tag)
        start = time.time()
        record["results"] = [execute(conn, s) for s in statements]
        record["seconds"] = round(time.time() - start, 2)
        record["usage"] = usage(conn)
        if args.proxy:
            set_tag(args.proxy, "")
            record["engine_usage"] = record["usage"]
            record["proxy_usage"] = proxy_usage(args.proxy_log, tag)
            record["usage"] = counted_at_proxy(record["engine_usage"], record["proxy_usage"])
    except Exception as e:  # noqa: BLE001 - keep going, record the failure
        record["error"] = str(e)[:2000]
        if "interrupt" in record["error"].lower() or "timeout" in record["error"].lower():
            # Stopped by the time limit: a result, not a failure to redo.
            record["timeout"] = True
    finally:
        record["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        if args.proxy and "proxy_usage" not in record:
            # A run that ended with an error: what it had sent until then.
            record["proxy_usage"] = proxy_usage(args.proxy_log, tag)
            record["usage"] = counted_at_proxy(record.get("usage"), record["proxy_usage"])
        shutil.rmtree(work, ignore_errors=True)
    return record


# Every run of every system, model and query is limited to two hours (decided 2026-11-12). The
# engine's own timeout setting did not stop a test query, so each run is a child process that is
# killed when the time is up; the run is then recorded as a timeout.
TIMEOUT_MIN = 120


def write(path, record):
    with open(path, "w") as f:
        json.dump(record, f, default=str)
    u = record.get("usage", {})
    status = ("TIMEOUT" if record.get("timeout") else
              "ERROR " + record["error"][:150] if "error" in record else "")
    print(f"{record['finished']} {record['query']} {record['config']} {record['model']} "
          f"run{record['run']}: {record.get('seconds', '-')}s calls={u.get('calls', '-')} "
          f"inputs={u.get('input_rows', '-')} {status}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, choices=sorted(MODELS))
    # Test queries (`test` in WORKLOAD) run only when named.
    parser.add_argument("--queries", nargs="+",
                        default=[q for q in WORKLOAD if not WORKLOAD[q].get("test")])
    parser.add_argument("--configs", nargs="+", default=["default"],
                        help="'default' and/or ablation names; a query without the ablation "
                             "is skipped for it")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout-min", type=float, default=TIMEOUT_MIN)
    parser.add_argument("--data", default=os.path.expanduser("~/lbug_data/demo"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--one", nargs=4, metavar=("QUERY", "CONFIG", "MODEL", "RUN"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--posts", default="", help=argparse.SUPPRESS)
    # Each runner process has its own work directory (passed on to its children), so that two
    # runners on different platforms can share --out: with one shared directory they removed each
    # other's copies (2026-11-13).
    parser.add_argument("--work", help=argparse.SUPPRESS)
    parser.add_argument("--proxy", help="the base URL of a usage proxy (http://127.0.0.1:PORT/v1) "
                                        "for the OpenRouter models; needs --proxy-log")
    parser.add_argument("--proxy-log", help="the log of that proxy, to count the calls from")
    args = parser.parse_args()
    if bool(args.proxy) != bool(args.proxy_log):
        parser.error("--proxy and --proxy-log go together")
    args.work = args.work or os.path.join(args.out, "work", f"p{os.getpid()}")
    os.makedirs(args.out, exist_ok=True)
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if args.one:
        name, config, model, k = args.one
        record = run_one(args, name, QUERIES[name], config, model, int(k), commit,
                         {"posts": args.posts})
        write(os.path.join(args.out, f"{name}-{config}-{model}-run{k}.json"), record)
        return
    # A query that needs functions this engine lacks (W9, W10 before the engine is rebuilt) is
    # skipped without a record, so that a restarted lane does not count it as a failure.
    [r] = execute(ladybug.Connection(ladybug.Database()), "CALL show_functions() RETURN name;")
    have = {row[0].upper() for row in r["rows"]}
    for name in args.queries:
        missing = [f for f in QUERIES[name].get("needs", []) if f not in have]
        if missing:
            print(f"skipping {name}: the engine has no {', '.join(missing)}", flush=True)
    queries = [q for q in args.queries
               if all(f in have for f in QUERIES[q].get("needs", []))]
    extra = {}
    for k in range(1, args.runs + 1):
        for name in queries:
            spec = QUERIES[name]
            for config in args.configs:
                if config != "default" and config not in spec.get("ablations", {}):
                    continue
                for model in args.models:
                    path = os.path.join(args.out, f"{name}-{config}-{model}-run{k}.json")
                    if os.path.exists(path):
                        old = json.load(open(path))
                        if "error" not in old or old.get("timeout"):
                            continue
                    if "posts" in spec and name not in extra:
                        extra[name] = posts(args, spec)
                    started = datetime.datetime.now().isoformat(timespec="seconds")
                    child = subprocess.Popen(
                        [sys.executable, os.path.abspath(__file__), "--models", model,
                         "--data", args.data, "--out", args.out, "--work", args.work, "--posts",
                         extra.get(name, ""), "--one", name, config, model, str(k)]
                        + (["--proxy", args.proxy, "--proxy-log", args.proxy_log]
                           if args.proxy else []))
                    try:
                        child.wait(timeout=args.timeout_min * 60)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                        shutil.rmtree(os.path.join(args.work, f"{name}-{config}-{model}-run{k}"),
                                      ignore_errors=True)
                        record = {"query": name, "feature": spec.get("feature"),
                                  "config": config, "model": model,
                                  "model_id": MODELS[model]["model"], "run": k,
                                  "commit": commit, "started": started,
                                  "finished": datetime.datetime.now().isoformat(
                                      timespec="seconds"),
                                  "timeout": True, "seconds": args.timeout_min * 60,
                                  "error": f"timeout after {args.timeout_min} min"}
                        if args.proxy:
                            # The calls and tokens up to the cap. The stopped child's tag ends
                            # with a time after `started`, and an earlier try of this run with
                            # one before it.
                            stem = f"{name}-{config}-{model}-run{k}-"
                            tags = sorted({e for e in proxy_tags(args.proxy_log, stem)
                                           if e[len(stem):] >= started})
                            pu = proxy_usage(args.proxy_log, tags[0]) if tags else \
                                proxy_usage(args.proxy_log, "\0")
                            record["proxy_usage"] = pu
                            record["usage"] = counted_at_proxy({}, pu)
                            set_tag(args.proxy, "")
                        write(path, record)
    shutil.rmtree(args.work, ignore_errors=True)


if __name__ == "__main__":
    main()
