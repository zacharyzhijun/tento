#!/usr/bin/env python3
"""Runs W1, W2 and W11-W22 (not W18) on BigQuery as graph queries (GQL inside GRAPH_TABLE):
BigQuery supports property graphs, so the queries of the workload are written with its graph
patterns, and its AI functions sit where the Cypher of Tento puts llm().

The property graphs are defined over the tables that run_bigquery.py uploads (dataset tento_eval):
movies_graph (Person, Movie, Review; WORKED_ON over worked_on_rows, every row of worked_on with
a row number as its key, and REVIEWS over review.movie_id; --setup-movies builds it), ldbc_graph
(Person, Post; knows, Post_hasCreator) and flights_graph (Airport, Country; FLIGHT). The prompts,
the filters and the returned columns are those of run_bigquery.py's SQL, so that the records
score the same way.

Runs: the queries of THREE run three times and those of ONCE once (--plan QUERY:RUN chooses
single runs). A query whose first run reaches the two-hour cap is not run again.

Budget: the cost of the project's LLM calls is estimated from Cloud Monitoring. A run starts only
if that estimate is below --budget minus --margin, and a watchdog cancels a running job once the
estimate passes --budget minus the lag of the samples.

Records: <out>/<query>-bigquery-g38-run<k>.json, as run_bigquery.py writes them, with
"form": "graph". Usage is filled in afterwards with --usage, like run_bigquery.py.

Usage:
    python scripts/paper/run_bigquery_graph.py --out results/bigquery_graph
    python scripts/paper/run_bigquery_graph.py --out results/bigquery_graph --usage
    python scripts/paper/run_bigquery_graph.py --dry-run
"""
import argparse
import datetime
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_bigquery as rb  # noqa: E402
from run_baselines import (ATHLETE, BEHIND, DOMESTIC, GENRE, HOW_NEGATIVE, IN_COUNTRY,  # noqa: E402
                           LIKED, NEG_OF_MOVIE, NEGATIVE, SERVES_NYC, SUMMARY, TWELVE, VANGOGH)
from run_baselines import (SB_ANT_MAN, SB_OPPOSITE, SB_POSITIVE, SB_REVIEW2,  # noqa: E402
                           SB_RUBRIC, SB_SAME, SB_TAKEN)

q, E, ask = rb.q, rb.E, rb.ask
G = f"`{rb.DATASET}."
MOVIES, LDBC, FLIGHTS = G + "movies_graph`", G + "ldbc_graph`", G + "flights_graph`"
SHYAMALAN = ("MATCH (p:Person)-[w:WORKED_ON]->(m:Movie)<-[:REVIEWS]-(r:Review) "
             "WHERE p.name = 'Shyamalan, M. Night' AND w.role = 'director'")
# W17 leaves out the reviews without a text, as the Tentō query does (user, 2026-12-19: W11, W13, W15
# and W19 no longer leave them out; all four were run again).
SHYAMALAN_TEXT = SHYAMALAN + " AND r.text IS NOT NULL"
PERSON = 35184372089981

QUERIES = {
    "W11": f"SELECT * FROM GRAPH_TABLE({MOVIES} {SHYAMALAN} "
          f"RETURN r.id AS id, AI.IF(({q(NEGATIVE + ' Review: ')}, r.text), {E}) AS negative)",
    "W12": f"SELECT * FROM GRAPH_TABLE({MOVIES} MATCH (m:Movie) WHERE m.plot IS NOT NULL "
          "ORDER BY m.id LIMIT 500 "
          f"RETURN m.id AS id, AI.GENERATE(CONCAT({q(GENRE + ' Plot: ')}, m.plot), {E}).result "
          "AS genre)",
    "W13": f"SELECT * FROM GRAPH_TABLE({MOVIES} {SHYAMALAN} "
          f"AND AI.IF(({q(NEGATIVE + ' Review: ')}, r.text), {E}) "
          "RETURN m.title AS title, COUNT(*) AS negative_reviews GROUP BY title ORDER BY title)",
    "W21": f"SELECT * FROM GRAPH_TABLE({LDBC} "
          f"MATCH (p:Person {{id: {PERSON}}})-[:knows]-(:Person)-[:knows]-(f:Person)"
          "<-[:Post_hasCreator]-(po:Post) "
          f"WHERE f.id <> {PERSON} AND po.content <> '' "
          f"AND AI.IF(({q(ATHLETE + ' Post: ')}, po.content), {E}) "
          "RETURN DISTINCT po.id AS id LIMIT 5)",
    "W14": "SELECT id, info.genre, info.year FROM GRAPH_TABLE("
          f"{MOVIES} MATCH (m:Movie) WHERE m.plot IS NOT NULL ORDER BY m.id LIMIT 500 "
          "RETURN m.id AS id, AI.GENERATE(CONCAT("
          f"{q('Give the main genre (one word) and the release year of the movie. Title: ')}, "
          f"m.title, ' Plot: ', m.plot), {E}, output_schema => 'genre STRING, year INT64') "
          "AS info)",
    "W15": f"SELECT * FROM GRAPH_TABLE({MOVIES} {SHYAMALAN} "
          f"RETURN m.title AS title, AI.AGG(r.text, {q(SUMMARY)}, {E}) AS summary GROUP BY title)",
    "W16": f"SELECT * FROM GRAPH_TABLE({MOVIES} MATCH (r:Review) WHERE r.text IS NOT NULL "
          f"RETURN r.id AS id, AI.SCORE(({q(HOW_NEGATIVE + ' Review: ')}, r.text), {E}) AS score "
          "ORDER BY score DESC LIMIT 5)",
    "W17": f"SELECT * FROM GRAPH_TABLE({MOVIES} {SHYAMALAN_TEXT} "
          f"RETURN m.title AS title, AVG(AI.SCORE(({q(LIKED + ' Review: ')}, r.text), {E})) "
          "AS score GROUP BY title ORDER BY score DESC)",
    "W22": f"SELECT * FROM GRAPH_TABLE({FLIGHTS} MATCH (a:Airport), (c:Country) "
           f"WHERE a.code IN ({', '.join(q(x) for x in TWELVE)}) "
           f"AND AI.IF(({q(IN_COUNTRY + ' IATA code: ')}, a.code, ' Country: ', c.name), {E}) "
           "RETURN a.code AS code, c.name AS name)",
    "W19": f"SELECT * FROM GRAPH_TABLE({MOVIES} MATCH (r:Review)-[:REVIEWS]->(m:Movie) "
           "WHERE r.critic = 'James Berardinelli' "
           f"AND AI.IF(({q(NEG_OF_MOVIE + ' Movie: ')}, m.title, ' Review: ', r.text), {E}) "
           "RETURN r.id AS id)",
    # The new W20 (user, 2026-12-19): the credits of the first 50 movies by id whose role is a job
    # behind the camera.
    "W20": f"SELECT * FROM GRAPH_TABLE({MOVIES} MATCH (m:Movie) ORDER BY m.id LIMIT 50 "
           "MATCH (p:Person)-[w:WORKED_ON]->(m) "
           f"WHERE AI.IF(({q(BEHIND + ' Role: ')}, w.role), {E}) "
           "RETURN m.title AS title, w.role AS role)",
    # Every stop after the start (the intermediate nodes and the end) satisfies VANGOGH: the
    # condition is on the destination of each repetition of the quantified subpath.
    "W1": "SELECT COUNT(*) AS routes, COUNT(DISTINCT last) AS end_airports, "
           f"ARRAY_AGG(DISTINCT last) AS end_codes FROM GRAPH_TABLE({FLIGHTS} "
           "MATCH p = ACYCLIC (s:Airport) "
           f"((a:Airport)-[:FLIGHT]->(b:Airport) WHERE {ask(VANGOGH, 'b.code')}){{1,3}} "
           "(t:Airport) "
           f"WHERE {ask(SERVES_NYC, 's.code')} "
           "RETURN t.code AS last)",
    "W2": f"SELECT * FROM GRAPH_TABLE({FLIGHTS} "
           "MATCH (s:Airport {code: 'HNL'})"
           f"-[e:FLIGHT WHERE {ask(DOMESTIC, 'e.src', 'e.dst')}]->{{1,2}}(t:Airport) "
           "RETURN DISTINCT t.code AS code)",
}
THREE = ["W11", "W12", "W14", "W15", "W17", "W22", "W19", "W20", "W21"]
ONCE = ["W1", "W2", "W13", "W16"]

# SemBench Movie as graph queries (user, 2026-12-15), like Tento's Cypher of them (workload.py,
# SEMBENCH_MOVIE): sembench_graph has one Review node per row of sb_reviews (key rid, the row
# number: 135 rows are exact duplicates, which SemBench keeps), one Movie node per distinct row of
# sb_movies, and REVIEWS from a review to its movie (setup_sembench). Prompts and returned columns
# are those of run_bigquery.py's SQL, so that the records score the same way. They run only when
# named with --only.
SEMBENCH = G + "sembench_graph`"
_SB_OF = "MATCH (r:Review)-[:REVIEWS]->(m:Movie) WHERE m.id = '%s'"
_SB_POS = f"AI.IF(({q(SB_POSITIVE)}, r.reviewText), {E})"
_SB_SCORE = f"AI.SCORE(({q(SB_RUBRIC)}, r.reviewText), {E})"


def _sb_pairs(instruction, limit=""):
    return (f"SELECT * FROM GRAPH_TABLE({SEMBENCH} "
            "MATCH (r1:Review)-[:REVIEWS]->(m:Movie)<-[:REVIEWS]-(r2:Review) "
            f"WHERE m.id = '{SB_ANT_MAN}' AND r1.reviewId <> r2.reviewId AND "
            f"AI.IF(({q(instruction)}, r1.reviewText, {q(SB_REVIEW2)}, r2.reviewText), {E}) "
            f"RETURN m.id AS id, r1.reviewId AS reviewId1, r2.reviewId AS reviewId2{limit})")


QUERIES.update({
    "SM1": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} MATCH (r:Review) WHERE {_SB_POS} "
           "RETURN r.reviewId AS reviewId LIMIT 5)",
    "SM2": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} {_SB_OF % SB_TAKEN} AND {_SB_POS} "
           "RETURN r.reviewId AS reviewId LIMIT 5)",
    "SM3": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} {_SB_OF % SB_TAKEN} AND {_SB_POS} "
           "RETURN COUNT(*) AS positive_review_cnt)",
    "SM4": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} {_SB_OF % SB_TAKEN} "
           f"RETURN CAST(SUM(CASE WHEN {_SB_POS} THEN 1 ELSE 0 END) AS FLOAT64) / COUNT(*) "
           "AS positivity_ratio)",
    "SM5": _sb_pairs(SB_SAME, " LIMIT 10"),
    "SM6": _sb_pairs(SB_OPPOSITE, " LIMIT 10"),
    "SM7": _sb_pairs(SB_OPPOSITE),
    "SM8": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} {_SB_OF % SB_TAKEN} "
           f"RETURN CASE WHEN {_SB_POS} THEN 'POSITIVE' ELSE 'NEGATIVE' END AS scoreSentiment, "
           "COUNT(*) AS count GROUP BY scoreSentiment)",
    "SM9": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} {_SB_OF % SB_ANT_MAN} "
           f"RETURN r.reviewId AS reviewId, {_SB_SCORE} AS reviewScore)",
    "SM10": f"SELECT * FROM GRAPH_TABLE({SEMBENCH} MATCH (r:Review)-[:REVIEWS]->(m:Movie) "
            f"RETURN m.id AS movieId, AVG({_SB_SCORE}) AS movieScore GROUP BY movieId)",
})
SB_THREE = ["SM2", "SM3", "SM4", "SM8", "SM9", "SM1", "SM10"]
SB_ONCE = ["SM5", "SM6", "SM7"]


def copy_from(client, source):
    """Copies the dataset of another project into this one (TENTO_BQ_PROJECT): every table as it
    is, and the property graphs from their DDL."""
    from google.cloud import bigquery
    src = bigquery.Client(project=source)
    config = bigquery.QueryJobConfig(use_query_cache=False)
    dataset = bigquery.Dataset(rb.DATASET)
    dataset.location = src.get_dataset(f"{source}.tento_eval").location
    client.create_dataset(dataset, exists_ok=True)
    for t in src.list_tables(f"{source}.tento_eval"):
        job = client.copy_table(t.reference, f"{rb.DATASET}.{t.table_id}",
                                job_config=bigquery.CopyJobConfig(write_disposition="WRITE_TRUNCATE"))
        job.result()
        print(f"table {t.table_id}: {client.get_table(f'{rb.DATASET}.{t.table_id}').num_rows} rows",
              flush=True)
    graphs = src.query(f"SELECT property_graph_name, ddl FROM `{source}.tento_eval`."
                       "INFORMATION_SCHEMA.PROPERTY_GRAPHS", job_config=config).result()
    for name, ddl in [tuple(r.values()) for r in graphs]:
        ddl = ddl.replace(f"{source}.tento_eval", rb.DATASET)
        ddl = ddl.replace("CREATE PROPERTY GRAPH", "CREATE OR REPLACE PROPERTY GRAPH", 1)
        client.query(ddl, job_config=config).result()
        print(f"graph {name}: ok", flush=True)


def setup_sembench(client):
    """Creates the node tables and the property graph of SemBench Movie from sb_reviews and
    sb_movies (run_bigquery.py upload_sembench)."""
    from google.cloud import bigquery
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    for sql in (
            "CREATE OR REPLACE TABLE sb_review_nodes AS "
            "SELECT ROW_NUMBER() OVER () AS rid, * FROM sb_reviews",
            "CREATE OR REPLACE TABLE sb_movie_nodes AS SELECT DISTINCT * FROM sb_movies",
            "CREATE OR REPLACE PROPERTY GRAPH sembench_graph "
            "NODE TABLES (sb_review_nodes AS Review KEY (rid) LABEL Review, "
            "sb_movie_nodes AS Movie KEY (id) LABEL Movie) "
            "EDGE TABLES (sb_review_nodes AS Reviews KEY (rid) "
            "SOURCE KEY (rid) REFERENCES Review (rid) "
            "DESTINATION KEY (id) REFERENCES Movie (id) LABEL REVIEWS NO PROPERTIES)"):
        client.query(sql, job_config=config).result()
        print("ok:", sql[:70], flush=True)


def setup_movies(client):
    """(Re)builds movies_graph with every row of worked_on as a WORKED_ON edge (user, 2026-12-19):
    the credits without a role and the repeated rows too, as the other systems hold them. An edge
    needs a key without NULL, so the rows get a row number."""
    from google.cloud import bigquery
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    for sql in (
            "CREATE OR REPLACE TABLE worked_on_rows AS "
            "SELECT ROW_NUMBER() OVER () AS rid, * FROM worked_on",
            "CREATE OR REPLACE PROPERTY GRAPH movies_graph "
            "NODE TABLES (person AS Person KEY (id) LABEL Person PROPERTIES (id, name), "
            "movie AS Movie KEY (id) LABEL Movie PROPERTIES (id, title, plot), "
            "review AS Review KEY (id) LABEL Review PROPERTIES (id, text, critic, movie_id)) "
            "EDGE TABLES (worked_on_rows AS WorkedOn KEY (rid) "
            "SOURCE KEY (person_id) REFERENCES Person (id) "
            "DESTINATION KEY (movie_id) REFERENCES Movie (id) "
            "LABEL WORKED_ON PROPERTIES (role), "
            "review AS Reviews KEY (id) SOURCE KEY (id) REFERENCES Review (id) "
            "DESTINATION KEY (movie_id) REFERENCES Movie (id) LABEL REVIEWS NO PROPERTIES)"):
        client.query(sql, job_config=config).result()
        print("ok:", sql[:70], flush=True)


def dry_run(client):
    from google.cloud import bigquery
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False,
                                     dry_run=True)
    ok = True
    for name, sql in QUERIES.items():
        try:
            job = client.query(sql, job_config=config)
            print(f"{name}: ok ({job.total_bytes_processed:,} bytes)")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{name}: ERROR {str(e).split('prettyPrint=false: ')[-1][:400]}")
    return ok


def spent_total():
    """The estimated model cost of the project since 2026-11-01 (Cloud Monitoring)."""
    since = datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc).timestamp()
    return rb.spent(since)


def run_one(client, name, k, budget, lag):
    """run_bigquery.run_one for a graph query, with a watchdog that cancels the job once the
    estimated cost of the project passes the budget minus the lag of the samples."""
    rb.QUERIES[name] = QUERIES[name]
    stop = threading.Event()
    state = {}
    started = time.time()

    def watchdog():
        while not stop.wait(120):
            try:
                total = spent_total()
            except Exception:  # noqa: BLE001 - Monitoring hiccup: try again later
                continue
            # No answered request for ten minutes (2026-12-13: Vertex AI refused every request
            # from 19:00 on, and W13 and W16 waited for their two-hour cap without an answer).
            now = time.time()
            stalled = False
            if now - started > 900:
                try:
                    window = [(label, v) for metric, label, t, v in
                              rb.monitoring_points(now - 900, now)
                              if metric == "model_invocation_count" and now - 720 <= t <= now - 120]
                    # Refused requests and no answered one: a phase of the query without LLM
                    # calls has neither and is not a stall.
                    stalled = (sum(v for label, v in window if label == "200") == 0 and
                               sum(v for label, v in window if label == "429") > 0)
                except Exception:  # noqa: BLE001
                    stalled = False
            if total > budget - lag or stalled:
                state["stalled" if stalled else "cancelled_at"] = True if stalled else round(total, 2)
                for job in client.list_jobs(state_filter="running"):
                    if job.query and job.query.strip() == QUERIES[name].strip():
                        client.cancel_job(job.job_id)
                return

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    record = rb.run_one(client, name, k)
    stop.set()
    record["form"] = "graph"
    if "cancelled_at" in state:
        record["budget_cancelled"] = state["cancelled_at"]
    if state.get("stalled"):
        record["stalled"] = True  # cancelled: no request was answered for ten minutes
    return record


def run_plan(client, args):
    """Runs an explicit list of runs (--plan). A run that reaches the two-hour cap ends the
    later runs of its query. A run cancelled because no request was answered for ten minutes
    (2026-12-13: Vertex AI refused everything for hours) is set aside and tried again after an
    hour, up to 30 times."""
    plan = [(item.split(":")[0], int(item.split(":")[1])) for item in args.plan]
    capped = set()
    for name, k in plan:
        if name in capped:
            print(f"{name} run {k}: skipped, an earlier run reached the two-hour cap", flush=True)
            continue
        path = os.path.join(args.out, f"{name}-bigquery-g38-run{k}.json")
        if os.path.exists(path):
            old = json.load(open(path))
            if old.get("timeout"):
                capped.add(name)
            if "error" not in old or old.get("timeout"):
                continue
        for attempt in range(30):
            total = spent_total()
            if total > args.budget - args.margin:
                print(f"{name} run {k}: not started, estimated spend ${total:.2f} of "
                      f"${args.budget:.0f}", flush=True)
                return
            print(f"{datetime.datetime.now():%m-%d %H:%M:%S} {name} run {k} (spent ${total:.2f})",
                  flush=True)
            record = run_one(client, name, k, args.budget, args.lag)
            record["project"] = rb.PROJECT
            if record.get("stalled"):
                aside = path.replace(".json", f".stalled-{datetime.datetime.now():%m%d-%H%M}")
                with open(aside, "w") as f:
                    json.dump(record, f, default=str)
                print(f"   no answered request for ten minutes after {record['seconds']} s; "
                      "trying again in an hour", flush=True)
                time.sleep(3600)
                continue
            break
        else:
            print(f"{name} run {k}: given up after 30 attempts", flush=True)
            return
        with open(path, "w") as f:
            json.dump(record, f, default=str)
        print(f"   {record['seconds']} s, {record.get('num_rows')} rows, "
              f"{record.get('error', '')[:200]}", flush=True)
        if record.get("timeout"):
            capped.add(name)
        if record.get("budget_cancelled"):
            print(f"   cancelled by the budget watchdog at ${record['budget_cancelled']}", flush=True)
            return
        time.sleep(rb.PAUSE)
    print("done", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.expanduser("~/lbug_data/paper_eval/bigquery_graph"))
    parser.add_argument("--budget", type=float, default=300.0,
                        help="the user's cap for the project's model cost since 2026-11-01")
    parser.add_argument("--margin", type=float, default=5.0,
                        help="a run starts only below budget - margin")
    parser.add_argument("--lag", type=float, default=3.0,
                        help="the watchdog cancels at budget - lag (the samples arrive late)")
    parser.add_argument("--only", nargs="+", help="run only these queries")
    parser.add_argument("--plan", nargs="+", metavar="QUERY:RUN",
                        help="run exactly these runs, in this order (W1:2 W1:3 SM5:1 ...)")
    parser.add_argument("--copy-from", metavar="PROJECT",
                        help="copy the tables and property graphs of that project's dataset")
    parser.add_argument("--usage", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--setup-movies", action="store_true",
                        help="rebuild movies_graph with every row of worked_on as an edge")
    parser.add_argument("--setup-sembench", action="store_true",
                        help="create SemBench Movie's node tables and property graph")
    args = parser.parse_args()
    from google.cloud import bigquery
    client = bigquery.Client(project=rb.PROJECT)
    if args.copy_from:
        copy_from(client, args.copy_from)
        return
    if args.setup_movies:
        setup_movies(client)
        return
    if args.setup_sembench:
        setup_sembench(client)
        return
    if args.dry_run:
        sys.exit(0 if dry_run(client) else 1)
    os.makedirs(args.out, exist_ok=True)
    if args.usage:
        rb.fill_usage(args.out)
        return
    if not dry_run(client):
        sys.exit("a query does not compile; nothing was run")
    if args.plan:
        run_plan(client, args)
        return
    plan = [(n, k) for n in THREE for k in (1, 2, 3)] + [(n, 1) for n in ONCE]
    if args.only:
        plan += [(n, k) for n in SB_THREE for k in (1, 2, 3)] + [(n, 1) for n in SB_ONCE]
        plan = [(n, k) for n, k in plan if n in args.only]
    capped = set()
    for name, k in plan:
        if name in capped:
            print(f"{name} run {k}: skipped, run 1 reached the two-hour cap", flush=True)
            continue
        path = os.path.join(args.out, f"{name}-bigquery-g38-run{k}.json")
        if os.path.exists(path) and "error" not in json.load(open(path)):
            continue
        total = spent_total()
        if total > args.budget - args.margin:
            print(f"{name} run {k}: not started, estimated spend ${total:.2f} of ${args.budget:.0f}",
                  flush=True)
            break
        print(f"{datetime.datetime.now():%H:%M:%S} {name} run {k} (spent ${total:.2f})", flush=True)
        record = run_one(client, name, k, args.budget, args.lag)
        with open(path, "w") as f:
            json.dump(record, f, default=str)
        print(f"   {record['seconds']} s, {record.get('num_rows')} rows, "
              f"{record.get('error', '')[:200]}", flush=True)
        if record.get("timeout") and name in THREE + SB_THREE:
            capped.add(name)
        if record.get("budget_cancelled"):
            print(f"   cancelled by the budget watchdog at ${record['budget_cancelled']}", flush=True)
            break
        time.sleep(rb.PAUSE)
    print("done", flush=True)


if __name__ == "__main__":
    main()
