#!/usr/bin/env python3
"""Runs the two image queries (W22 and W23) on BigQuery
as graph queries.

BigQuery's AI functions take an image as an ObjectRef value (OBJ.MAKE_REF('gs://...')); without a
connection the object is read with the caller's credentials, from a bucket of the same project.
So the 500 images of SemBench's sample sf_500 (~/lbug_data/ecomm_sf500/products.json) go to a
private bucket of the project, and the products to three tables that mirror Tentō's node tables
(build_ecomm_lbdb.py): ecomm_product (Product, with the image), ecomm_product_text (ProductText)
and ecomm_image (Image, with the image as file), under the property graph ecomm_graph.

The queries are Tentō's (workload.py W22, W23) with AI.IF in place of llm(); like LOTUS and
FlockMTL, BigQuery judges every pair (no vector candidates on W22). Records, budget watchdog and
usage are run_bigquery_graph.py's: <out>/<query>-bigquery-g38-run<k>.json, --usage afterwards.

Usage (with the baselines' Python, ~/lbug_data/paper_eval/venv):
    python scripts/paper/run_bigquery_images.py --setup
    python scripts/paper/run_bigquery_images.py --check          # compiles, counts the pairs: no LLM
    python scripts/paper/run_bigquery_images.py --smoke          # two LLM calls
    python scripts/paper/run_bigquery_images.py --plan W23:1 W22:1 --allow 4 11
    python scripts/paper/run_bigquery_images.py --usage
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_bigquery as rb  # noqa: E402
import run_bigquery_graph as g  # noqa: E402
from run_baselines import FASHION_PRODUCTS, FITS, SAME_OBJECT, SIMPLE_COLOURS  # noqa: E402
from workload import SEMBENCH_ECOMM  # noqa: E402

BUCKET = f"{rb.PROJECT}-ecomm-sf500"
ECOMM = f"`{rb.DATASET}.ecomm_graph`"
COLOURS = ", ".join(rb.q(c) for c in SIMPLE_COLOURS)

QUERIES = {
    "W22": f"SELECT * FROM GRAPH_TABLE({ECOMM} MATCH (d:ProductText), (i:Image) "
           f"WHERE LENGTH(d.description) >= 2000 AND "
           f"{rb.ask(FITS, 'i.file', 'd.title', 'd.description')} "
           "RETURN d.id AS d_id, i.id AS i_id)",
    "W23": f"SELECT * FROM GRAPH_TABLE({ECOMM} MATCH (a:Product), (b:Product) "
           "WHERE a.id <> b.id AND a.price < 800 AND b.price < 800 "
           f"AND a.base_colour IN ({COLOURS}) AND b.base_colour IN ({COLOURS}) "
           "AND a.colour1 = '' AND a.colour2 = '' AND b.colour1 = '' AND b.colour2 = '' "
           f"AND {rb.ask(SAME_OBJECT, 'a.image', 'b.image')} "
           "RETURN a.id AS a_id, b.id AS b_id)",
}
# The same patterns without the LLM: how many pairs each query judges.
PAIRS = {
    "W22": f"SELECT COUNT(*) FROM GRAPH_TABLE({ECOMM} MATCH (d:ProductText), (i:Image) "
           "WHERE LENGTH(d.description) >= 2000 RETURN d.id AS d_id, i.id AS i_id)",
    "W23": f"SELECT COUNT(*) FROM GRAPH_TABLE({ECOMM} MATCH (a:Product), (b:Product) "
           "WHERE a.id <> b.id AND a.price < 800 AND b.price < 800 "
           f"AND a.base_colour IN ({COLOURS}) AND b.base_colour IN ({COLOURS}) "
           "AND a.colour1 = '' AND a.colour2 = '' AND b.colour1 = '' AND b.colour2 = '' "
           "RETURN a.id AS a_id, b.id AS b_id)",
}


# SemBench E-Commerce, SE1 to SE14. Each query is
# Tentō's (workload.SEMBENCH_ECOMM) as a graph query: the same pattern, the same traditional
# predicates and the same prompts, with AI.IF where Tentō has llm() with a BOOLEAN output,
# AI.GENERATE with an output schema where it extracts values, and AI.SCORE for llm_score(). The
# prompt of each call is taken from Tentō's query (se_prompt). Like LOTUS and FlockMTL, BigQuery
# gets no vector candidates on SE8 and SE14. SE9 is the query of W23.
_INPUT = re.compile(r"\{\{(\w+)\.(\w+)(?:, IMAGE)?\}\}")
_TYPED = re.compile(r"\s*\{\w+ (?:BOOLEAN|STRING|INT64|DOUBLE)\}")
_NAMED = re.compile(r"\{(\w+) STRING\}")


def se_prompts(name):
    """The prompts of the llm() and llm_score() calls of Tentō's query, in order."""
    return re.findall(r"llm(?:_score)?\('\{M\}', '([^']*)'", SEMBENCH_ECOMM[name]["query"][-1])


def se_prompt(prompt, named=False, tail=""):
    """A prompt of Tentō as the tuple of an AI function: the texts as literals, {{v.prop}} as the
    property v.prop. The typed outputs are dropped; with named, an output inside a sentence
    leaves its name (SE12: 'Extract the {brand STRING} name')."""
    prompt = _NAMED.sub(r"\1", prompt) if named else _TYPED.sub("", prompt)
    items, at = [], 0
    for m in _INPUT.finditer(prompt):
        if prompt[at:m.start()]:
            items.append(rb.q(prompt[at:m.start()]))
        items.append(f"{m.group(1)}.{m.group(2)}")
        at = m.end()
    if prompt[at:] + tail:
        items.append(rb.q(prompt[at:] + tail))
    return "(" + ", ".join(items) + ")"


def _if(name, k):
    return f"AI.IF({se_prompt(se_prompts(name)[k])}, {rb.E})"


def _category(name):
    return (f"AI.GENERATE({se_prompt(se_prompts(name)[0])}, {rb.E}, "
            "output_schema => 'category STRING').category")


def _graph(body):
    return f"GRAPH_TABLE({ECOMM} {body})"


COLOURS4 = ", ".join(rb.q(c) for c in ["Black", "Blue", "Red", "White"])
APPAREL = ("p.master_category = 'Apparel' AND p.sub_category NOT IN "
           "('Saree', 'Apparel Set', 'Loungewear and Nightwear')")
# {0}, {1}, ... stand for the LLM calls, so that the same text without them counts the inputs.
SE_FORMS = {
    "SE1": ("SELECT * FROM " + _graph("MATCH (p:Product) WHERE {0} RETURN p.id AS id"),
            [("if", 0)]),
    "SE2": ("SELECT * FROM " + _graph("MATCH (p:Product) WHERE {0} RETURN p.id AS id"),
            [("if", 0)]),
    "SE3": ("SELECT * FROM " + _graph("MATCH (p:Product) RETURN p.id AS id, {0} AS category"),
            [("category", 0)]),
    "SE4": ("SELECT * FROM " + _graph(f"MATCH (p:Product) WHERE p.base_colour IN ({COLOURS}) "
                                      "RETURN p.id AS id, {0} AS category"), [("category", 0)]),
    "SE5": ("SELECT * FROM " + _graph(f"MATCH (p:Product) WHERE {APPAREL} "
                                      "RETURN p.id AS id, {0} AS category"), [("category", 0)]),
    "SE6": ("SELECT * FROM " + _graph(f"MATCH (p:Product) WHERE {APPAREL} "
                                      "RETURN p.id AS id, {0} AS category"), [("category", 0)]),
    "SE7": ("SELECT * FROM " + _graph("MATCH (a:Product), (b:Product) WHERE a.price <= 500 AND "
                                      "b.price <= 500 AND {0} RETURN a.id AS a_id, b.id AS b_id"),
            [("if", 0)]),
    "SE8": ("SELECT * FROM " + _graph("MATCH (d:ProductText), (i:Image) WHERE "
                                      "LENGTH(d.description) >= 3000 AND {0} "
                                      "RETURN d.id AS d_id, i.id AS i_id"), [("if", 0)]),
    "SE10": ("SELECT * FROM " + _graph(
        "MATCH (s:Product), (l:Product), (u:Product) "
        f"WHERE s.base_colour IN ({COLOURS4}) AND s.price <= 1000 "
        f"AND l.base_colour IN ({COLOURS4}) AND l.price <= 1000 "
        f"AND u.base_colour IN ({COLOURS4}) AND u.price <= 1000 "
        "AND {0} AND {1} AND {2} AND {3} AND {4} "
        "RETURN s.id AS s_id, l.id AS l_id, u.id AS u_id"), [("if", k) for k in range(5)]),
    "SE11": ("SELECT * FROM " + _graph(
        "MATCH (s:Product), (l:Product), (u:Product), (x:Product) WHERE x.price <= 500 "
        "AND {0} AND {1} AND {2} AND {3} AND {4} AND {5} AND {6} "
        "RETURN s.id AS s_id, l.id AS l_id, u.id AS u_id, x.id AS x_id"),
        [("if", k) for k in range(7)]),
    "SE12": ("SELECT id, info.brand AS brand, info.category AS category FROM " + _graph(
        "MATCH (p:Product) WHERE p.master_category IN ('Accessories', 'Apparel', 'Footwear') "
        "AND {0} RETURN p.id AS id, {1} AS info"), [("if", 0), ("info", 1)]),
    "SE13": ("SELECT * FROM " + _graph("MATCH (p:Product) WHERE {0} RETURN p.id AS id"),
             [("if", 0)]),
    # For each description, the image with the highest score, the lowest id on a tie.
    "SE14": ("SELECT ARRAY_AGG(i_id ORDER BY s DESC, i_id LIMIT 1)[OFFSET(0)] AS image FROM "
             + _graph("MATCH (d:ProductText), (i:Image) WHERE d.price < 130 AND {0} AND {1} "
                      "RETURN d.id AS d_id, i.id AS i_id, {2} AS s") + " GROUP BY d_id",
             [("if", 0), ("if", 1), ("score", 2)]),
}


def _call(name, kind, k):
    if kind == "if":
        return _if(name, k)
    if kind == "category":
        return _category(name)
    if kind == "info":
        return (f"AI.GENERATE({se_prompt(se_prompts(name)[k], named=True)}, {rb.E}, "
                "output_schema => 'brand STRING, category STRING')")
    return (f"AI.SCORE({se_prompt(se_prompts(name)[k], tail=' Score from 1 to 10 how well it fits.')}"
            f", {rb.E})")


SE_QUERIES = {name: form.format(*[_call(name, kind, k) for kind, k in calls])
              for name, (form, calls) in SE_FORMS.items()}
SE_QUERIES["SE9"] = QUERIES["W23"]
SE_ORDER = [f"SE{i}" for i in range(1, 15)]
# Without the LLM: the rows that reach the calls if only the traditional predicates are applied
# first (SE10 and SE11 would be 113^3 and 500^3 * 89 combinations; their inputs are counted per
# variable instead).
_NO_LLM = {"if": "TRUE", "category": "'x'", "info": "STRUCT('x' AS brand, 'x' AS category)",
           "score": "1.0"}
SE_INPUTS = {name: "SELECT COUNT(*) FROM (" + form.format(*[_NO_LLM[kind] for kind, _ in calls]) + ")"
             for name, (form, calls) in SE_FORMS.items() if name not in ("SE10", "SE11", "SE14")}
SE_INPUTS["SE9"] = PAIRS["W23"]
SE_INPUTS["SE14"] = ("SELECT COUNT(*) FROM " + _graph(
    "MATCH (d:ProductText), (i:Image) WHERE d.price < 130 RETURN d.id AS d_id, i.id AS i_id"))
SE_INPUTS["SE10"] = ("SELECT COUNT(*) FROM " + _graph(
    f"MATCH (s:Product) WHERE s.base_colour IN ({COLOURS4}) AND s.price <= 1000 RETURN s.id AS id"))
SE_INPUTS["SE11"] = ("SELECT COUNT(*) FROM " + _graph(
    "MATCH (x:Product) WHERE x.price <= 500 RETURN x.id AS id"))


def check_se(client):
    """Compiles SE1 to SE14 and counts their inputs, without the LLM."""
    from google.cloud import bigquery
    dry = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False, dry_run=True)
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    ok = True
    for name in SE_ORDER:
        try:
            client.query(SE_QUERIES[name], job_config=dry)
            n = list(client.query(SE_INPUTS[name], job_config=config).result())[0][0]
            print(f"{name}: compiles, {n} inputs, {len(SE_FORMS.get(name, (0, [0]))[1])} LLM call(s) "
                  f"in the query, {len(SE_QUERIES[name]):,} characters", flush=True)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{name}: ERROR {str(e).split('prettyPrint=false: ')[-1][:700]}", flush=True)
    return ok


def products():
    return json.load(open(FASHION_PRODUCTS))


def setup_bucket():
    """A private bucket in the dataset's location with the 500 images (skips what is there)."""
    s = rb.session()
    r = s.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}")
    if r.status_code == 404:
        r = s.post("https://storage.googleapis.com/storage/v1/b", params={"project": rb.PROJECT},
                   json={"name": BUCKET, "location": "US",
                         "iamConfiguration": {"uniformBucketLevelAccess": {"enabled": True},
                                              "publicAccessPrevention": "enforced"}})
    r.raise_for_status()
    have, token = set(), None
    while True:
        r = s.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o",
                  params={"prefix": "images/", "fields": "items(name),nextPageToken",
                          "pageToken": token})
        r.raise_for_status()
        have |= {o["name"] for o in r.json().get("items", [])}
        token = r.json().get("nextPageToken")
        if not token:
            break
    todo = [p["image"] for p in products() if "images/" + os.path.basename(p["image"]) not in have]
    print(f"bucket {BUCKET}: {len(have)} images there, {len(todo)} to upload", flush=True)

    def upload(path):
        t = rb.session()
        for attempt in range(4):
            r = t.post(f"https://storage.googleapis.com/upload/storage/v1/b/{BUCKET}/o",
                       params={"uploadType": "media", "name": "images/" + os.path.basename(path)},
                       headers={"Content-Type": "image/jpeg"}, data=open(path, "rb").read())
            if r.ok:
                return
            time.sleep(2 * (attempt + 1))
        r.raise_for_status()

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(upload, todo))
    print("images uploaded", flush=True)


def setup_tables(client):
    from google.cloud import bigquery
    rows = [{**{k: v for k, v in p.items() if k != "image"},
             "image_uri": f"gs://{BUCKET}/images/{os.path.basename(p['image'])}"} for p in products()]
    strings = [k for k in rows[0] if k not in ("id", "price")]
    schema = ([bigquery.SchemaField("id", "INT64"), bigquery.SchemaField("price", "INT64")]
              + [bigquery.SchemaField(k, "STRING") for k in strings])
    client.load_table_from_json(
        rows, f"{rb.DATASET}.ecomm_rows",
        job_config=bigquery.LoadJobConfig(schema=schema, write_disposition="WRITE_TRUNCATE")).result()
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    for sql in (
            "CREATE OR REPLACE TABLE ecomm_product AS SELECT * EXCEPT (image_uri), "
            "OBJ.FETCH_METADATA(OBJ.MAKE_REF(image_uri)) AS image FROM ecomm_rows",
            "CREATE OR REPLACE TABLE ecomm_product_text AS "
            "SELECT id, title, description, price FROM ecomm_rows",
            "CREATE OR REPLACE TABLE ecomm_image AS "
            "SELECT id, OBJ.FETCH_METADATA(OBJ.MAKE_REF(image_uri)) AS file FROM ecomm_rows",
            "CREATE OR REPLACE PROPERTY GRAPH ecomm_graph NODE TABLES ("
            "ecomm_product AS Product KEY (id) LABEL Product, "
            "ecomm_product_text AS ProductText KEY (id) LABEL ProductText, "
            "ecomm_image AS Image KEY (id) LABEL Image)"):
        client.query(sql, job_config=config).result()
        print("ok:", sql[:70], flush=True)


def check(client):
    """Compiles the queries and counts their pairs, without the LLM."""
    from google.cloud import bigquery
    dry = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False, dry_run=True)
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    ok = True
    for name in QUERIES:
        try:
            client.query(QUERIES[name], job_config=dry)
            pairs = list(client.query(PAIRS[name], job_config=config).result())[0][0]
            print(f"{name}: compiles, {pairs} pairs", flush=True)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{name}: ERROR {str(e).split('prettyPrint=false: ')[-1][:600]}", flush=True)
    return ok


def smoke(client):
    """Two calls: one image with a text, two images."""
    from google.cloud import bigquery
    config = bigquery.QueryJobConfig(default_dataset=rb.DATASET, use_query_cache=False)
    for sql in (
            f"SELECT * FROM GRAPH_TABLE({ECOMM} MATCH (d:ProductText), (i:Image) "
            "WHERE d.id = i.id AND d.id = 1563 "
            f"RETURN d.id AS d_id, {rb.ask(FITS, 'i.file', 'd.title', 'd.description')} AS fits)",
            f"SELECT * FROM GRAPH_TABLE({ECOMM} MATCH (a:Product), (b:Product) "
            "WHERE a.id = 1563 AND b.id = 1563 "
            f"RETURN a.id AS a_id, {rb.ask(SAME_OBJECT, 'a.image', 'b.image')} AS same)"):
        try:
            job = client.query(sql, job_config=config)
            rows = [dict(r) for r in job.result()]
            stats = job._properties.get("statistics", {}).get("query", {}).get("genAiStats")
            print("rows", rows, "| stats", stats, flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERROR", str(e).split("prettyPrint=false: ")[-1][:800], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.expanduser("~/lbug_data/paper_eval/bigquery_graph"))
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-se", action="store_true",
                        help="compile SE1 to SE14 and count their inputs, without the LLM")
    parser.add_argument("--show", metavar="QUERY", help="print a query")
    parser.add_argument("--usage", action="store_true")
    parser.add_argument("--plan", nargs="+", metavar="QUERY:RUN")
    parser.add_argument("--allow", nargs="+", type=float, metavar="DOLLARS",
                        help="for each run of the plan, the estimated spend at which its job is "
                             "cancelled, counted from the estimate at its start")
    parser.add_argument("--stop", type=float, default=480.0,
                        help="the stop line for the project's estimated model cost "
                             "($480 since 2026-12-24, $460 before)")
    args = parser.parse_args()
    from google.cloud import bigquery
    client = bigquery.Client(project=rb.PROJECT)
    if args.setup:
        setup_bucket()
        setup_tables(client)
        return
    if args.check:
        sys.exit(0 if check(client) else 1)
    if args.smoke:
        smoke(client)
        return
    if args.check_se:
        sys.exit(0 if check_se(client) else 1)
    if args.show:
        print({**QUERIES, **SE_QUERIES}[args.show])
        return
    if args.usage:
        rb.fill_usage(args.out)
        return
    g.QUERIES.update({**QUERIES, **SE_QUERIES})
    plan = [(x.split(":")[0], int(x.split(":")[1])) for x in args.plan]
    assert args.allow and len(args.allow) == len(plan), "--allow needs one amount per run"
    for (name, k), allow in zip(plan, args.allow):
        path = os.path.join(args.out, f"{name}-bigquery-g38-run{k}.json")
        if os.path.exists(path) and "error" not in json.load(open(path)):
            print(f"{name} run {k}: exists", flush=True)
            continue
        total = g.spent_total()
        budget = min(total + allow, args.stop)
        if total + allow > args.stop:
            print(f"{name} run {k}: not started, ${total:.2f} + ${allow:.2f} passes the stop line "
                  f"${args.stop:.0f}", flush=True)
            break
        print(f"{datetime.datetime.now():%H:%M:%S} {name} run {k} (spent ${total:.2f}, "
              f"cancelled at ${budget:.2f})", flush=True)
        record = g.run_one(client, name, k, budget, 0.5)
        with open(path, "w") as f:
            json.dump(record, f, default=str)
        print(f"   {record['seconds']} s, {record.get('num_rows')} rows, "
              f"{record.get('gen_ai_stats')} {record.get('error', '')[:300]}", flush=True)
        if record.get("budget_cancelled") or record.get("stalled") or record.get("error"):
            print("   stopped: cancelled, stalled or failed", flush=True)
            break
        time.sleep(rb.PAUSE)
    print("done", flush=True)


if __name__ == "__main__":
    main()
