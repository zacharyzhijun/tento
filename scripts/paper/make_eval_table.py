#!/usr/bin/env python3
"""Writes the paper's comparison tables from the results of the runs: for each query, model and
system, the model calls and the cost, the quality of the answer and the latency: the median over
the finished runs, but in Table 3 Tentō shows its best finished run (highest quality, then lowest
cost, then shortest time; Tables 4-6 the median for Tentō too since 2026-11-18).

- paper/sections/eval_graph.tex, eval_tuples.tex, eval_images.tex: every system but BigQuery, on
  Gemini 3.8 Flash and Haiku 5.5 at their default thinking; one table until 2026-12-20
  (eval_systems.tex), now the queries on the structure of the graph, the queries on tuples and,
  for the appendix, the queries on images.
- paper/sections/eval_bigquery.tex: BigQuery against Tentō at low thinking effort (model g38low).
  Google's bill showed that BigQuery's AI functions barely think, so it is compared with Tentō
  under the same condition rather than in the main table. Tentō's runs at low thinking (here and
  in eval_sembench_bigquery.tex) are three runs on engine adeeb8ceba (2026-11-20) through
  the usage proxy of 843f56ab73 (~/lbug_data/paper_eval/usage_proxy_843f56ab73.py): the current
  proxy, with its acceptor process, dropped some connections under concurrency, which the engine
  sent again and counted although they never reached OpenRouter.
- paper/sections/eval_sembench.tex: SemBench's Movie scenario on Gemini 3.8 Flash (2026-11-17; Tentō
  three runs on engine adeeb8ceba, 2026-11-20), the systems at default thinking; quality from sembench_movie.quality (relative errors as 1 minus the
  error).
- paper/sections/eval_sembench_bigquery.tex: BigQuery against Tentō at low thinking on SemBench's
  Movie scenario (a table of its own since 2026-11-17).

- Calls: the requests that returned an answer (Tentō: the engine's count; the other systems: the
  usage proxy's or Cloud Monitoring's count, without refused and retried requests).
- Cost: the tokens at the model's OpenRouter list price, the same for every system (Vertex AI bills
  Gemini 3.8 Flash at the same price).
- Quality: against the ground truth of the exported data (see quality()). Queries whose reference
  answers come from a reference model at the end of the experiments (W20, W1) or whose scorer is not
  written yet show "pending"; summaries (W15, W9) and the generated graph (W11) have no score.
- A run that reached the two-hour cap is a timeout; a query whose first run timed out runs once.

Usage:
    python3 scripts/paper/make_eval_table.py            # writes the tables, prints a summary
"""
import collections
import contextlib
import csv
import glob
import io
import json
import os
import re
import statistics
import sys

E = os.path.expanduser("~/lbug_data/paper_eval")
SECTIONS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "paper",
                                        "sections"))
OUT_BIGQUERY = os.path.join(SECTIONS, "eval_bigquery.tex")
OUT_SEMBENCH = os.path.join(SECTIONS, "eval_sembench.tex")
OUT_SEMBENCH_BQ = os.path.join(SECTIONS, "eval_sembench_bigquery.tex")
OUT_SEMBENCH_ECOMM = os.path.join(SECTIONS, "eval_sembench_ecomm.tex")
OUT_ABLATION = os.path.join(SECTIONS, "eval_ablation.tex")

MODELS = [("g38", "M1"), ("h55", "M2")]
PRICE = {"g38": (0.825e-6, 4.125e-6), "g38low": (0.825e-6, 4.125e-6),  # OpenRouter, per token
         "h55": (0.10e-6, 0.50e-6)}
SYSTEMS = [("lotus", "LOTUS"), ("flock", "FlockMTL"), ("ipdb", "iPDB"),
           ("neo4j", r"Neo4j$^{\dagger}$"), ("memgraph", "Memgraph"), ("tento", r"\sys{}")]
# Not run on a model: iPDB's batched requests carry a JSON-schema field that
# Anthropic's API rejects (HTTP 400), so it falls back to one call per row on Haiku 5.5.
SKIPPED = {("ipdb", "h55")}
# W19: the semantic selection on a property of an edge, which every system runs.
# W24 (the genre and the year of 500 movies) and W25 (the negative reviews of one critic) are not
# in the paper since 2026-12-21. They and their records stay; the tables and the appendix leave
# them out. Since 2026-12-28 the scripts and the records carry the paper's numbers.
NOT_IN_PAPER = {"W24", "W25"}


def paper_numbers(text):
    """The text of a generated file, checked: it names no query that is not in the paper."""
    left = sorted(set(re.findall(r"\bW\d+\b", text)) & NOT_IN_PAPER)
    assert not left, f"a query that is not in the paper is still named: {left}"
    return text


ROW_QUERIES = ["W12", "W13", "W14", "W15", "W16", "W17", "W18", "W19", "W20", "W21"]
# W4 (2026-12-29): the semantic scoring of whole routes, which only \sys{} expresses natively.
GRAPH_QUERIES = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W10", "W11"]
# Images as model input (feature 14; into Table 3). M2 ran with the engine of
# the merged branch llm-build-graph (W22 and W23 again after the join fixes, 2026-11-16), M1 with
# the main tree at ddb676dba8 (lane G8, 2026-11-16); the records carry an engine field. W22 and W23
# ran again on SemBench's sf500 instead of fashion500: Tentō and LOTUS on both
# models with the main tree (Tentō: ddb676dba8 and the uncommitted changes of 2026-11-17/18).
# W26 (a graph built from images) is not in the paper since 2026-12-06; its records stay in tento_images/.
IMAGE_QUERIES = ["W22", "W23"]

# What each system cannot express (Table 1 and the appendix), and what it expresses only with a
# plain text completion whose answer the client parses (no native operator; marked in the table).
# iPDB, FlockMTL and BigQuery express W1 and W2 as recursive CTEs.
RECURSIVE_CTE = {"W1", "W2"}
# Images (checked 2026-11-15 in the installed versions and the docs): LOTUS (ImageArray), FlockMTL
# (context_columns of type 'image', since v0.4.0) and BigQuery (ObjectRef) pass images to the
# model, so W22 and W23 are expressible there (LOTUS runs them since 2026-11-16, as SemBench's
# LOTUS code for ecomm Q8/Q9; FlockMTL and BigQuery not run); iPDB, Neo4j (completion takes text;
# only an image embedding) and Memgraph (llm.complete takes text) send text only. W26 builds a
# graph from images, which needs both.
IMAGES_TEXT_ONLY = set(IMAGE_QUERIES)
UNSUPPORTED = {
    "lotus": {"W18"} | set(GRAPH_QUERIES),
    "flock": {"W18"} | (set(GRAPH_QUERIES) - RECURSIVE_CTE),
    "ipdb": (set(GRAPH_QUERIES) - RECURSIVE_CTE) | IMAGES_TEXT_ONLY,
    "neo4j": {"W17", "W18", "W3", "W4", "W6", "W7", "W8", "W11", "W9", "W10"} | IMAGES_TEXT_ONLY,
    # W16 (2026-12-29): Memgraph's llm.complete() is a text completion, not a scoring function,
    # so its W16 is not shown either (it was a timeout with both models; the records stay).
    "memgraph": {"W24", "W15", "W16", "W17", "W18", "W3", "W4", "W6", "W7", "W8", "W11", "W9",
                 "W10"}
                | IMAGES_TEXT_ONLY,
    "tento": set(),
    "bigquery": {"W18"} | (set(GRAPH_QUERIES) - RECURSIVE_CTE),
}
# Memgraph's W24 and W15 and Neo4j's and Memgraph's W17 are not expressible (as in
# Table 2: Memgraph has no typed outputs and no semantic aggregation, neither system a semantic
# score). They were run as plain text completions that the client parsed (marked with a double
# dagger until then); those records stay in baselines/ but are no longer shown.
# W26 is not scored in the table: its lexical precision and recall against Visual
# Genome's objects and relationships are in Section 6.3, from
# tento_images/score_w24.py on the three runs of the table.
# W8: not scored, since its query does not return the members and the summary
# is free text; W3 and W6 have scorers since that day (w3_truth, w6_truth).
# W8 is scored since 2026-12-22: its result names the community's members (w8_score).
# W4: its scores are a subjective judgment, and the data has no reference ranking.
NOT_SCORED = {"W4", "W9", "W11", "W15"}
PENDING = set()
BIGQUERY_QUERIES = [q for q in ["W1", "W2", "W12", "W13", "W14", "W24", "W15", "W16", "W17", "W25",
                                "W19", "W20", "W21"] if q not in NOT_IN_PAPER]
# SemBench's Movie scenario (sembench_movie.py): Gemini 3.8 Flash only; the
# baselines run SM5-SM7 once (run_baselines.ONCE), Tentō three times. FlockMTL since 2026-11-17;
# it sends them straight to OpenRouter (run_baselines.FLOCK_DIRECT).
SEMBENCH_QUERIES = [f"SM{i}" for i in range(1, 11)]
# All of them since 2026-11-17 20:10: through the proxy its client lost requests on the small ones
# too (run_baselines.FLOCK_DIRECT).
SEMBENCH_FLOCK_DIRECT = SEMBENCH_QUERIES
SEMBENCH_SYSTEMS = [("lotus", "LOTUS"), ("flock", "FlockMTL"), ("ipdb", "iPDB"),
                    # No dagger on Neo4j in Table 6 and no note pointing at Table 4.
                    ("neo4j", "Neo4j"),
                    ("memgraph", "Memgraph"), ("tento", r"\sys{}")]
# SemBench's E-Commerce scenario (sembench_ecomm.py): its sample sf500, Gemini
# 3.8 Flash, Tentō against LOTUS and FlockMTL only; every cell the median of three runs. Tentō's
# records are in sembench_ecomm/tento: three runs on engine adeeb8ceba (2026-11-20; the older
# ones in sembench_ecomm/tento.bak-20261120-before-adeeb8ceba).
ECOMM_QUERIES = [f"SE{i}" for i in range(1, 15)]
ECOMM_SYSTEMS = [("lotus", "LOTUS"), ("flock", "FlockMTL"), ("tento", r"\sys{}")]
# The pairs of SM5-SM7: the 256 review rows of one movie (128 distinct reviews, each twice) with
# every row of another reviewId.
SEMBENCH_PAIRS = 65024
# Cells on a purple fill, apart from the comparison of quality: BigQuery does not
# stop at the LIMIT of SM5 and SM6 and asks the model about some 19,000 pairs to return 10. Its 10
# pairs are still the first ones its model accepted, not chosen among the others; the note says
# what each system asked.
# Empty since 2026-12-22: BigQuery's SM5 and SM6 cells in Table 8
# are ordinary cells again, without the purple fill and without the note under the table.
NO_LIMIT_STOP = set()
NOLIMIT = r"\cellcolor{nolimit}"

# ------------------------------------------------------------------------------- ground truth

def rows_of(path):
    return list(csv.DictReader(open(os.path.join(E, "export", path))))


REVIEWS = {int(r["id"]): r for r in rows_of("review.csv")}
MOVIES = {int(r["id"]): r for r in rows_of("movie.csv")}
GT_COUNTRY = {r["code"]: r["gt_country"] for r in rows_of("airport.csv")}
SHYAMALAN = {r["id"] for r in rows_of("person.csv") if r["name"] == "Shyamalan, M. Night"}
SHY_FILMS = {int(w["movie_id"]) for w in rows_of("worked_on.csv")
             if w["person_id"] in SHYAMALAN and w["role"] == "director"}
TWELVE = ['JFK', 'LHR', 'CDG', 'NRT', 'SYD', 'GRU', 'YYZ', 'FRA', 'MAD', 'DEL', 'JNB', 'MEX']
RATINGS = {"G", "PG", "PG-13", "R", "NC-17"}

SYN = {"thriller": "mystery & thriller", "mystery": "mystery & thriller",
       "suspense": "mystery & thriller", "science fiction": "sci-fi", "scifi": "sci-fi",
       "sci fi": "sci-fi", "family": "kids & family", "kids": "kids & family",
       "children's": "kids & family", "biographical": "biography", "biopic": "biography",
       "animated": "animation", "romantic": "romance", "historical": "history",
       "sport": "sports & fitness", "sports": "sports & fitness"}
COUNTRY_ALIAS = {"usa": "united states", "united states of america": "united states", "us": "united states",
                 "uk": "united kingdom", "great britain": "united kingdom", "england": "united kingdom",
                 "scotland": "united kingdom", "wales": "united kingdom",
                 "northern ireland": "united kingdom",
                 "democratic republic of the congo": "congo (kinshasa)", "dr congo": "congo (kinshasa)",
                 "drc": "congo (kinshasa)", "republic of the congo": "congo (brazzaville)",
                 "congo": "congo (brazzaville)", "ivory coast": "cote d'ivoire",
                 "côte d'ivoire": "cote d'ivoire", "south korea": "south korea",
                 "republic of korea": "south korea", "korea": "south korea",
                 "czechia": "czech republic", "russian federation": "russia",
                 "burma": "burma", "myanmar": "burma", "eswatini": "swaziland",
                 "north macedonia": "macedonia", "türkiye": "turkey", "turkiye": "turkey",
                 "cabo verde": "cape verde", "the bahamas": "bahamas", "the gambia": "gambia",
                 "timor-leste": "east timor", "vatican city": "vatican"}


def norm_country(name):
    a = str(name or "").strip().strip(".").lower()
    a = re.sub(r"^the ", "", a)
    return COUNTRY_ALIAS.get(a, a)


def truthy(v):
    if isinstance(v, str):
        return v.strip().lower().startswith(("true", "yes"))
    return bool(v)


def genre_ok(answer, mid):
    labels = {g.strip().lower() for g in MOVIES[mid]["genre_gt"].split(",") if g.strip()}
    a = re.sub(r"[^a-z&' -]", "", str(answer or "").lower()).strip()
    return a in labels or SYN.get(a) in labels


def genre_of(row):
    """The genre of a W24 row: a column, or a field of a JSON answer (FlockMTL, Memgraph)."""
    if len(row) >= 3:
        return row[1]
    m = re.search(r"\{.*\}", str(row[1] or ""), re.S)
    try:
        return json.loads(m.group(0)).get("genre") if m else None
    except ValueError:
        return None


def f1(got, truth):
    got, truth = set(got), set(truth)
    hit = len(got & truth)
    if not hit:
        return 0.0
    p, r = hit / len(got), hit / len(truth)
    return 2 * p * r / (p + r)


def w19_truth():
    """The (title, role) tuples of W19, with their numbers: the credits of the first 50 movies by
    id whose role is a job behind the camera, which is every role of the data but 'actress';
    a credit without a role is not among them."""
    first = sorted(MOVIES)[:50]
    titles = {m: MOVIES[m]["title"] for m in first}
    return collections.Counter((titles[int(r["movie_id"])], r["role"])
                               for r in rows_of("worked_on.csv")
                               if int(r["movie_id"]) in titles and r["role"]
                               and r["role"] != "actress")


def negative_truth():
    return {rid for rid, r in REVIEWS.items() if r["text"] and r["sentiment_gt"] == "NEGATIVE"}


def w2_truth():
    adj = {}
    for f in rows_of("flight.csv"):
        if (GT_COUNTRY.get(f["src"]) == "United States"
                and GT_COUNTRY.get(f["dst"]) == "United States"):
            adj.setdefault(f["src"], set()).add(f["dst"])
    one = adj.get("HNL", set())
    return one | {t for m in one for t in adj.get(m, set())}


def w3_truth():
    """The routes of W3 (the stops after JFK) whose stops all lie in Europe, by w3_europe.csv
    (Cyprus, the Canary Islands and Madeira count as Europe): the airports of JFK's one- and two-flight routes through a European or
    transcontinental country, each with its continent decided by the UN geoscheme and, in
    transcontinental countries and remote islands, by where the airport lies (the rule column)."""
    europe = {r["code"] for r in csv.DictReader(open(os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "w3_europe.csv"))) if r["europe"] == "yes"}
    adj = {}
    for f in rows_of("flight.csv"):
        adj.setdefault(f["src"], set()).add(f["dst"])
    one = {a for a in adj.get("JFK", set()) if a in europe}
    return {(a,) for a in one} | {(a, b) for a in one for b in adj.get(a, set())
                                  if b in europe and b != "JFK"}


def w6_truth():
    """(post, comment, subject changes) of W6's reply paths, from export/ldbc_w6_truth.csv,
    written by export_w6_truth.py (the rule of the G3 evaluation: a reply keeps the subject when
    one of the two messages contains the other's first clause, "About X")."""
    return {(int(r["post"]), int(r["comment"]), r["state"]) for r in rows_of("ldbc_w6_truth.csv")}


def w7_score(rows):
    """W7 since 2026-12-21: the three friends with the most friendships among the others,
    scored as in the subgraph-size experiment (scalability_report.central_score: the share of the
    named friends that are right, of those that can be right). Until then W7 asked whether a
    friend knows none of the other friends and was scored by accuracy."""
    import scalability_report
    return scalability_report.central_score(rows, *scalability_report.friends_truth())


def w8_score(rows):
    """W8 since 2026-12-22: per community, the share of the three
    central members the LLM names that are right, of those that can be right; a member is right
    if they have at least as many friendships inside the community as the member with the third
    most (and at least one). The mean over the communities; the summary is free text and is not
    scored. A row is (member_ids, members, friendships, answer); records of the query before
    that day have no member_ids and are not scored (None)."""
    import scalability_report
    nbr, name = scalability_report.friends_truth()
    total, scored = 0.0, 0
    for row in rows:
        if len(row) < 4 or not isinstance(row[0], list):
            return None
        members = {int(i) for i in row[0]}
        own = {m: len(nbr[m] & (members - {m})) for m in members}
        degree = collections.defaultdict(int)  # by full name: the best of the members of that name
        for m, d in own.items():
            degree[name[m]] = max(degree[name[m]], d)
        least = max(sorted(own.values(), reverse=True)[2], 1)
        possible = min(3, sum(1 for d in own.values() if d >= least))
        if not possible:
            continue
        answer = row[-1] if isinstance(row[-1], dict) else {}
        names = {str(n).strip() for n in (answer.get("central") or [])}
        total += min(sum(1 for n in names if degree.get(n, 0) >= least), possible) / possible
        scored += 1
    return total / scored if scored else None


def w10_truth():
    """Per company: the country, and each employee's number of friends among the employees.
    export/ldbc_w10_truth.csv was written from ldbc.lbdb (2026-11-13) by
        MATCH (o:Organisation)<-[:workAt]-(m:Person) WITH o, collect(DISTINCT m) AS ms,
          count(DISTINCT m) AS n WHERE n >= 20 AND n <= 40
        MATCH (o)-[:Organisation_isLocatedIn]->(c:Place) UNWIND ms AS m
        OPTIONAL MATCH (m)-[e:knows]-(x:Person) WHERE x IN ms
        RETURN o.name AS company, c.name AS country, m.firstName + ' ' + m.lastName AS name,
          count(e) AS deg;"""
    degrees, country = {}, {}
    for r in rows_of("ldbc_w10_truth.csv"):
        degrees.setdefault(r["company"], {})[r["name"]] = int(r["deg"])
        country[r["company"]] = r["country"]
    return degrees, country


def w10_score(rows):
    """Per group, the share of right answers among the country and the three central members (a
    member is right if it has friends in the group and as many as the third most connected);
    averaged over all groups, a missing group counting 0."""
    degrees, country = w10_truth()
    total = 0.0
    for company, _, answer in rows:
        if company not in degrees or not isinstance(answer, dict):
            continue
        d = degrees[company]
        third = sorted(d.values(), reverse=True)[2]
        names = {str(n).strip() for n in (answer.get("central") or [])}
        hits = sum(1 for n in names if d.get(n, 0) >= max(third, 1))
        ok = norm_country(answer.get("country")) == norm_country(country[company])
        total += (ok + min(hits, 3)) / 4
    return total / len(degrees)


def reference(part):
    """The reference model's answers (reference_opus.py): Claude Opus 5.5, one row per request."""
    path = os.path.join(E, "reference", f"{part}.json")
    return json.load(open(path))["rows"] if os.path.exists(path) else None


def year_of(row):
    """The year of a W24 row: a column, or a field of a JSON answer (FlockMTL, Memgraph)."""
    value = row[2] if len(row) >= 3 else None
    if len(row) == 2:
        m = re.search(r"\{.*\}", str(row[1] or ""), re.S)
        try:
            value = json.loads(m.group(0)).get("year") if m else None
        except ValueError:
            value = None
    try:
        return int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None


FASHION = os.path.expanduser("~/lbug_data/ecomm_sf500/products.json")
SIMPLE_COLOURS = ["Black", "Blue", "Red", "White", "Orange", "Green"]


def fashion_truth(q):
    """The answer pairs of W22 and W23 on SemBench's ecomm sample sf500 (fashion500 until
    2026-11-18), as in tento_images/score_w22_w23.py: W22, each description of 2,000 characters or
    more with its own product's image; W23, the ordered pairs of the 28 products of the query's
    filter with the same article type and base colour."""
    products = json.load(open(FASHION))
    if q == "W22":
        return {(p["id"], p["id"]) for p in products if len(p["description"]) >= 2000}
    sel = [p for p in products if p["base_colour"] in SIMPLE_COLOURS and not p["colour1"]
           and not p["colour2"] and p["price"] < 800]
    return {(a["id"], b["id"]) for a in sel for b in sel if a["id"] != b["id"]
            and a["base_colour"] == b["base_colour"] and a["article_type"] == b["article_type"]}


def sembench_quality(q, rows):
    """SemBench's metric (sembench_movie.quality), its relative errors turned into 1 minus the
    error (at least 0), so that higher is better throughout, as for W14."""
    import sembench_movie
    if rows is None:
        return None
    v = sembench_movie.quality(q, rows)
    return max(0.0, 1.0 - v) if sembench_movie.METRIC[q] == "relative error" else v


def w26_object_recall(record):
    """W26 in the ablation table: the share of the objects that Visual Genome annotates in the 100
    images that the scene graph of a run names. Matched by word, as the object recall of Section
    6.3 (~/lbug_data/paper_eval/tento_images/score_w24.py, whose object part this repeats). The
    systems table leaves W26 unscored (NOT_SCORED)."""
    def singular(w):
        if len(w) > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        if len(w) > 4 and re.search(r"(sses|xes|ches|shes)$", w):
            return w[:-2]
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            return w[:-1]
        return w

    def norm(t):
        t = re.sub(r"^\d+/", "", (t or "").lower())
        t = re.sub(r"[\s_#-]*\d+$", "", t)
        ws = [w for w in re.sub(r"[^a-z ]", " ", t).split() if w not in ("a", "an", "the")]
        return " ".join(ws[:-1] + [singular(ws[-1])]) if ws else ""

    def head(t):
        return t.split()[-1] if t else ""

    def match(labels, accepted):
        return any(x in accepted or head(x) in accepted for x in labels if x)

    objs = {}
    for img, _, n in record["results"][1][0]["rows"]:
        labels = [norm(n.get("name") or n.get("key"))] + [
            norm(v) for k, v in n.items()
            if isinstance(v, str) and re.search(r"type|kind|category|species", k) and v]
        objs.setdefault(img, []).append(labels)
    found = annotated = 0
    for g in json.load(open(os.path.expanduser("~/lbug_data/vg100/gt.json"))):
        names = {}
        for o in g["objects"]:
            n = norm(o["name"])
            if n:
                names.setdefault(n, set()).update(
                    {norm(x.split(".")[0].replace("_", " ")) for x in o["synsets"]}
                    | {n, head(n)})
        annotated += len(names)
        found += sum(1 for accepted in names.values()
                     if any(match(x, accepted) for x in objs.get(g["image_id"], [])))
    return found / annotated


def quality(q, rows):
    if q in SEMBENCH_QUERIES:
        return sembench_quality(q, rows)
    if q in ECOMM_QUERIES:  # SemBench's metric: F1 or the adjusted Rand index
        import sembench_ecomm
        return sembench_ecomm.quality(q, rows)
    if q in NOT_SCORED or q in PENDING or rows is None:
        return None
    if q in ("W22", "W23"):
        return f1({tuple(row) for row in rows}, fashion_truth(q))
    if q == "W8":
        return w8_score(rows)
    if q == "W10":
        return w10_score(rows)
    if q == "W20":  # share of the returned posts that mention an athlete
        ref = reference("W20")
        judged = {r[0]: bool(r[1]) for r in ref or []}
        ids = [row[0] for row in rows]
        if not ids or any(i not in judged for i in ids):
            return None  # the reference model has not judged these posts yet
        return sum(judged[i] for i in ids) / len(ids)
    if q == "W1":  # F1 of the end airports against the reference model's
        ref = reference("W1")
        if not ref or not rows:
            return None
        ends = rows[0][2] or []
        if isinstance(ends, str):  # BigQuery's graph run records the array as text
            import ast
            ends = ast.literal_eval(ends)
        return f1(set(ends), set(ref[0][2]))
    neg = negative_truth()
    if q == "W12":
        scored = [(rid, v) for rid, v in rows if REVIEWS.get(rid, {}).get("text")]
        return sum(truthy(v) == (rid in neg) for rid, v in scored) / len(scored)
    if q in ("W13", "W24"):
        scored = [(row[0], row[1] if q == "W13" else genre_of(row)) for row in rows
                  if MOVIES[row[0]]["genre_gt"]]
        genre = sum(genre_ok(g, mid) for mid, g in scored) / len(scored)
        if q == "W13":
            return genre
        # W24: the mean of the genre accuracy and the share of years equal to the reference's
        years = {r[0]: r[1] for r in reference("W24_year") or []}
        if not years:
            return None
        got = {row[0]: year_of(row) for row in rows}
        return (genre + sum(got.get(m) == y for m, y in years.items()) / len(years)) / 2
    if q == "W14":  # 1 - relative error of the per-film counts
        truth = {}
        for rid in neg:
            mid = int(REVIEWS[rid]["movie_id"])
            if mid in SHY_FILMS:
                truth[MOVIES[mid]["title"]] = truth.get(MOVIES[mid]["title"], 0) + 1
        got = {t: c for t, c in rows}
        return 1 - sum(abs(got.get(t, 0) - c) for t, c in truth.items()) / sum(truth.values())
    if q == "W16":  # precision of the five returned reviews
        return sum(row[0] in neg for row in rows[:5]) / 5
    if q == "W17":  # pairs of films in the order of their share of positive reviews
        share = {}
        for rid, r in REVIEWS.items():
            mid = int(r["movie_id"])
            if mid in SHY_FILMS and r["text"]:
                pos, n = share.get(MOVIES[mid]["title"], (0, 0))
                share[MOVIES[mid]["title"]] = (pos + (r["sentiment_gt"] == "POSITIVE"), n + 1)
        truth = {t: p / n for t, (p, n) in share.items()}
        got = {t: s for t, s in rows if s is not None}
        titles = sorted(truth)
        pairs = [(a, b) for i, a in enumerate(titles) for b in titles[i + 1:]]
        return sum((got.get(a, 0) - got.get(b, 0)) * (truth[a] - truth[b]) > 0
                   for a, b in pairs) / len(pairs)
    if q == "W18":
        return f1({str(r[0]).strip().upper().replace(" ", "") for r in rows}, RATINGS)
    if q == "W21":
        return f1({(c, norm_country(n)) for c, n in rows},
                  {(c, norm_country(GT_COUNTRY[c])) for c in TWELVE})
    if q == "W25":
        truth = {rid for rid in neg if REVIEWS[rid]["critic"] == "James Berardinelli"}
        return f1({row[0] for row in rows}, truth)
    if q == "W19":  # F1 over the returned (title, role) tuples, as a multiset
        truth = w19_truth()
        got = collections.Counter((row[0], row[1]) for row in rows)
        hit = sum((got & truth).values())
        if not hit:
            return 0.0
        p, r = hit / sum(got.values()), hit / sum(truth.values())
        return 2 * p * r / (p + r)
    if q == "W2":
        return f1({row[0] for row in rows}, w2_truth())
    if q == "W3":  # F1 of the routes, as the stops after JFK
        return f1({tuple(row[0][1:]) for row in rows}, w3_truth())
    if q == "W6":  # F1 of (post, comment, number of subject changes)
        return f1({(int(p), int(c), str(s).strip()) for p, c, s in rows}, w6_truth())
    if q == "W7":
        return w7_score(rows)
    if q == "W5":
        codes = [c for c in GT_COUNTRY if c < "ATZ"]
        got = {c: n for c, n in rows}
        return sum(norm_country(got.get(c)) == norm_country(GT_COUNTRY[c]) for c in codes) / len(codes)
    return None

# ----------------------------------------------------------------------------------- results

# Further runs of Tentō with the settings of Table 3 (16 rows a request, 16 requests at a time,
# default thinking), made for side checks. Tentō's cell takes the best of all
# its runs with these settings (the caption says so). batch_test and effort_test: Gemini,
# batch_latency.py at batch 16, threads 16, default effort; tento_batch_check: Haiku, the default
# configuration of the rows-per-request check.
# Tentō reran W1-W26 three times on engine adeeb8ceba, and every table shows the
# median of these runs, as for the other systems; the side-check runs no longer count (the earlier
# runs are in tento.bak-20261119-before-adeeb8ceba/).
EXTRA_TENTO = {}


# SemBench Movie's queries that BigQuery ran as graph queries (the fast ones,
# three times each; SM7 once on 2026-12-16, it reaches the time limit; SM5 and SM6 three times
# each by 2026-12-17): all ten. Their runs in SQL stay in bigquery/.
BIGQUERY_GRAPH_SEMBENCH = ["SM1", "SM2", "SM3", "SM4", "SM5", "SM6", "SM7", "SM8", "SM9", "SM10"]


def bigquery_dir(q):
    """BigQuery's runs: W1, W2, W12-W21, W24 and W25 as graph queries (GQL, run_bigquery_graph.py, from 2026-12-13);
    SemBench's queries as graph queries where they ran so (BIGQUERY_GRAPH_SEMBENCH), else in SQL."""
    return ("bigquery_graph" if q in BIGQUERY_QUERIES or q in BIGQUERY_GRAPH_SEMBENCH
            else "bigquery")


def span(names):
    """SM1, SM2, SM3, SM4, SM8 -> SM1--SM4 and SM8; two neighbours stay two names (SM5 and SM6)."""
    nums = sorted(int(n[2:]) for n in names)
    groups = []
    for n in nums:
        if groups and n == groups[-1][1] + 1:
            groups[-1][1] = n
        else:
            groups.append([n, n])
    parts = []
    for a, b in groups:
        parts += [f"SM{a}"] if a == b else [f"SM{a}", f"SM{b}"] if b == a + 1 else [f"SM{a}--SM{b}"]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


# Tables 6 and 7 keep Tentō's runs of before the proxy rerun: Table 6's column
# of Tentō on SemBench Movie with M1, and all of Tentō's low-thinking cells of Table 7. move_old.py
# put those records into the folders *.bak-20261221-before-proxy-rerun. Table 8 (SemBench at low
# thinking) and Table 9 (config_runs) read the rerun's records. (In the rerun, two of the three
# low-thinking runs of the airport-country join, W21, paired an airport with its country's
# overseas territories as well: F1 1.000, 0.429, 0.453.)
LOW_BEFORE_RERUN = set(BIGQUERY_QUERIES)
SEMBENCH_BEFORE_RERUN = set(SEMBENCH_QUERIES)
BEFORE_RERUN = ".bak-20261221-before-proxy-rerun"


def run_paths(system, q, model):
    """The records of one cell's runs, without Tentō's side-check runs."""
    if system == "tento" and model == "g38low" and q in LOW_BEFORE_RERUN:
        return glob.glob(f"{E}/tento{BEFORE_RERUN}/{q}-default-{model}-run*.json")
    if system == "tento" and model == "g38" and q in SEMBENCH_BEFORE_RERUN:
        return glob.glob(f"{E}/sembench_movie/tento{BEFORE_RERUN}/{q}-default-{model}-run*.json")
    if system == "tento":
        sub = ("sembench_movie/tento" if q in SEMBENCH_QUERIES else
               "sembench_ecomm/tento" if q in ECOMM_QUERIES else "tento")
        return glob.glob(f"{E}/{sub}/{q}-default-{model}-run*.json")
    if system == "bigquery":
        return glob.glob(f"{E}/{bigquery_dir(q)}/{q}-bigquery-{model}-run*.json")
    return glob.glob(f"{E}/baselines/results/{q}-{system}-{model}-run*.json")


def runs(system, q, model):
    if system == "tento":
        paths = run_paths(system, q, model)
        if q not in SEMBENCH_QUERIES:
            for pattern in EXTRA_TENTO.get(model, []):
                paths += glob.glob(f"{E}/" + pattern.format(q=q))
    else:
        paths = glob.glob(f"{E}/baselines/results/{q}-{system}-{model}-run*.json")
    if system == "bigquery":
        paths = glob.glob(f"{E}/{bigquery_dir(q)}/{q}-bigquery-{model}-run*.json")
    out = []
    pin, pout = PRICE[model]
    for p in sorted(paths):
        d = json.load(open(p))
        if d.get("skipped"):
            continue
        u = d.get("usage") or {}
        # The baselines' calls are counted at the proxy or in Cloud Monitoring, one per request
        # sent; requests refused with HTTP 429 (rate limit) and sent again are not counted
        # (the tables say so). Tentō's runs go through the same proxy since 2026-12-21
        # (run_tento.py --proxy): their "usage" holds the proxy's counts without those requests.
        if system != "tento" and u and "rate_limited_calls" not in u:
            print(f"warning: {p} has no rate_limited_calls; rerun --recount / --usage")
        calls = u.get("calls") if system == "tento" else (
            (u.get("calls") or 0) - (u.get("rate_limited_calls") or 0))
        cost = (u.get("prompt_tokens") or 0) * pin + (u.get("completion_tokens") or 0) * pout
        if d.get("timeout"):
            # The calls and tokens up to the cap, where the runner counted them.
            out.append({"timeout": True, "calls": calls if u else None, "cost": cost})
            continue
        if d.get("error") or "seconds" not in d:
            continue
        rows = d["results"][-1][-1]["rows"] if "results" in d else d.get("rows")
        out.append({"timeout": False, "seconds": float(d["seconds"]), "calls": calls, "cost": cost,
                    "quality": quality(q, rows)})
    return out


def failed_runs(system, q, model):
    """The errors of the runs that ended with a runtime error (not a timeout)."""
    errors = []
    for p in sorted(run_paths(system, q, model)):
        d = json.load(open(p))
        if not d.get("skipped") and not d.get("timeout") and d.get("error"):
            errors.append(str(d["error"]))
    return errors


# Short reasons for the table note, by a phrase of the system's error message.
FAILURE_REASONS = [
    ("No matching JSON end found", "it cannot parse an answer of the LLM"),
    ("Output extraction error", "an empty or unreadable answer of the LLM ends the query, "
                                "since FlockMTL does not retry"),
    ("Empty streaming response", "a request ends without an answer"),
    # FlockMTL's message when OpenRouter's stream ends with finish_reason "error" (SemBench SM5,
    # 2026-11-17): the same failure as an empty answer.
    ("did not finish successfully", "an empty or unreadable answer of the LLM ends the query, "
                                    "since FlockMTL does not retry"),
]


# Cells whose error message hides the cause, with the cause found by hand:
# FlockMTL reports Anthropic's HTTP 400 for an image labelled image/png that is a JPEG as an empty
# answer (seen by sending its captured request to OpenRouter as it is).
# The cause on Haiku says that FlockMTL declares every image as PNG and that
# Anthropic's API rejects it (a request captured that day: "data:image/png;base64,/9j/...", JPEG
# bytes under a PNG label).
FAILURE_CAUSE = {("flock", "W22", "h55"): ("it declares every image as PNG in its request to "
                                           "the LLM, although the images are JPEG, and "
                                           "Anthropic's API rejects the request"),
                 ("flock", "W23", "h55"): ("it declares every image as PNG in its request to "
                                           "the LLM, although the images are JPEG, and "
                                           "Anthropic's API rejects the request"),
                 # 2026-11-17: FlockMTL sends every request of a batch at once (W22's first: 125
                 # requests, 236 MB; W23's: 228, about 1 GB). Replaying W22's first batch with curl
                 # (HTTP/2, google/gemini-2.5-flash-lite) three times, 3, 1 and 0 of the 125
                 # uploads ended with a TLS alert (bad record mac). FlockMTL does not read curl's
                 # result: a request without a reply shows as an empty response with the last
                 # status seen, 100 (Continue, the answer to Expect: 100-continue).
                 ("flock", "W22", "g38"): "it uploads all requests of a batch at once, 125 "
                                          "requests with 236\\,MB of images in W22's first, and "
                                          "does not retry when a few of these uploads end with a "
                                          "TLS error, as 0 to 3 of the 125 did in each of three "
                                          "replays of that batch",
                 ("flock", "W23", "g38"): "it uploads all requests of a batch at once, 125 "
                                          "requests with 236\\,MB of images in W22's first, and "
                                          "does not retry when a few of these uploads end with a "
                                          "TLS error, as 0 to 3 of the 125 did in each of three "
                                          "replays of that batch"}


def failure_reason(errors):
    reasons = []
    for e in errors:
        reasons.append(next((r for phrase, r in FAILURE_REASONS if phrase in e),
                            "a runtime error"))
    # sorted(): with a tie (FlockMTL's W2 with M2 failed once for each of two reasons) the choice
    # must not depend on the order of a set, which changes from one run of this script to the next.
    return max(sorted(set(reasons)), key=reasons.count)


# The cells shown as runtime failures while a table is written: (system, query, model, reason).
FAILED = []
# Cells shown as failures although some of their runs finished: (system, query, model) -> (runs
# that failed, all runs). A cell of another system whose runs mostly failed is a
# runtime failure too (iPDB's W1 with M1 finished in three of five runs and stays a number;
# FlockMTL's SE7 with M1 and W2 with M2 finished in one of three).
PARTIAL = {}
# Cells shown as runtime failures without a run on that model: the query
# failed in every run on the other model (FlockMTL's W1, and its W16 after two
# more runs on Haiku failed as well, since it does not retry). The note says that they were not run.
# 2026-12-21: FlockMTL's W1, W2 and W16 run through the usage proxy now and finish on Haiku, so they
# run on Gemini as well and the two cells of this list are gone.
FAILED_UNRUN = {}


# Cells that show the better of two runs instead of a median of three: FlockMTL's
# W1 and W16 with M1 take about 100 minutes a run through the proxy.
# The better run: the highest quality, then the lowest cost, then the shortest time.
# W1 finished once in four attempts; the others ended with "Empty streaming response ... HTTP 0"
# on a request that never reached the proxy's log, so the cell shows that one run and is not a
# runtime failure of FlockMTL. The value is the
# number of finished runs the cell needs.
BEST_OF_TWO = {("flock", "W1", "g38"): 1, ("flock", "W16", "g38"): 2}


def cell(system, q, model, tento_best=True):
    """('unsupported' | 'skipped' | 'pending-run' | 'timeout' | 'ok', medians, number of runs);
    tento_best=False gives Tentō's median as for the other systems (Tables 4-6)."""
    if q in UNSUPPORTED[system]:
        return "unsupported", None, 0
    if (system, model) in SKIPPED:
        return "skipped", None, 0
    rs = runs(system, q, model)
    if (system, q, model) in BEST_OF_TWO:
        finished = [r for r in rs if not r["timeout"]]
        if len(finished) < BEST_OF_TWO[(system, q, model)]:
            return "pending-run", None, 0
        best = min(finished, key=lambda r: (-r["quality"] if r["quality"] is not None else 0,
                                            r["cost"], r["seconds"]))
        return "ok", {k: best[k] for k in ("seconds", "calls", "cost", "quality")}, len(finished)
    errors = failed_runs(system, q, model)
    if not rs or (system != "tento" and len(errors) > len(rs)):
        # Every run, or most runs, ended with a runtime error (a cross on
        # another fill than the one of a query the system cannot express, as in Table 6 of the
        # iPDB paper; most runs).
        if errors:
            reason = FAILURE_CAUSE.get((system, q, model)) or failure_reason(errors)
            if rs:
                PARTIAL[(system, q, model)] = (len(errors), len(errors) + len(rs))
            return "failed", {"reason": reason}, len(errors)
        if (system, q, model) in FAILED_UNRUN:
            return "failed", {"reason": None, "unrun": FAILED_UNRUN[(system, q, model)]}, 0
        return "pending-run", None, 0
    finished = [r for r in rs if not r["timeout"]]
    if system == "tento" and finished and tento_best:
        # Of the runs of one configuration, Tentō's cell shows its best run
        # (the highest quality, then the lowest cost, then the shortest time), the other systems'
        # cells the median of their runs. The captions say so.
        best = min(finished, key=lambda r: (-r["quality"] if r["quality"] is not None else 0,
                                            r["cost"], r["seconds"]))
        return "ok", {k: best[k] for k in ("seconds", "calls", "cost", "quality")}, len(rs)
    if any(r["timeout"] for r in rs):
        t = [r for r in rs if r["timeout"] and r["calls"]]
        med = {"calls": statistics.median(r["calls"] for r in t),
               "cost": statistics.median(r["cost"] for r in t)} if t else None
        return "timeout", med, len(rs)
    med = {k: statistics.median(r[k] for r in rs) for k in ("seconds", "calls", "cost")}
    qs = [r["quality"] for r in rs if r["quality"] is not None]
    med["quality"] = statistics.median(qs) if qs else None
    return "ok", med, len(rs)

# ------------------------------------------------------------------------------------- LaTeX

BEST = r"\cellcolor{best}"


def best_cell(c):
    """A best cell: bold on light blue (readable in grayscale and with red-green
    colour blindness, where the earlier light green looked like the light red and the grey)."""
    return c if c.startswith(BEST) else BEST + r"\textbf{" + c + "}"


def fmt_calls(n):
    return f"{n / 1000:.1f}K" if n >= 1000 else f"{n:.0f}"


def fmt_cost(c):
    return r"\$<0.001" if c < 0.0005 else f"\\${c:.3f}"


def fmt_secs(s):
    # No thousands comma (none anywhere in the paper).
    return f"{s:.0f}\\,s" if s >= 100 else f"{s:.1f}\\,s"


def row_cells(q, entries, bar_after_last=False, tento_best=True):
    """The LaTeX cells of one row; entries are the (system, model) of its column groups, and
    bar_after_last draws the rule after the last group (another block of groups follows);
    tento_best=False shows Tentō's median (Tables 4-6)."""
    cells = {s: cell(s, q, model, tento_best) for s, model in entries}
    last = None if bar_after_last else entries[-1][0]
    ok = {s: m for s, (kind, m, _) in cells.items() if kind == "ok"}
    # Tentō is the only system that answers: every other system cannot express the query, was
    # skipped, or reached the cap. All of Tentō's cells are then shaded. A
    # system not run yet keeps the row unshaded.
    others = [kind for s, (kind, _, _) in cells.items() if s != "tento"]
    only_tento = (cells.get("tento", ("",))[0] == "ok" and bool(others)
                  and all(kind in ("unsupported", "skipped", "timeout", "failed")
                          for kind in others))
    # 2026-11-15: the best values are compared as printed, so every cell that shows the best cost,
    # quality or time is marked. Before, the unrounded values decided: in W15, Tentō's 1 call at
    # $0.003 was not marked next to Neo4j's 3 calls at $0.003 (unrounded $0.00002 lower).
    best = {}
    if len(ok) >= 2:
        best["cost"] = fmt_cost(min(m["cost"] for m in ok.values()))
        # Of the cells that print the best cost, only those with the fewest
        # calls are marked (W20 and W15 with M2: Tentō's 4 calls and 1 call next to Neo4j's and
        # Memgraph's 65, 54 and 3 at the same printed cost).
        best["calls"] = min(m["calls"] for m in ok.values()
                            if fmt_cost(m["cost"]) == best["cost"])
        best["seconds"] = fmt_secs(min(m["seconds"] for m in ok.values()))
        qs = [m["quality"] for s, m in ok.items()
              if m["quality"] is not None and (s, q) not in NO_LIMIT_STOP]
        if len(qs) >= 2:
            best["quality"] = f"{max(qs):.3f}"
    out = []
    for s, _ in entries:
        kind, m, n = cells[s]
        bar = "|" if s != last else ""
        if kind == "unsupported":
            out.append(rf"\multicolumn{{3}}{{c{bar}}}{{\cellcolor{{nosupport}}\no}}")
            continue
        if kind == "skipped":
            out.append(rf"\multicolumn{{3}}{{c{bar}}}{{\cellcolor{{notrun}}skipped$^{{\S}}$}}")
            continue
        if kind == "failed":
            out.append(rf"\multicolumn{{3}}{{c{bar}}}{{\cellcolor{{failed}}\no}}")
            FAILED.append((s, q, dict(entries)[s], m["reason"]))
            continue
        if kind == "pending-run":
            out.append(rf"\multicolumn{{3}}{{c{bar}}}{{\cellcolor{{notrun}}\textit{{not run yet}}}}")
            continue
        if kind == "timeout":
            spent = (f" after {fmt_calls(m['calls'])}\\,|\\,{fmt_cost(m['cost'])}" if m else "")
            out.append(rf"\multicolumn{{3}}{{c{bar}}}{{\cellcolor{{timeout}}Timeout $>$ 2\,h{spent}}}")
            continue
        c1 = f"{fmt_calls(m['calls'])}\\,|\\,{fmt_cost(m['cost'])}"
        if ("cost" in best and fmt_cost(m["cost"]) == best["cost"]
                and m["calls"] == best["calls"]):
            c1 = best_cell(c1)
        if q in NOT_SCORED:
            c2 = "--"
        elif q in PENDING or m["quality"] is None:
            c2 = r"\textit{pend.}"
        else:
            c2 = f"{m['quality']:.3f}"
            if "quality" in best and c2 == best["quality"]:
                c2 = best_cell(c2)
        c3 = fmt_secs(m["seconds"])
        if "seconds" in best and c3 == best["seconds"]:
            c3 = best_cell(c3)
        if s == "tento" and only_tento:
            c1, c2, c3 = (best_cell(c) for c in (c1, c2, c3))
        if (s, q) in NO_LIMIT_STOP:
            c1, c2, c3 = (NOLIMIT + c.replace(BEST, "") for c in (c1, c2, c3))
        out.append(f"{c1} & {c2} & {c3}")
    return out, cells


def header(names):
    """The two header lines over the column groups, named in order."""
    groups = [rf"\multicolumn{{3}}{{c{'|' if i < len(names) - 1 else ''}}}{{\textbf{{{n}}}}}"
              for i, n in enumerate(names)]
    return [" & ".join(groups), " & ".join([r"Calls\,|\,Cost & Quality & Latency"] * len(names))]


def summarize(label, raw):
    parts = []
    for s, (kind, m, n) in raw.items():
        if kind == "ok":
            qual = "-" if m["quality"] is None else f"{m['quality']:.3f}"
            parts.append(f"{s}:{m['calls']:.0f}c ${m['cost']:.3f} q={qual} {m['seconds']:.0f}s n={n}")
        elif kind != "unsupported":
            parts.append(f"{s}:{kind}")
    print(label, " | ".join(parts))


# Queries scored against the reference model's answers, not a ground truth of the data: marked
# after the query's name, with a note under each table.
NEAR_TRUTH = {"W1", "W24", "W20"}
NEAR_TRUTH_TEXT = (r"$^{*}$\,Quality against a near-ground truth from Claude Opus~5.5, asked one "
                   r"tuple per request"
                   + ("." if "W24" in NOT_IN_PAPER else
                      r" (W24: the release years; its genres come from the data)."))
NEAR_TRUTH_NOTE = rf"\par\smallskip{{\raggedright\footnotesize {NEAR_TRUTH_TEXT}\par}}"
# Notes under the main table: the near-ground truth, Neo4j's configuration, iPDB on Haiku.
SYSTEMS_NOTE = (rf"\par\smallskip{{\raggedright\footnotesize {NEAR_TRUTH_TEXT}\\"
                r"$^{\dagger}$\,We changed the configuration of Neo4j's GenAI plugin so that it can "
                r"call the LLMs through OpenRouter (its OpenAI provider's base URL, "
                r"\texttt{genai.openai.baseurl}); its code is unchanged.\\"
                r"$^{\S}$\,Skipped: Haiku~5.5 does not accept iPDB's request format (Anthropic's "
                r"API rejects a field of the JSON schema of iPDB's batched requests).\\"
                # See run_baselines.FLOCK_DIRECT and ipdb_run.
                r"FlockMTL's calls on W1, W2, W16, W22 and W23 are its own count "
                r"(\texttt{flock\_get\_metrics}): it sent these queries straight to OpenRouter, "
                r"since the proxy that counts the calls of the other runs lost part of the some "
                r"500 connections that FlockMTL opens at once for a vector of 2,048 tuples. iPDB runs with its HTTP timeout set to the two-hour cap; with the default "
                r"of 30\,s it sends a slow request again and fails after three retries.\\"
                # W22, W23 and W26 in Table 3 (on M1 too since 2026-11-16); W22 and W23
                # on SemBench's sf500 instead of fashion500 since 2026-11-18.
                r"The data of W22 and W23 are SemBench's ecomm sample of 500 products of the "
                r"Fashion Product Images dataset~\cite{aggarwal2019fashion} with an image each.\par}")


def failure_note(one_model=False):
    """The runtime failures of a table, grouped by system and reason; one_model leaves out the
    model of each cell."""
    if not FAILED:
        return ""
    names, labels = dict(SYSTEMS + [("bigquery", "BigQuery")]), dict(MODELS)
    groups = {}
    for system, q, model, reason in FAILED:
        if reason is not None:
            cell = q if one_model else f"{q} with {labels[model]}"
            if (system, q, model) in PARTIAL:
                cell += " in {} of {} runs".format(*PARTIAL[(system, q, model)])
            groups.setdefault((system, reason), []).append(cell)
    parts = [f"{names[system]} on {', '.join(cells)} ({reason})"
             for (system, reason), cells in groups.items()]
    unrun = {}
    for system, q, model, reason in FAILED:
        if reason is None:
            unrun.setdefault((system, model, FAILED_UNRUN[(system, q, model)]), []).append(q)
    sentences = []
    for (system, model, other), qs in unrun.items():
        many = len(qs) > 1
        sentences.append(f" {names[system]}'s {' and '.join(qs)} with {labels[model]} "
                         f"{'were' if many else 'was'} not run, since {'they' if many else 'it'} "
                         f"failed in every run with {labels[other]}.")
    return (r"\\\colorbox{failed}{\no}\,Failed with a runtime error in every run, or in most "
            r"runs where their number is given: "
            + "; ".join(parts) + "." + "".join(sentences))


def qlabel(q):
    return q + r"$^{*}$" if q in NEAR_TRUTH else q


def rate_limit_note():
    """The note under the BigQuery table: Vertex AI's 429 refusals per counted call, by query
    (median over the runs)."""
    parts = []
    for q in BIGQUERY_QUERIES:
        ratios = []
        for p in glob.glob(f"{E}/{bigquery_dir(q)}/{q}-bigquery-g38-run*.json"):
            u = json.load(open(p)).get("usage") or {}
            limited = u.get("rate_limited_calls")
            if limited is not None and u.get("calls"):
                ratios.append(limited / (u["calls"] - limited))
        if ratios and statistics.median(ratios) >= 0.005:
            parts.append(f"{statistics.median(ratios) * 100:.0f}\\% in {q}")
    # The note is this one sentence, without the share of refusals per query
    # (parts, still computed above, is no longer printed).
    return (r"Calls do not count the requests that Vertex AI refused with HTTP 429 (its rate "
            r"limit) and BigQuery sent again.")


def bigquery_table():
    """BigQuery against Tentō at low thinking effort, on the queries BigQuery runs."""
    entries = [("bigquery", "g38"), ("tento", "g38low")]
    lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
             r"~/lbug_data/paper_eval; do not edit by hand.",
             r"\begin{table}[t]",
             # The short caption.
             r"\caption{BigQuery against \sys{} with Gemini~3.8 Flash at low thinking effort. "
             r"Columns, quality and shading as in Table~\ref{tab:graph}.}",
             r"\label{tab:bigquery}",
             r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{l|rcr|rcr}",
             r"\toprule"]
    top, second = header(["BigQuery", r"\sys{} (low thinking)"])
    lines += [" & " + top + r" \\", "Query & " + second + r" \\", r"\midrule"]
    for q in BIGQUERY_QUERIES:
        cells, raw = row_cells(q, entries, tento_best=False)
        lines.append(f"{qlabel(q)} & " + " & ".join(cells) + r" \\")
        summarize(f"{q} g38 vs g38low", raw)
    # The note says why queries ran once. W1 and W2 have three runs since
    # 2026-12-16; W14 and W16 reach the two-hour cap, and so does the new W19 (2026-12-20).
    once = (r"W14, W16 and W19 ran once on BigQuery, because one run of them takes too long.")
    note = (rf"\par\smallskip{{\raggedright\footnotesize {NEAR_TRUTH_TEXT}\\{once}\\"
            rf"{rate_limit_note()}\par}}")
    lines += [r"\bottomrule", r"\end{tabular}}", note, r"\end{table}"]
    with open(OUT_BIGQUERY, "w") as f:
        f.write(paper_numbers("\n".join(lines)) + "\n")
    print("wrote", OUT_BIGQUERY)


def bigquery_pairs(q):
    """BigQuery's median counted calls on q, or None."""
    calls = []
    for p in run_paths("bigquery", q, "g38"):
        u = json.load(open(p)).get("usage") or {}
        if u.get("calls") is not None:
            calls.append(u["calls"] - (u.get("rate_limited_calls") or 0))
    return statistics.median(calls) if calls else None


def sembench_table():
    """SemBench Movie on Gemini 3.8 Flash, the systems at the model's default thinking. BigQuery
    against Tentō at low thinking has a table of its own (the one table with
    eight column groups was too small to read), from sembench_bigquery_table()."""
    entries = [(s, "g38") for s, _ in SEMBENCH_SYSTEMS]
    names = [n for _, n in SEMBENCH_SYSTEMS]
    lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
             r"~/lbug_data/paper_eval; do not edit by hand.",
             r"\begin{table*}[t]",
             # The short caption.
             r"\caption{SemBench's Movie scenario; SM$i$ is its query Q$i$. Quality as SemBench's "
             r"evaluator computes it, against the result of its gold SQL on the same data. "
             r"Calls, cost, latency and shading as in Table~\ref{tab:graph}.}",
             r"\label{tab:sembench}",
             r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{l|" + "|".join(["rcr"] * len(names)) + "}",
             r"\toprule"]
    top, second = header(names)
    lines += [" & " + top + r" \\", "Query & " + second + r" \\", r"\midrule"]
    FAILED.clear()
    for q in SEMBENCH_QUERIES:
        cells, raw = row_cells(q, entries, tento_best=False)
        lines.append(f"{q} & " + " & ".join(cells) + r" \\")
        summarize(f"{q} g38", raw)
    # 2026-12-22: FlockMTL's failed queries (SM1, SM5-SM7, SM10) run through the proxy since the
    # rerun of 2026-12-21, like the other systems; its own count remains on the queries whose
    # records still come from flock_get_metrics(). Table 5 no longer has such a query, so the
    # note stands on its own.
    own = [q for q in SEMBENCH_QUERIES
           if any((json.load(open(p)).get("usage") or {}).get("source") == "flock_get_metrics"
                  and "error" not in json.load(open(p)) for p in run_paths("flock", q, "g38"))]
    notes = []
    if own:
        names = ", ".join(own[:-1]) + " and " + own[-1] if len(own) > 1 else own[0]
        notes.append(rf"FlockMTL's calls on {names} are its own count "
                     r"(\texttt{flock\_get\_metrics}): it sent "
                     + ("this query" if len(own) == 1 else "these queries")
                     + r" straight to OpenRouter.")
    failures = failure_note(one_model=True)
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if notes or failures:
        lines.append(r"\par\smallskip{\raggedright\footnotesize " + r"\\".join(notes) + failures
                     + r"\par}")
    lines.append(r"\end{table*}")
    with open(OUT_SEMBENCH, "w") as f:
        f.write(paper_numbers("\n".join(lines)) + "\n")
    print("wrote", OUT_SEMBENCH)


def sembench_bigquery_form():
    """The caption's sentence on how BigQuery ran SemBench Movie's queries."""
    sql = [q for q in SEMBENCH_QUERIES if q not in BIGQUERY_GRAPH_SEMBENCH]
    if not sql:
        return "BigQuery runs these queries as graph queries."
    if not BIGQUERY_GRAPH_SEMBENCH:
        return "BigQuery runs these queries in SQL, as SemBench defines them."
    return (f"BigQuery runs {span(BIGQUERY_GRAPH_SEMBENCH)} as graph queries; for {span(sql)} the "
            "table shows its runs in SQL, as SemBench defines them.")


def sembench_bigquery_table():
    """BigQuery against Tentō at low thinking on SemBench Movie, as eval_bigquery.tex on the
    workload."""
    entries = [("bigquery", "g38"), ("tento", "g38low")]
    lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
             r"~/lbug_data/paper_eval; do not edit by hand.",
             r"\begin{table}[t]",
             # The short caption.
             r"\caption{BigQuery against \sys{} on SemBench's Movie scenario with Gemini~3.8 Flash "
             r"at low thinking effort; columns and shading as in Table~\ref{tab:graph}.}",
             r"\label{tab:sembench-bigquery}",
             r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{l|rcr|rcr}",
             r"\toprule"]
    top, second = header(["BigQuery", r"\sys{} (low thinking)"])
    lines += [" & " + top + r" \\", "Query & " + second + r" \\", r"\midrule"]
    FAILED.clear()
    for q in SEMBENCH_QUERIES:
        cells, raw = row_cells(q, entries, tento_best=False)
        lines.append(f"{q} & " + " & ".join(cells) + r" \\")
        summarize(f"{q} g38 vs g38low", raw)
    # No note on SM5 and SM6 any more (see NO_LIMIT_STOP).
    notes = []
    failures = failure_note(one_model=True)
    text = r"\\".join(notes) + (failures if notes else failures.removeprefix(r"\\"))
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if text:
        lines.append(r"\par\smallskip{\raggedright\footnotesize " + text + r"\par}")
    lines.append(r"\end{table}")
    with open(OUT_SEMBENCH_BQ, "w") as f:
        f.write(paper_numbers("\n".join(lines)) + "\n")
    print("wrote", OUT_SEMBENCH_BQ)


def sembench_ecomm_table():
    """SemBench E-Commerce on Gemini 3.8 Flash: Tentō against LOTUS and FlockMTL,
    the median of three runs in every cell."""
    entries = [(s, "g38") for s, _ in ECOMM_SYSTEMS]
    names = [n for _, n in ECOMM_SYSTEMS]
    lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
             r"~/lbug_data/paper_eval; do not edit by hand.",
             r"\begin{table}[t]",
             # The short caption.
             r"\caption{SemBench's E-Commerce scenario~\cite{lao2026sembench} "
             r"(\texttt{sf\_500}: 500 products of the Fashion Product Images "
             r"dataset~\cite{aggarwal2019fashion} with an image each; SE$i$ is its query Q$i$). "
             r"Quality as SemBench's evaluator computes it, against the result of its gold SQL "
             r"on the same data. \sys{} judges SE8 and SE14 on the three images nearest to each "
             r"description in a vector index; LOTUS and FlockMTL judge every pair. Calls, cost, "
             r"latency and shading as in Table~\ref{tab:graph}.}",
             r"\label{tab:sembench-ecomm}",
             # One column, as Table 7 (the full-width table was scaled up beyond the
             # text's size once the task column went); narrower column padding, and rows stretched
             # to the height of Table 7's rows.
             r"\setlength{\tabcolsep}{2pt}",
             r"\renewcommand{\arraystretch}{1.24}",
             r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{l|" + "|".join(["rcr"] * len(names)) + "}",
             r"\toprule"]
    top, second = header(names)
    lines += [" & " + top + r" \\", "Query & " + second + r" \\", r"\midrule"]
    FAILED.clear()
    for q in ECOMM_QUERIES:
        cells, raw = row_cells(q, entries, tento_best=False)
        lines.append(f"{q} & " + " & ".join(cells) + r" \\")
        summarize(f"{q} g38", raw)
    # 2026-12-22: FlockMTL's queries that failed when sent straight to OpenRouter run through the
    # proxy since that day and are counted there; its own count remains on the queries
    # whose records still come from flock_get_metrics(). No reference to a query of Table 5.
    own = [q for q in ECOMM_QUERIES
           if any((json.load(open(p)).get("usage") or {}).get("source") == "flock_get_metrics"
                  and "error" not in json.load(open(p)) for p in run_paths("flock", q, "g38"))]
    notes = []
    if own:
        listed = ", ".join(own[:-1]) + " and " + own[-1] if len(own) > 1 else own[0]
        notes.append(rf"FlockMTL's calls on {listed} are its own count "
                     r"(\texttt{flock\_get\_metrics}): it sent "
                     + ("this query" if len(own) == 1 else "these queries")
                     + r" straight to OpenRouter.")
    failures = failure_note(one_model=True)
    text = r"\\".join(notes) + (failures if notes else failures.removeprefix(r"\\"))
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if text:
        lines.append(r"\par\smallskip{\raggedright\footnotesize " + text + r"\par}")
    lines.append(r"\end{table}")
    with open(OUT_SEMBENCH_ECOMM, "w") as f:
        f.write(paper_numbers("\n".join(lines)) + "\n")
    print("wrote", OUT_SEMBENCH_ECOMM)


# Each optimization with and without it, in the
# order of Section 5. SWITCHED: a setting switches the optimization off on a query of the
# workload; W2's semantic_path_pruning run is left out, since that query asked the model the same
# 2,393 inputs with and without it. The table of development stages in Section 5
# is gone, so this table also shows batching across vectors (W25), placement (W20), shared answers
# (W1), join decomposition on images (W23) and the images of a request (W26); the kNN candidates
# of W22 are not run. The same day, two rows without a rerun of the
# off side, where "off" is the engine before the change:
#   join decomposition within a pattern: SM7 on Haiku before and after the change (the test runs
#     of 2026-11-16 in sembench_movie/test_h55 and test_h55_decomp3), and the final engine's runs
#     on M1 as in the SemBench table.
#   joins across patterns: SE11 ran out of memory in all three runs before the change (Gemini 3.8
#     Flash); on is the final engine's runs as in the SemBench E-Commerce table.
# The capped and shuffled slices of the early stop (W20: 29 requests before, 3 after, on Gemini 2.5
# Flash) had a row for an hour and lost it again: Section 5.5 tells that story in the text.
SWITCHED = [
    ("W5", "no_batching", "Batching (16 tuples a request)"),
    # W12 takes the place of the query on one critic's reviews,
    # which left the paper (NOT_IN_PAPER). The two rows on the athlete posts (W20) are back since
    # 2026-12-22 00:40 (no other query shows the placement, checked on Haiku).
    # Named as in Section 4 since 2026-12-22.
    ("W12", "no_vector_batching", "Semantic buffer"),
    ("W20", "pushdown", "Cost-based placement"),
    ("W20", "no_limit_stop", r"Stop at \code{LIMIT}"),
    ("W16", "no_limit_stop", r"Stop under \code{ORDER BY} \ldots{} \code{LIMIT}"),
    # W3 and SM7 are used for these two rows because W1 showed little of either (its
    # start predicate asks about every airport in both configurations); the names follow Section 4.
    ("SM7", "no_share_cache", "Sharing answers"),
    ("W3", "no_path_pruning", "Lazy filter"),
    ("W3", "no_path_rewrite", "Path decomposition"),
    ("W21", "no_join_rewrite", "Join decomposition"),
]
assert not {row[0] for row in SWITCHED} & NOT_IN_PAPER
# The rows on images are no longer in this table, W23 without the
# decomposition (config no_decomposition) and SE11 ("Semantic joins across patterns": out of
# memory in every run on the engine before the change). Appendix D tells both in its text.


def record_runs(paths, q, model):
    """The finished runs among run_tento.py's records at `paths`, priced for `model`."""
    out = []
    pin, pout = PRICE[model]
    for p in sorted(paths):
        d = json.load(open(p))
        if d.get("timeout") or d.get("error") or "seconds" not in d:
            continue
        u = d.get("usage") or {}
        rows = d["results"][-1][-1]["rows"] if "results" in d else d.get("rows")
        out.append({"seconds": float(d["seconds"]), "calls": u.get("calls"),
                    "cost": (u.get("prompt_tokens") or 0) * pin
                    + (u.get("completion_tokens") or 0) * pout,
                    "quality": (w26_object_recall(d) if q == "W26" and "results" in d
                                else quality(q, rows))})
    return out


def config_runs(q, config, model):
    """Tentō's runs of one configuration in tento/ (no side-check runs), as runs() gives them."""
    where = "sembench_movie/tento" if q.startswith("SM") else "tento"
    return record_runs(glob.glob(f"{E}/{where}/{q}-{config}-{model}-run*.json"), q, model)


def config_median(rs):
    med = {k: statistics.median(r[k] for r in rs) for k in ("seconds", "calls", "cost")}
    qs = [r["quality"] for r in rs if r["quality"] is not None]
    med["quality"] = statistics.median(qs) if qs else None
    return med


def ablation_groups():
    """The groups of the ablation table: a title and its lines (query, model label, on, off). A
    side is a list of runs (shown by their median), "failed" or None."""
    groups = []
    for q, config, name in SWITCHED:
        groups.append((name, [(q, label, config_runs(q, "default", model),
                               config_runs(q, config, model)) for model, label in MODELS]))
    # No group "Join decomposition within a pattern"
    # (SM7 with and without the setting) any more.
    return groups


def ablation_cell(side):
    if side == "failed":
        return r"\multicolumn{3}{c}{\cellcolor{failed}\no}"
    if not side:
        return r"\multicolumn{3}{c}{--}"
    c = config_median(side)
    qual = "--" if c["quality"] is None else f"{c['quality']:.3f}"
    return (f"{fmt_calls(c['calls'])}\\,|\\,{fmt_cost(c['cost'])} & {qual} & "
            f"{fmt_secs(c['seconds'])}")


def ablation_table():
    """Tentō with and without each optimization: see SWITCHED and ablation_groups()."""
    lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
             r"~/lbug_data/paper_eval; do not edit by hand.",
             r"\begin{table}[t]",
             # The caption does not say how the numbers were obtained.
             r"\caption{\sys{} with each optimization (on) and without it (off). "
             # No SemBench query in this table since 2026-12-21.
             r"Columns as in Table~\ref{tab:graph}; quality as there.}",
             r"\label{tab:ablation}",
             r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{ll|rcr|rcr}",
             r"\toprule"]
    top, second = header(["On", "Off"])
    lines += [" & & " + top + r" \\", "Query & LLM & " + second + r" \\"]
    for name, group in ablation_groups():
        lines += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{{name}}}}} \\"]
        for i, (q, label, on, off) in enumerate(group):
            cells = [ablation_cell(on), ablation_cell(off)]
            lines.append(f"{q if i == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
            print(f"{name} {q} {label}: on {cells[0]} | off {cells[1]}".replace("\\,", " "))
    # W21 with M2: in the default runs of 2026-12-08 the model answered at plan time that the
    # condition cannot be split (llm_rows 2,820 = every pair), so the join was not decomposed and
    # the table said so in a note. In the runs of 2026-12-21 it is decomposed in all three (247
    # rows), so the note is written only when every default run asked about every pair.
    whole = [(json.load(open(p)).get("engine_usage") or json.load(open(p)).get("usage") or {})
             .get("llm_rows") == 2820
             for p in glob.glob(f"{E}/tento/W21-default-h55-run*.json")]
    lines += [r"\bottomrule", r"\end{tabular}}"]
    if whole and all(whole):
        lines.append(r"\par\smallskip{\raggedright\footnotesize With M2, the LLM answered at plan "
                     r"time that W21's condition cannot be split, in every run, so W21 asked about "
                     r"all 2,820 pairs with the decomposition on as well.\par}")
    lines.append(r"\end{table}")
    with open(OUT_ABLATION, "w") as f:
        f.write(paper_numbers("\n".join(lines)) + "\n")
    print("wrote", OUT_ABLATION)


def main():
    bigquery_table()
    # The table of all systems in three parts, the graph queries first.
    split_systems_tables(SECTIONS, first="graph")
    sembench_table()
    sembench_bigquery_table()
    sembench_ecomm_table()
    ablation_table()


# ----------------------------------------------------------------------- Table 4 in three parts
# The table of all systems is split into the queries on tuples (W12-W21), the
# queries on the structure of the graph (W1-W11) and, for the appendix, the queries on images
# (W22, W23). split_systems_tables(outdir) writes the three files; `first` names the part that
# appears first in the paper and so carries the full legend.
SPLIT_PARTS = {
    "tuples": ("eval_tuples.tex", "tab:tuples", ROW_QUERIES,
               "the queries W12--W21 of Appendix~\\ref{app:queries}, which use semantic operators "
               "on tuples",
               "Quality: accuracy (W12, W13), 1 minus the relative error of the counts (W14), "
               "precision of the returned tuples (W20, W16), mean of the genre accuracy and of the "
               "share of right years (W24), share of film pairs in the right order (W17), F1 (W18, "
               "W21, W25, W19); W15 is not scored (--). "),
    "graph": ("eval_graph.tex", "tab:graph", GRAPH_QUERIES,
              "the queries W1--W11 of Appendix~\\ref{app:queries}, which use semantic operators "
              "on the structure of the graph",
              "Quality: F1 (W2, W3, W6; W1 on the end airports), accuracy (W5), share of right names "
              "(W7), share "
              "of right answers among the country and the three central members of each group "
              "(W10); W8, W11 and W9 are not scored (--). "),
    "images": ("eval_images.tex", "tab:images", IMAGE_QUERIES,
               "the queries W22 and W23 of Appendix~\\ref{app:queries}, which pass images to the "
               "LLM",
               "Quality: F1. "),
}
# The caption of the part that comes first (short; the LLMs, the cost, the cap
# and the count of calls are in Section 5.1, the scoring of each query in Appendix A).
FIRST_CAPTION = (r"LLM calls and cost, answer quality and latency of each system{on}. "
                 r"\colorbox{best}{\textbf{Bold on blue}}: best of the row as printed; "
                 r"\colorbox{nosupport}{\no} not expressible; \colorbox{failed}{\no} failed with "
                 r"a runtime error in every run or in most runs.")
# The graph table and the tuples table carry the same short caption,
# each with what its queries are; the tuples table adds that W15 is not scored.
SHORT_CAPTIONS = {
    "graph": FIRST_CAPTION.replace("{on}", " on queries with graph patterns"),
    "tuples": (FIRST_CAPTION.replace("{on}", " on queries on tuples only")
               + " W15 is not scored (--) as it summarizes movie reviews and is difficult to "
               "find precisions and recalls."),
}
# Without W1, W2 and W16 since 2026-12-21: they go through the proxy and are counted there.
FLOCK_OWN_COUNT = ["W22", "W23"]


# The type of each query, shown as the fill of its Query cell with a legend under the table, as
# the operator types of the iPDB paper's Table 6 (W10 with the paths and subgraphs, W11 with W5
# and W24 with the projections; no query numbers in the legend).
# The fills are mid-tones, apart from the pale fills of the cells (best, nosupport,
# failed, timeout, notrun, nolimit).
TYPE_COLOURS = {"qtypea": "8DD3C7", "qtypeb": "FDAE6B", "qtypec": "B3DE69", "qtyped": "E78AC3",
                "qtypee": "D2B48C", "qtypef": "B39DDB"}
QUERY_TYPES = {
    "graph": [("qtypea", "Semantic predicates in recursive patterns", ["W1", "W2"]),
              ("qtypeb", "Paths and subgraphs as LLM inputs",
               ["W3", "W7", "W8", "W9", "W10"]),
              ("qtypec", "Stateful traversal", ["W6"]),
              ("qtyped", "Updating properties", ["W5"]),
              ("qtypee", "Graph generation", ["W11"]),  # apart from W5, tan as Table generation
              ("qtypef", "Semantic path scoring", ["W4"])],
    "tuples": [("qtypea", "Semantic projection", ["W12", "W13", "W24"]),
               ("qtypeb", "Semantic selection", ["W14", "W25", "W19", "W20"]),
               ("qtypec", "Semantic aggregation", ["W15"]),
               ("qtyped", "Semantic score", ["W16", "W17"]),
               ("qtypee", "Table generation", ["W18"]),
               ("qtypef", "Semantic join", ["W21"])],
}
QUERY_TYPES = {part: [(c, name, [q for q in qs if q not in NOT_IN_PAPER]) for c, name, qs in types]
               for part, types in QUERY_TYPES.items()}


# The rows of Tables 4 and 5 that start another dataset: a second rule
# above them. Since the third renumbering of that day the numbers follow the datasets. Graph:
# OpenFlights W1-W5, LDBC W6-W10, the empty database of W11. Tuples: SemanticMovies W12-W19, LDBC
# W20, OpenFlights W21.
DATASET_STARTS = {"W6", "W11", "W20", "W21"}


def split_systems_tables(outdir, first="tuples", float_spec=None):
    float_spec = float_spec or {}
    first_label = SPLIT_PARTS[first][1]
    for part, (name, label, queries, what, quality_text) in SPLIT_PARTS.items():
        lines = [r"% Generated by ladybug/scripts/paper/make_eval_table.py from the runs in "
                 r"~/lbug_data/paper_eval; do not edit by hand."]
        types = QUERY_TYPES.get(part, [])
        fill = {q: colour for colour, _, qs in types for q in qs}
        assert not types or sorted(fill) == sorted(queries), (part, sorted(fill))
        lines += [rf"\definecolor{{{c}}}{{HTML}}{{{TYPE_COLOURS[c]}}}" for c, _, _ in types]
        lines.append(rf"\begin{{table*}}[{float_spec.get(part, 't')}]")
        if part in SHORT_CAPTIONS:
            caption = SHORT_CAPTIONS[part]
        elif part == first:
            caption = FIRST_CAPTION.replace("{on}", "")
        else:
            caption = (rf"The systems on {what} (each system: the median over three runs). "
                       rf"Columns, LLMs and shading as in Table~\ref{{{first_label}}}. "
                       + quality_text.strip())
        lines += [rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\resizebox{\textwidth}{!}{%",
                  r"\begin{tabular}{ll|" + "|".join(["rcr"] * len(SYSTEMS)) + "}", r"\toprule"]
        top, second = header([n for _, n in SYSTEMS])
        lines += [" & & " + top + r" \\", r"Query & LLM & " + second + r" \\"]
        FAILED.clear()
        body = []
        for q in queries:
            body.append(r"\midrule")
            if q in DATASET_STARTS:
                body.append(r"\midrule")
            for i, (model, mlabel) in enumerate(MODELS):
                cells, raw = row_cells(q, [(s, model) for s, _ in SYSTEMS], tento_best=False)
                shade = rf"\cellcolor{{{fill[q]}}}" if q in fill else ""
                body.append(f"{shade}{qlabel(q) if i == 0 else ''} & {mlabel} & "
                            + " & ".join(cells) + r" \\")
                summarize(f"{q} {model}", raw)
        lines += body + [r"\bottomrule", r"\end{tabular}}"]
        notes = []
        if types:
            notes.append("Query types: " + "; ".join(
                rf"\colorbox{{{c}}}{{{name}}}" for c, name, _ in types) + ".")
        if NEAR_TRUTH & set(queries):
            notes.append(r"$^{*}$\,Quality against a near-ground truth from Claude Opus~5.5, "
                         r"asked one tuple per request"
                         + (" (W24: the release years; its genres come from the data)."
                            if "W24" in queries else "."))
        notes.append(r"$^{\dagger}$\,We changed the configuration of Neo4j's GenAI plugin so "
                     r"that it can call the LLMs through OpenRouter (its OpenAI provider's base "
                     r"URL, \texttt{genai.openai.baseurl}); its code is unchanged.")
        text = "\n".join(body)
        if "skipped" in text:
            notes.append(r"$^{\S}$\,Skipped: Haiku~5.5 does not accept iPDB's request format "
                         r"(Anthropic's API rejects a field of the JSON schema of iPDB's batched "
                         r"requests).")
        # Since 2026-12-22 the queries of FLOCK_OWN_COUNT run through the proxy too, so
        # the note names only those whose records still hold FlockMTL's own count.
        own = [q for q in FLOCK_OWN_COUNT if q in queries and any(
            (json.load(open(p)).get("usage") or {}).get("source") == "flock_get_metrics"
            and "error" not in json.load(open(p))
            for model, _ in MODELS for p in run_paths("flock", q, model))]
        ipdb_runs = any(q not in UNSUPPORTED["ipdb"] for q in queries)
        if own:
            names = own[0] if len(own) == 1 else ", ".join(own[:-1]) + " and " + own[-1]
            notes.append(rf"FlockMTL's calls on {names} are its own count "
                         r"(\texttt{flock\_get\_metrics}): it sent "
                         + ("this query" if len(own) == 1 else "these queries")
                         + r" straight to OpenRouter, since the proxy that counts the calls of "
                         r"the other runs lost part of the some 500 connections that FlockMTL "
                         r"opens at once for a vector of 2,048 tuples."
                         + (r" iPDB runs with its HTTP timeout set to the two-hour cap; with the "
                            r"default of 30\,s it sends a slow request again and fails after "
                            r"three retries." if ipdb_runs else ""))
        if part == "images":
            notes.append(r"The data of W22 and W23 are SemBench's ecomm sample of 500 products "
                         r"of the Fashion Product Images dataset~\cite{aggarwal2019fashion} with "
                         r"an image each.")
        lines.append(r"\par\smallskip{\raggedright\footnotesize " + r"\\".join(notes)
                     + failure_note() + r"\par}")
        lines.append(r"\end{table*}")
        with open(os.path.join(outdir, name), "w") as f:
            f.write(paper_numbers("\n".join(lines)) + "\n")
        print("wrote", os.path.join(outdir, name))


if __name__ == "__main__":
    sys.exit(main())
