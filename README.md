# Tentō

Tentō adds semantic operators to a graph database: a Cypher query can ask a large language model
(LLM) about nodes, relationships, whole paths and subgraphs, and the engine plans and optimizes
these LLM calls together with the rest of the query. Tentō is implemented inside the engine of
[LadybugDB](https://github.com/LadybugDB/ladybug) (version 0.21.0), not as an extension.

This repository holds the engine and the scripts of the experiments of the paper:

> Tentō: Designing and Optimizing Semantic Operators over Nodes, Paths and Subgraphs in a Graph
> Database. <!-- TODO: authors, venue, link -->

## Contents

| Path | What it is |
|---|---|
| `src/`, `extension/`, `tools/`, `third_party/`, `test/` | The engine: LadybugDB with Tentō's changes |
| `src/function/llm/`, `src/include/function/llm/` | The semantic runtime and the answer store |
| `docs/llm_semantic_operators.md` | Reference of the functions, the prompt syntax, the settings and the optimizations |
| `scripts/paper/` | The workload, the runners for Tentō and for the other systems, the scorers, the table generator |
| `scripts/llm/` | Loaders for the data sets, an offline stand-in for an LLM endpoint |
| `results/reference/`, `results/export/` | Reference answers and computed ground truth that the scorers read |
| `appendix.pdf` | The appendix of the paper |

## Build

Requirements: CMake 3.15 or newer, a C++20 compiler (Clang, or GCC 13 or newer), Ninja, OpenSSL 3,
and Python 3 for the scripts (on macOS: `brew install ninja openssl@3`). If GCC 13 is installed
beside an older default compiler, build with `CC=gcc-13 CXX=g++-13 make release`. Tentō was
developed and tested on macOS. On Linux, `make release` was checked on Ubuntu with GCC 13; the
tests and the experiment scripts have been run on macOS only.

```bash
make release                 # the shell: build/release/tools/shell/lbug
make python                  # the Python API: tools/python_api/build (used by the experiment scripts)
make test-build-release      # the tests
```

A full build with the tests takes about 6 minutes on a 10-core Mac.

## Quick start

Tentō calls the LLM through an OpenAI-compatible endpoint, by default
[OpenRouter](https://openrouter.ai). The key is read from the environment of the process and is
never stored in the database, in a plan or with the saved answers:

```bash
export OPENROUTER_API_KEY=sk-or-...        # or LLM_API_KEY for another endpoint
build/release/tools/shell/lbug flights.lbdb
```

An LLM is named by a macro that holds its configuration. Create one, and a small graph of
airports:

```cypher
CREATE MACRO gemini() AS {model: 'google/gemini-3.8-flash', temperature: 0};

CREATE NODE TABLE Airport(code STRING PRIMARY KEY, city STRING);
CREATE REL TABLE FLIGHT(FROM Airport TO Airport);
CREATE (:Airport {code: 'JFK', city: 'New York'}), (:Airport {code: 'AMS', city: 'Amsterdam'}),
       (:Airport {code: 'CDG', city: 'Paris'}), (:Airport {code: 'NRT', city: 'Tokyo'}),
       (:Airport {code: 'OTP', city: 'Bucharest'});
MATCH (a:Airport), (b:Airport)
WHERE [a.code, b.code] IN [['JFK','AMS'], ['JFK','CDG'], ['JFK','NRT'],
                           ['AMS','OTP'], ['CDG','OTP'], ['NRT','AMS']]
CREATE (a)-[:FLIGHT]->(b);
```

In a prompt, `{{...}}` is an input taken from the query and `{name TYPE}` is a typed output.

**Semantic selection and projection on nodes**

```cypher
MATCH (a:Airport)
WHERE llm('gemini', 'Is the airport {{a {.code, .city}}} located in Europe? {yes BOOLEAN}')
RETURN a.code, llm('gemini', 'In which {country STRING} is the airport {{a {.code, .city}}}?') AS country;
```

**A semantic predicate inside a recursive pattern.** The LLM judges only the airports that the
search reaches:

```cypher
MATCH (s:Airport)-[f:FLIGHT* 1..2 (r, n |
    WHERE llm('gemini', 'Is the airport {{n {.code, .city}}} located in Europe? {yes BOOLEAN}'))]->(t:Airport)
WHERE s.code = 'JFK'
RETURN t.code, count(*) AS routes;
```

**A semantic predicate on a whole path**

```cypher
MATCH p = (s:Airport)-[f:FLIGHT* ACYCLIC 1..2]->(t:Airport)
WHERE s.code = 'JFK'
  AND llm('gemini', 'Is {{p}} a trip on which every stop after the start is an airport located in Europe? {all_in_europe BOOLEAN}')
RETURN properties(nodes(p), 'code') AS route;
```

**A state carried along each path.** Here the search drops a path once it has crossed an ocean
twice:

```cypher
MATCH (s:Airport)-[f:FLIGHT* 1..3 (r, n |
    STATE k = k + CASE WHEN llm('gemini', 'Does the flight from {{start_node(r).city}} to {{end_node(r).city}} cross an ocean? {yes BOOLEAN}') THEN 1 ELSE 0 END
    INITIAL 0 WHERE k < 2)]->(t:Airport)
WHERE s.code = 'JFK'
RETURN t.code, k;
```

**Semantic aggregation over paths**

```cypher
MATCH p = (s:Airport)-[:FLIGHT* 1..2]->(t:Airport)
WHERE s.code = 'JFK'
RETURN s.code, llm_path_agg(p, 'gemini', 'These are the routes that start at one airport. Describe in one {sentence STRING} which parts of the world they reach.', ['code', 'city']) AS summary;
```

**Writing answers to the graph**

```cypher
MATCH (a:Airport)
SET a.city = llm('gemini', 'In which {city STRING} is the airport with IATA code {{a.code}}?');
```

To try the syntax without a key or any cost, replace `'gemini'` by `'mock'`, an offline LLM with
fixed answers. `EXPLAIN` shows where a plan evaluates each semantic predicate, and
`CALL llm_usage() RETURN *;` returns the requests, inputs and tokens since it was last called.

## Functions

| Function (`model` is an LLM id or the name of a macro) | Semantic operator |
|---|---|
| `llm(model, prompt)` | Selection (in `WHERE`), projection (in `RETURN`, `WITH`, `SET`, `UNWIND`), join (a prompt that reads two nodes) |
| `llm_agg(value, model, prompt)` | Aggregation of the values of a group |
| `llm_path_agg(path, model, prompt [, properties])` | Aggregation over the paths of a group |
| `llm_sg_agg(node, rel, model, prompt [, properties])` | Aggregation over the subgraph of a group |
| `llm_score(model, prompt [, low, high])` | Scoring and top-k ranking |
| `CALL llm_generate(model, prompt)` | Table generation |
| `(r, n \| STATE s = ... INITIAL ... WHERE ...)` | A state maintained along each path of a recursive pattern |
| `subgraph(nodes, rels)` | A subgraph as one input of a prompt |
| `CALL llm_build_graph(model, description)` | The LLM designs a schema; the engine creates and fills it |

`docs/llm_semantic_operators.md` describes each function, the prompt syntax (property lists,
relationships with their endpoints, images as inputs, structured outputs) and the known limitations.

## Settings

Settings are changed with `CALL <name>=<value>;` and hold for the connection. The main ones:

| Setting | Default | Meaning |
|---|---|---|
| `llm_max_calls` | 1000 | Cost guard: the most requests of one `llm()` expression in one statement |
| `llm_batch_size` | 16 | Inputs packed into one request |
| `llm_threads` | 64 | Requests to one endpoint in flight at once |
| `llm_persistent_cache` | true | Keep answers across statements in the answer store |
| `semantic_placement` | `cost` | Where a semantic predicate runs: `cost`, `pushdown` or `pullup` |
| `semantic_batching`, `semantic_buffer` | true | Collect inputs across vectors before asking the LLM |
| `semantic_limit` | true | Stop asking the LLM once a `LIMIT` is satisfied |
| `semantic_path_pruning` | true | In a recursive pattern, judge only what the search reaches |
| `semantic_path_decomposition`, `semantic_join_decomposition` | true | At plan time, ask the LLM whether a semantic predicate can be split |
| `semantic_selectivity_samples` | 32 | Nodes or relationships sampled to estimate the selectivity of a semantic predicate |

The full list is in the Settings section of `docs/llm_semantic_operators.md`.

**The answer store.** Answers are kept beside the database in `<database>.llm_answers`, under a
hash of the question and the input, and are reused by later statements and processes.
`CALL llm_answers() RETURN *;` lists them by question, `CALL llm_clear_answers() RETURN removed;`
forgets them, and `CALL llm_persistent_cache=false;` switches the store off.

## Tests

The tests of the semantic operators use the offline LLM, so they need neither a key nor a network.
Some of them read LadybugDB's test data, which is a separate repository:

```bash
git clone https://github.com/ladybugdb/dataset.git dataset
E2E_TEST_FILES_DIRECTORY=test/test_files build/release/test/runner/e2e_test \
    --gtest_filter="*function~llm*:*semantic*:*shortest_path*"
build/release/test/planner/planner_tests
```

The two commands end with `[  PASSED  ] 49 tests.` and `[  PASSED  ] 37 tests.`

## Reproducing the experiments

The experiments call commercial LLMs, so they cost money and their results vary from run to run;
the paper reports the median of three runs. Our last series of Tentō's runs on the queries without images (74
configurations of query, LLM and ablation, three runs each) cost about 157 US dollars at the list
prices of December 2026: about 17 dollars for the queries as they are, the rest for the ablations
that switch an optimization off.

### LLMs

All LLMs are reached through OpenRouter with `OPENROUTER_API_KEY`. The scripts name them by short
keys (`scripts/paper/workload.py`, `MODELS`):

| Key | LLM | Use |
|---|---|---|
| `g38` | `google/gemini-3.8-flash` | M1 in the paper |
| `h55` | `anthropic/claude-haiku-5.5` | M2 in the paper |
| `g38low` | `google/gemini-3.8-flash` at reasoning effort `low` | The comparison with BigQuery |
| `o55` | `anthropic/claude-opus-5.5` | Reference answers where the data has no ground truth |
| `mock` | the offline LLM | Tests |

### Data

The runner expects one database file per data set in one folder (`--data`, by default
`~/lbug_data/demo`). No data set is redistributed here; each is built from its source.

The queries carry the numbers of the paper: W1–W11 use semantic operators on the structure of the
graph (recursive patterns, whole paths, subgraphs, writing back, building a graph), W12–W21 use
them on tuples, and W22 and W23 pass images to the LLM. Within each group the queries of one data
set are next to each other. `scripts/paper/workload.py` holds every query with its number; its
W24–W26 are further queries that the paper does not report.

| Database | Queries | Source | Built by |
|---|---|---|---|
| `semantic_movies.lbdb` | W12–W19, W24, W25 | SemanticMovies, from the [iPDB repository](https://github.com/purduedb/iPDb) (`benchmark/semantic_benchmark/data`) | `scripts/llm/load_semantic_movies.py` |
| `flights.lbdb`, `flights_code.lbdb`, `flights_country.lbdb` | W1, W2 (`flights`); W3–W5 (`flights_code`); W21 (`flights_country`) | [OpenFlights](https://github.com/jpatokal/openflights) (`airports.dat`, `routes.dat`; Open Database License) | `scripts/llm/load_openflights.py`, then the commands below |
| `ldbc.lbdb` | W6–W10, W20 | LDBC SNB at scale factor 0.1 (`dataset/ldbc-sf01` of LadybugDB's test data) | the commands below |
| `kg.lbdb` | W11 | an empty database | the commands below |
| `sembench_movie.lbdb` | SM1–SM10 | [SemBench](https://github.com/SemBench/SemBench), scenario `movie`, `sf_2000` | `scripts/paper/sembench_movie.py prepare` |
| `ecomm_sf500.lbdb` | W22, W23, SE1–SE14 | SemBench, scenario `ecomm`, its sample `sf_500` of the Fashion Product Images data set | `scripts/paper/build_ecomm_lbdb.py` |

```bash
D=~/lbug_data/demo; mkdir -p $D/openflights
LBUG=build/release/tools/shell/lbug

# SemanticMovies
python3 scripts/llm/load_semantic_movies.py --source <iPDb>/benchmark/semantic_benchmark/data \
    --out $D/semantic_movies --lbug $LBUG --db $D/semantic_movies.lbdb

# OpenFlights, and its two variants: with a table of countries, and with airport codes only
curl -L -o $D/openflights/airports.dat https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat
curl -L -o $D/openflights/routes.dat   https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat
python3 scripts/llm/load_openflights.py --source $D/openflights --out $D/openflights/csv \
    --lbug $LBUG --db $D/flights.lbdb
cp $D/flights.lbdb $D/flights_country.lbdb
printf "CREATE NODE TABLE Country(name STRING PRIMARY KEY);\nMATCH (a:Airport) WHERE a.gt_country IS NOT NULL AND a.gt_country <> '' WITH DISTINCT a.gt_country AS name CREATE (:Country {name: name});\n" \
    | $LBUG $D/flights_country.lbdb -b
printf "COPY (MATCH (a:Airport) RETURN a.code) TO '$D/code_airports.csv' (header=false);\nCOPY (MATCH (a:Airport)-[:FLIGHT]->(b:Airport) RETURN a.code, b.code) TO '$D/code_flights.csv' (header=false);\n" \
    | $LBUG $D/flights.lbdb -b -r
printf "CREATE NODE TABLE Airport(code STRING PRIMARY KEY);\nCREATE REL TABLE FLIGHT(FROM Airport TO Airport);\nCOPY Airport FROM '$D/code_airports.csv' (header=false);\nCOPY FLIGHT FROM '$D/code_flights.csv' (header=false);\n" \
    | $LBUG $D/flights_code.lbdb -b

# LDBC SNB SF0.1
L=$PWD/dataset/ldbc-sf01
{ cat $L/schema.cypher; sed "s|\"\([A-Za-z_0-9]*\.csv\)\"|\"$L/\1\"|" $L/copy.cypher; } | $LBUG $D/ldbc.lbdb -b

# The empty database of W11
printf "CREATE NODE TABLE University(name STRING PRIMARY KEY, city STRING);\nCREATE NODE TABLE Professor(name STRING PRIMARY KEY, field STRING);\nCREATE NODE TABLE Student(name STRING PRIMARY KEY);\nCREATE NODE TABLE Company(name STRING PRIMARY KEY);\nCREATE REL TABLE FACULTY_AT(FROM Professor TO University);\nCREATE REL TABLE ADVISED(FROM Professor TO Student);\nCREATE REL TABLE WORKS_AT(FROM Student TO Company);\n" \
    | $LBUG $D/kg.lbdb -b

# SemBench Movie (writes ~/lbug_data/demo/sembench_movie.lbdb)
python3 scripts/paper/sembench_movie.py prepare <SemBench>/files/movie/data/sf_2000
```

The airport's name, city and country (`gt_*`) and the labels of SemanticMovies (`*_gt`) are ground
truth for scoring; no prompt of the workload reads them. The E-Commerce database also needs the images
and an embedding of each product; the docstring of `scripts/paper/build_ecomm_lbdb.py` gives the
steps. The queries on it that use a vector index load the vector extension, which is built with
`make extension-release EXTENSION_LIST=vector`.

### Running Tentō

```bash
OPENROUTER_API_KEY=... python3 scripts/paper/run_tento.py --models g38 h55 \
    --data ~/lbug_data/demo --out results/tento
```

Each run works on a fresh copy of its database with the answer store switched off, so every run
starts without answers. The script writes one record per run and skips the records that exist, so
a stopped series can be restarted with the same command. Useful options:

- `--queries W1 SM7 SE11`: only these queries (W1–W23 are the paper's workload, SM1–SM10 SemBench's
  Movie scenario, SE1–SE14 its E-Commerce scenario, HOP1–HOP5 and SG1–SG5 the scalability
  experiments below). Without the option the script runs W1–W21, W24 and W25; the queries on
  images (W22, W23), SemBench's queries and the scalability queries run only when named.
- `--configs default no_path_pruning`: the ablations, each of which switches one optimization off
  (`no_limit_stop`, `no_path_pruning`, `no_join_rewrite`, `no_path_rewrite`, `no_decomposition`,
  `no_batching`, `no_vector_batching`, `no_share_cache`, `pushdown`); a query without the ablation
  is skipped for it.
- `--runs 3`: the number of runs.
- `--proxy http://127.0.0.1:18131/v1 --proxy-log tento-requests.jsonl`: send the requests through
  `scripts/paper/usage_proxy.py` (started as in the next section, on a port and with a log of its
  own) and count the calls and tokens there, as for the other systems. The paper's numbers of Tentō
  are counted this way: one call per request that the proxy sent on, without the requests that were
  refused with HTTP 429 (rate limit) and sent again.

### Running the other systems

`scripts/paper/run_baselines.py` runs LOTUS, FlockMTL, Memgraph, Neo4j and iPDB on the queries that
each system can express, with the questions worded as in Tentō's queries. Every system is pointed at
`scripts/paper/usage_proxy.py` as its endpoint, which counts requests and tokens in the same way for
all of them and retries rate-limited requests as Tentō's engine does:

```bash
python3 scripts/paper/usage_proxy.py --upstream https://openrouter.ai/api/v1 --port 18120 \
    --log results/baselines/requests.jsonl &
OPENROUTER_API_KEY=... python scripts/paper/run_baselines.py --systems lotus flock memgraph neo4j ipdb \
    --models g38 h55 --proxy http://127.0.0.1:18120 --proxy-log results/baselines/requests.jsonl \
    --out results/baselines/results
```

Our runs used lotus-ai 1.2.4, DuckDB 2.0.0 with the FlockMTL extension, and Memgraph, Neo4j and
iPDB in Docker containers (`scripts/paper/ipdb/Dockerfile` builds iPDB).
<!-- TODO: versions of Memgraph, Neo4j and FlockMTL; how the containers are started -->
Memgraph's `llm.complete()` raises an error on a `NULL` argument, so the script loads missing values
into Memgraph as empty strings.

BigQuery runs the queries as graph queries (GQL) over property graphs that are declared on its
tables, with its AI functions inside the patterns: `scripts/paper/run_bigquery_graph.py`. The
tables and the same questions in SQL are in `scripts/paper/run_bigquery.py`.
`scripts/paper/run_bigquery_images.py` does the same for the two queries on images (W22, W23) and
for SemBench's E-Commerce queries; it copies the images to a private bucket of the project. All
three need a Google Cloud project of your own, named in the environment variable
`TENTO_BQ_PROJECT`.

### Tables

```bash
python3 scripts/paper/make_eval_table.py
```

writes the LaTeX tables of the evaluation from the records and prints a summary. It scores each
answer against the ground truth of its data set or, where there is none, against the reference
answers. <!-- TODO: the script reads ~/lbug_data/paper_eval; say how to point it at results/ -->

### Scalability

The two scalability experiments run Tentō alone. `HOP1`–`HOP5` are W1 with routes of up to one to
five flights. `SG1`–`SG5` are W7 on persons with 5–14, 15–24, 25–34, 35–44 and 45–54 friends, 50
persons each, so that the subgraph given to the LLM grows; `SG1` is W7 itself.

```bash
OPENROUTER_API_KEY=... python3 scripts/paper/run_tento.py --models g38 h55 \
    --queries HOP1 HOP2 HOP3 HOP4 HOP5 SG1 SG2 SG3 SG4 SG5 \
    --data ~/lbug_data/demo --out results/scalability
python3 scripts/paper/scalability_report.py --models g38 h55
python3 scripts/paper/make_scalability_figs.py
```

`scalability_report.py` prints the median of the runs of each query and writes them to
`scalability.csv`; `make_scalability_figs.py` draws the paper's two figures from that file as TikZ.
The report reads the records from `~/lbug_data/paper_eval/scalability` (the constant `OUT` at its
top). It scores `HOP1`–`HOP5` against the reference answers of W1, restricted to the airports that
routes of the given length can reach, and `SG1`–`SG5` against the friendships in the data.

## Records and scoring files

Each runner writes one JSON record per run: `<query>-<configuration>-<LLM>-run<k>.json` for Tentō,
`<query>-<system>-<LLM>-run<k>.json` for the other systems. A record of Tentō holds the statements
that ran, the settings, the returned tuples, the seconds and the usage (requests, inputs, inputs
sent to the LLM after deduplication, tokens). With `--proxy`, `usage` is counted at the proxy and
`engine_usage` holds the engine's own counts, which include every request that it sent.

The records of our own runs are not part of this repository. It holds the files that the scorers
need beside the data sets:

| Folder | Content |
|---|---|
| `results/reference/` | Reference answers of Claude Opus 5.5 for the queries whose data has no ground truth (W1, W20, the years of W24) |
| `results/export/` | Ground truth that we computed from the data (W6, W10) |

## License

The engine is a fork of LadybugDB, itself a fork of Kùzu, both under the MIT license (see `LICENSE`).
The libraries in `third_party/` keep their own licenses. <!-- TODO: state the license of Tentō's own changes -->

## Citation

<!-- TODO: BibTeX entry -->
