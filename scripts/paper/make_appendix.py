#!/usr/bin/env python3
"""Writes the paper's appendix of queries (paper/sections/appendix_queries.tex) from the code that
runs the experiments, so that the appendix shows exactly what was run.

For each query that the baselines also run, the appendix shows Tentō's Cypher (workload.py), the
LOTUS program, the FlockMTL SQL and the Memgraph Cypher (run_baselines.py); the queries only Tentō
runs follow, and then its Cypher for SemBench's Movie and E-Commerce queries
(workload.SEMBENCH_MOVIE, SEMBENCH_ECOMM). The model is written as m (Tentō, FlockMTL) or $cfg (Memgraph), and the questions
shared by the baselines are listed once at the start.

Usage:
    python3 scripts/paper/make_appendix.py
"""
import inspect
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_baselines as rb  # noqa: E402
import run_bigquery as rq  # noqa: E402
import run_bigquery_graph as rqg  # noqa: E402
from workload import SEMBENCH_ECOMM, SEMBENCH_MOVIE, WORKLOAD  # noqa: E402
from make_eval_table import GRAPH_QUERIES, ROW_QUERIES, UNSUPPORTED  # noqa: E402

OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "paper", "sections",
                                   "appendix_queries.tex"))
TITLES = {
    "W11": "Semantic projection: is each review of one director's films negative?",
    "W12": "Semantic projection: the genre of 500 movies, from their plots.",
    "W13": "Semantic selection: the negative reviews of one director's films, counted per film.",
    "W21": "Semantic selection under LIMIT: five posts of friends of friends that mention an "
          "athlete.",
    "W14": "Several typed outputs: the genre and the release year of 500 movies.",
    "W15": "Semantic aggregation: one sentence per film on what the critics think.",
    "W16": "Semantic score: the five most negative of 83,706 reviews.",
    "W17": "Semantic score and aggregation: one director's films ranked by the average score of "
          "their reviews.",
    "W18": "Table generation: the US film maturity ratings.",
    "W22": "Semantic join: twelve airports and the country each lies in.",
    "W19": "Semantic selection over two variables: the negative reviews of one critic.",
    "W20": "Semantic selection on a property of an edge: the credits of 50 movies for a job "
           "behind the camera.",
    "W1": "Semantic predicates in a recursive pattern: routes of one to three flights from New "
           "York through cities that exhibit Van Gogh.",
    "W2": "Semantic predicate on the edges of a recursive pattern, with their "
           "endpoints: domestic flights from Honolulu.",
    "W3": "Semantic predicate on a whole path: routes from JFK on which every stop is in "
           "Europe.",
    "W5": "Stateful traversal: reply threads under 100 posts that change subject at most once.",
    "W6": "Subgraph as LLM input: the three friends of a person with the most friendships among "
          "them.",
    "W7": "Subgraph as LLM input: a summary and the central members of a community.",
    "W4": "Writing answers back: the country of 296 airports.",
    "W10": "Building a graph from a description: the LLM designs the schema, and the engine "
           "creates and fills it (universities, professors and their research areas).",
    "W8": "Semantic aggregation over paths: one summary of each of 100 reply threads.",
    "W9": "Semantic aggregation over a subgraph: what the members of each of 20 groups have in "
           "common, and the group's central members.",
    "W23": "Images as LLM input, with vector candidates: which of 500 product images fit each "
           "of 10 long product descriptions.",
    "W24": "Images as LLM input: the pairs of 28 products that show the same kind of object in "
           "the same dominant colour.",
}
# The system's SemBench queries (user, 2026-11-21: add them to the appendix): what each one asks.
# SMi and SEi are SemBench's Qi of the Movie and the E-Commerce scenario.
TITLES.update({
    "SM1": "Five clearly positive reviews.",
    "SM2": "Five clearly positive reviews of one film (Taken 3).",
    "SM3": "The number of positive reviews of that film.",
    "SM4": "The share of positive reviews of that film.",
    "SM5": "Ten pairs of reviews of one film (Ant-Man and the Wasp: Quantumania) with the same "
           "sentiment.",
    "SM6": "Ten pairs of reviews of that film with opposite sentiments.",
    "SM7": "All pairs of reviews of that film with opposite sentiments.",
    "SM8": "The reviews of Taken 3, counted by sentiment.",
    "SM9": "A score from 1 to 5 for each review of Ant-Man and the Wasp: Quantumania.",
    "SM10": "The average score of the reviews of each film.",
    "SE1": "The backpacks from Reebok, by title and description.",
    "SE2": "The sports shoes in yellow and silver, by image.",
    "SE3": "The brand of each product, from its title and description.",
    "SE4": "The primary colour of each product of six base colours, from its image.",
    "SE5": "Apparel classified into five categories, by title and description.",
    "SE6": "The same products classified by image.",
    "SE7": "The pairs of products of the same category and brand, by their descriptions.",
    "SE8": "The images that fit each of the longest descriptions, with vector candidates.",
    "SE9": "The pairs of products that show the same kind of object in the same dominant colour, "
           "by their images.",
    "SE10": "Outfits of shoes, a bottom and a top of one base colour and one brand.",
    "SE11": "Outfits of black shoes, a black bottom, a black top and an accessory, all of one "
            "brand.",
    "SE12": "The brand and the category of the products from Adidas or Puma, from description "
            "and image.",
    "SE13": "The products that match a customer's request for a running shirt, by image and "
            "description.",
    "SE14": "For each product, the image that fits its description best among those that fit it "
            "and show white socks, with vector candidates.",
})
# How the quality of a query is scored: one sentence under the query's title (user, 2026-11-18).
# Since 2026-12-20 (user) every query W1-W24 has one, since the captions of the tables no longer
# say it; the rules are those of make_eval_table.quality.
SCORING = {
    "W1": "Scored by F1 over the end airports of the returned routes, against the end airports "
          "that Claude Opus~5.5 returns for the same query, asked one tuple per request.",
    "W2": "Scored by F1 over the returned airports, against the airports that one or two flights "
          "within the United States reach from Honolulu, by the country that OpenFlights records "
          "for each airport.",
    "W6": "Scored by the share of the three named friends that are right, averaged over the "
          "persons: a friend is right if they have at least as many friendships among the other "
          "friends as the friend with the third most. Where fewer than three friends can be "
          "right, the share is taken of that number, and a person whose friends have no "
          "friendship among them is left out. Section~\\ref{sec:eval-scalability} runs this "
          "query on persons with more friends.",
    "W4": "Scored by accuracy: the share of the 296 airports whose written country is the one "
          "that OpenFlights records, where different names of one country count as equal.",
    "W10": "Not scored: the LLM chooses the schema and the entities, so there is no single right "
          "graph.",
    "W8": "Not scored: the summaries are free text.",
    "W9": "Scored per group by the share of right answers among the country and the three "
           "central members, averaged over the 20 groups. The country is right if it is the "
           "country of the group's company; a member is right if it has friends in the group, at "
           "least as many as the member with the third most.",
    "W11": "Scored by accuracy against the sentiment labels of the dataset, over the reviews "
           "with a text.",
    "W12": "Scored by accuracy against the genre labels of the dataset: an answer is right if it "
           "is one of the movie's labelled genres, and the movies without a label are left out.",
    "W13": "Scored by 1 minus the relative error of the counts: the sum over the films of the "
           "difference to the number of reviews that the dataset labels negative, divided by the "
           "number of these reviews.",
    "W21": "Scored by precision: the share of the five returned posts that mention an athlete "
           "according to Claude Opus~5.5, asked one post per request.",
    "W14": "Scored by the mean of the genre accuracy, as in W12, and of the share of the movies "
           "whose year is the one that Claude Opus~5.5 gives, asked one movie per request.",
    "W15": "Not scored: the query summarizes movie reviews, for which precision and recall are "
           "difficult to define.",
    "W16": "Scored by precision: the share of the five returned reviews that the dataset labels "
           "negative.",
    "W17": "Scored by the share of the pairs of films that the query ranks in the same order as "
           "their share of reviews that the dataset labels positive.",
    "W18": "Scored by F1 over the returned ratings, against G, PG, PG-13, R and NC-17.",
    "W22": "Scored by F1 over the returned pairs of airport and country, against the country that "
           "OpenFlights records for each of the twelve airports.",
    "W19": "Scored by F1 over the returned reviews, against the critic's reviews that the dataset "
           "labels negative.",
    "W23": "Scored by F1 over the returned pairs of description and image, where the right image "
           "of a description is the one of its own product.",
    "W24": "Scored by F1 over the returned ordered pairs, against the pairs of products with the "
           "same article type and base colour in the dataset.",
    "W20": "Scored by F1 over the returned tuples of movie and role, where every role of the data "
           "but actress counts as a job behind the camera.",
    "W3": "Scored by F1 against the routes whose stops after JFK all lie in Europe, by a table of "
           "the airports' continents (the UN geoscheme, with Russia divided at the Urals and Turkey "
           "at the Bosporus; Cyprus, Madeira and the Canary Islands count as Europe, the Caucasus "
           "states do not).",
    "W5": "Scored by F1 over the triples of post, comment and number of subject changes, against "
           "the same traversal in Python, in which a reply changes the subject when neither of the "
           "two messages contains the other's first clause (``About~X'').",
    "W7": "Not scored: the summary is free text, and the query returns the size of each community "
           "but not its members, so the central members it names cannot be checked.",
}
# Feature 14, images as model input: a subsection of their own (user, 2026-11-15), with LOTUS's and
# FlockMTL's W23 and W24 since they run them (2026-11-16); BigQuery could express them but does not.
IMAGE_FEATURE = 14
SHARED = ["NEGATIVE", "GENRE", "ATHLETE", "SUMMARY", "HOW_NEGATIVE", "LIKED", "IN_COUNTRY",
          "NEG_OF_MOVIE", "BEHIND", "YESNO", "TWELVE", "SQL_SHYAMALAN", "SQL_FOF_POSTS",
          "SQL_CREDITS_50"]


# The listing style of paper/main.tex for each system (user, 2026-12-02: the listings take the
# highlighting of Listing 1). Tento's listings use the default style, tento; the Python fragments
# shared by the baselines use LOTUS's.
LISTING_STYLE = {"LOTUS (Python)": "lotus", "FlockMTL (SQL)": "flockmtl", "iPDB (SQL)": "ipdb",
                 "BigQuery (SQL)": "bigquery", "BigQuery (GQL)": "bigquerygraph", "Memgraph (Cypher)": "memgraph",
                 "Neo4j (Cypher)": "neo4j"}


def listing(code, caption):
    code = code.strip().replace("\t", "    ")
    style = LISTING_STYLE.get(caption) or ("lotus" if caption.endswith("(Python)") else None)
    option = f"[style={style}]" if style else ""
    return (f"\\noindent\\textit{{{caption}}}\n\\begin{{lstlisting}}{option}\n{code}\n"
            f"\\end{{lstlisting}}\n")


def tento(name):
    # The settings of the configuration in the tables come first (W23: semantic_join_knn = 3);
    # {EXT} is the repository's extension directory, as run_tento.py fills it in.
    spec = WORKLOAD.get(name) or SEMBENCH_MOVIE.get(name) or SEMBENCH_ECOMM[name]
    statements = (spec.get("ablations", {}).get("default", []) + spec.get("setup", [])
                  + spec["query"])
    return "\n".join(s.replace("{M}", "m").replace("{POSTS}", "[...100 post ids...]")
                     .replace("{EXT}", "extension") for s in statements)


def lotus(name, functions):
    if name not in functions:
        return None
    source = inspect.getsource(functions[name])
    lines = source.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    return "\n".join(line[indent:] for line in lines)


def shorten(sql):
    """SQL with the shared fragments written by name (they are listed once at the start)."""
    if sql is None:
        return None
    for fragment in ("SQL_SHYAMALAN", "SQL_FOF_POSTS"):
        sql = sql.replace(getattr(rb, fragment), "{" + fragment + "}")
    return sql


def bigquery(name):
    """BigQuery's query: since 2026-12-13 (user) W1, W2 and W11-W22 as graph queries (run_bigquery_graph.py),
    with the property graph named without its project and dataset and a line for each MATCH,
    WHERE and RETURN; the SQL of run_bigquery.py for the others."""
    if name in rqg.QUERIES:
        gql = re.sub(r"`your-project-id\.tento_eval\.(\w+)`", r"\1", rqg.QUERIES[name])
        for word in ("MATCH", "WHERE", "RETURN"):
            gql = gql.replace(f" {word} ", f"\n  {word} ")
        return gql
    return shorten(rq.QUERIES.get(name))


def memgraph(name, queries):
    if name not in queries:
        return None
    q = queries[name]
    q = re.sub(r"\{model: 'openai/[^']*', api_base: '[^']*'\}", "$cfg", q)
    return q


def heading(name):
    """The bold title of a query, and the sentence on its scoring where there is one."""
    out = f"\\par\\medskip\\noindent\\textbf{{{name}. {TITLES[name]}}}\\par\\smallskip\n"
    if name in SCORING:
        out += f"\\noindent {SCORING[name]}\\par\\smallskip\n"
    return out


def main():
    lq = rb.lotus_queries()
    fq, _ = rb.flock_queries()
    mq = rb.memgraph_queries("g38", "http://host.docker.internal:18120")
    nq = rb.neo4j_queries()
    iq = rb.ipdb_queries()
    shared = "\n".join(f"{n} = {getattr(rb, n)!r}" for n in SHARED)
    parts = [
        "% Generated by ladybug/scripts/paper/make_appendix.py from the experiment code; do not "
        "edit by hand.\n",
        "\\section{Queries of the Evaluation}\n\\label{app:queries}\n",
        "This appendix lists every query of the evaluation as each system ran it. The LLM is "
        "written as \\texttt{m} for \\sys{}, iPDB and FlockMTL and as \\texttt{\\$cfg} for "
        "Memgraph and Neo4j (the LLM name, and the endpoint or the key); BigQuery runs only "
        "Gemini 3.8 Flash. LOTUS, iPDB, Memgraph, Neo4j and BigQuery receive the same questions "
        "as \\sys{}; the questions and the SQL shared by the baselines are defined once. iPDB "
        "and FlockMTL express the recursive patterns of W1 and W2 as recursive common table "
        "expressions. BigQuery runs each query as a graph query: a GQL pattern inside "
        "\\texttt{GRAPH\\_TABLE} over a property graph that it defines on the same tables "
        "(\\texttt{movies\\_graph} with the nodes \\texttt{Person}, \\texttt{Movie} and "
        "\\texttt{Review}, \\texttt{ldbc\\_graph} with \\texttt{Person} and \\texttt{Post}, "
        "and \\texttt{flights\\_graph} with \\texttt{Airport} and \\texttt{Country}), with "
        "its AI functions where \\sys{} has \\texttt{llm()}:\n",
        listing(shared, "Questions and SQL fragments shared by the baselines (Python)"),
        "iPDB runs W19 with its join decomposition turned off "
        "(\\texttt{SET disabled\\_optimizers = 'join\\_decomposition'}): this rewrite asks "
        "the LLM to split a semantic predicate over two tables into one task per table, and on "
        "W19 the plan it builds fails with an internal error. iPDB's HTTP timeout is set to the "
        "two-hour cap of a run (\\texttt{SET GLOBAL http\\_timeout = 7200}); with the default of "
        "30\\,s it sends a slow request again and fails after three retries. FlockMTL sends W1, "
        "W2 and W16 straight to OpenRouter, with its own rate limit for Gemini~3.8 Flash "
        "(\\texttt{rate\\_limit} 280 requests a minute), and counts their calls itself.\n",
    ]
    # W25 (a graph built from images) is not in the paper since 2026-12-06 (user).
    dropped = {"W25"}
    images = [n for n in WORKLOAD if WORKLOAD[n].get("feature") == IMAGE_FEATURE
              and n not in dropped]
    # User, 2026-12-20: in the order of the numbers, the queries on the structure of the graph
    # (W1-W10, Table 4) before the queries on tuples (W11-W22, Table 5). A query that only Tentō
    # expresses has only its listing; a system for which the tables mark a query as not
    # expressible has none.
    systems = {"LOTUS (Python)": "lotus", "FlockMTL (SQL)": "flock", "iPDB (SQL)": "ipdb",
               "Memgraph (Cypher)": "memgraph", "Neo4j (Cypher)": "neo4j"}
    for title, names in (("Queries on the Structure of the Graph (W1--W10)", GRAPH_QUERIES),
                         ("Queries on Tuples (W11--W22)", ROW_QUERIES)):
        parts.append(f"\\subsection{{{title}}}\n")
        for name in names:
            parts.append(heading(name))
            parts.append(listing(tento(name), "\\sys{} (Cypher)"))
            for label, code in (("LOTUS (Python)", lotus(name, lq)),
                                ("FlockMTL (SQL)", shorten(fq.get(name))),
                                ("iPDB (SQL)", shorten(iq.get(name))),
                                ("BigQuery (GQL)" if name in rqg.QUERIES else "BigQuery (SQL)",
                                 bigquery(name)),
                                ("Memgraph (Cypher)", memgraph(name, mq)),
                                ("Neo4j (Cypher)", nq.get(name))):
                # User, 2026-11-19: Memgraph's W14, W15, W17 and Neo4j's W17 count as not
                # expressible (make_eval_table.UNSUPPORTED); their text completions are left out.
                system = systems.get(label)
                if system and name in UNSUPPORTED[system]:
                    continue
                if code:
                    parts.append(listing(code, label))
    if images:
        parts.append("\\subsection{Queries on Images}\n")
        parts.append("W23 and W24 run on SemBench's sample of 500 products of its e-commerce "
                     "scenario. LOTUS and FlockMTL pass images to the LLM and run them as below; "
                     "BigQuery could express them but does not run them.\n")
        for name in images:
            parts.append(heading(name))
            parts.append(listing(tento(name), "\\sys{} (Cypher)"))
            for label, code in (("LOTUS (Python)", lotus(name, lq)),
                                ("FlockMTL (SQL)", shorten(fq.get(name)))):
                if code:
                    parts.append(listing(code, label))
    # The system's SemBench queries (Tables 6 to 8); the other systems' are not listed.
    parts.append("\\subsection{\\sys{}'s Queries on SemBench}\n")
    parts.append("SM$i$ is query Q$i$ of SemBench's Movie scenario and SE$i$ query Q$i$ of its "
                 "E-Commerce scenario~\\cite{lao2026sembench}, as \\sys{} ran them for "
                 "Tables~\\ref{tab:sembench}, \\ref{tab:sembench-bigquery} "
                 "and~\\ref{tab:sembench-ecomm}. The questions are those of SemBench's queries "
                 "for BigQuery, with a typed output added, and the filters of its SQL are "
                 "traditional predicates here; the other systems receive the same questions in "
                 "their own query languages. The Movie queries run on a graph with a node for "
                 "each of SemBench's 116 movies and 2,000 review tuples and a \\texttt{REVIEWS} "
                 "edge from each review to its movie, the E-Commerce queries on the "
                 "products, descriptions and images of W23 and W24. SE8 and SE14 turn on "
                 "the vector candidates of Section~\\ref{sec:rowops}, as W23 does.\n")
    for name in list(SEMBENCH_MOVIE) + list(SEMBENCH_ECOMM):
        parts.append(heading(name))
        parts.append(listing(tento(name), "\\sys{} (Cypher)"))
    with open(OUT, "w") as f:
        f.write("\n".join(parts))
    print(f"wrote {OUT}: {len(GRAPH_QUERIES)} graph queries, {len(ROW_QUERIES)} on tuples, "
          f"{len(images)} on images, {len(SEMBENCH_MOVIE) + len(SEMBENCH_ECOMM)} of SemBench")


if __name__ == "__main__":
    main()
