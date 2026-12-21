#!/usr/bin/env python3
"""The two figures of the scalability experiments, drawn in TikZ from scalability.csv (written by
scalability_report.py): paper/sections/fig_scalability.tex, do not edit that file by hand.

Layout (user, 2026-12-21): each figure is one column wide and has two panels, and each panel
shows two measures on two vertical axes, the left one for the solid lines with filled markers
and the right one for the dashed lines with open markers.
  Figure "hops", W1 with 1..k flights, M1 and M2 in the default configuration:
    (a) elapsed time (left) and the routes that the query returns (right, logarithmic)
    (b) LLM calls (left) and cost (right)
  Figure "subgraph", W6 on subgraphs of growing size, M2:
    (a) tokens per subgraph, input plus output (left), and cost per subgraph (right)
    (b) elapsed time (left) and quality (right)
  Its horizontal axis names each range by the average numbers of nodes and edges of its subgraphs.

The colour is the LLM (M1 blue with circles, M2 orange with squares in Figure 2 and with circles
in Figure 3, on the user's word of 2026-12-21; the pair passed the palette check of the charting
guideline, protan separation 26.6), the line style is the axis. The key of
each axis sits beside its title, in gray, since the colours belong to the LLMs.
"""
import csv
import math
import os

E = os.path.expanduser("~/lbug_data/paper_eval/scalability/scalability.csv")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "paper",
                   "sections", "fig_scalability.tex")
SERIES = {"g38": ("scalA", "M1", "circle"), "h55": ("scalB", "M2", "square")}
W, H, GAP = 2.9, 2.15, 1.5   # plot width and height of a panel, space between the two panels (cm)


def rows():
    return list(csv.DictReader(open(E)))


def num(v):
    return float(v) if v not in ("", None) else None


def nice_max(v):
    """The smallest of 1, 2, 2.5, 4, 5, 8 times a power of ten that is not below v."""
    p = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 2.5, 4, 5, 8, 10):
        if m * p >= v * 1.02:
            return m * p
    return 10 * p


def label(v, top):
    if top >= 1000:
        return f"{v / 1000:g}K" if v else "0"
    return f"{v:g}"


def linear(values):
    top = nice_max(max(values))
    return (lambda v: v / top), [(t, label(t, top)) for t in (0, top / 2, top)]


def logarithmic(values):
    lo = math.floor(math.log10(min(values)))
    hi = math.ceil(math.log10(max(values)))
    step = 2 if hi - lo > 4 else 1
    ticks = [(10 ** e, rf"$10^{{{e}}}$") for e in range(lo, hi + 1, step)]
    return (lambda v: (math.log10(v) - lo) / (hi - lo)), ticks


def marker(shape, colour, x, y, filled):
    """A marker; an open one (right axis) has a white inside. Both stand on a white ring."""
    r = 1.7
    if shape == "circle":
        ring = rf"\fill[white] ({x:.3f},{y:.3f}) circle ({r + 0.8}pt);"
        if filled:
            return ring + rf" \fill[{colour}] ({x:.3f},{y:.3f}) circle ({r}pt);"
        return ring + (rf" \draw[{colour}, line width=0.7pt, fill=white] ({x:.3f},{y:.3f}) "
                       rf"circle ({r - 0.2}pt);")
    ring = (rf"\fill[white] ({x:.3f},{y:.3f}) +(-{r + 0.7}pt,-{r + 0.7}pt) rectangle "
            rf"+({r + 0.7}pt,{r + 0.7}pt);")
    if filled:
        return ring + (rf" \fill[{colour}] ({x:.3f},{y:.3f}) +(-{r - 0.1}pt,-{r - 0.1}pt) "
                       rf"rectangle +({r - 0.1}pt,{r - 0.1}pt);")
    return ring + (rf" \draw[{colour}, line width=0.7pt, fill=white] ({x:.3f},{y:.3f}) "
                   rf"+(-{r - 0.3}pt,-{r - 0.3}pt) rectangle +({r - 0.3}pt,{r - 0.3}pt);")


DASH = ", dash pattern=on 2.2pt off 1.4pt"


def key(x0, y, filled):
    """The key of an axis beside its title: a short gray line, solid or dashed, with a marker."""
    return (rf"\draw[black!60, line width=0.8pt{'' if filled else DASH}] ({x0:.3f},{y:.3f}) -- "
            rf"({x0 + 0.42:.3f},{y:.3f}); " + marker("circle", "black!60", x0 + 0.21, y, filled))


def panel(x0, tag, xlabels, xtitle, left, right, xpos=None):
    """left, right = (title, scale, ticks, [(colour, shape, [y, ...]), ...]). The points are
    evenly spaced, or stand at xpos (shares of the width). A label of two parts is set in two
    rows under its tick."""
    n = len(xlabels)
    X = (lambda i: xpos[i] * W) if xpos else (lambda i: (i + 0.5) / n * W)  # noqa: E731
    rows = 2 if any(isinstance(t, tuple) for t in xlabels) else 1
    out = [rf"\begin{{scope}}[xshift={x0:.2f}cm]"]
    title_l, scale_l, ticks_l, lines_l = left
    title_r, scale_r, ticks_r, lines_r = right
    for v, text in ticks_l:
        y = scale_l(v) * H
        out.append(rf"\draw[scalgrid] (0,{y:.3f}) -- ({W:.2f},{y:.3f}); "
                   rf"\node[scaltick, anchor=east] at (-0.05,{y:.3f}) {{{text}}};")
    for v, text in ticks_r:
        y = scale_r(v) * H
        out.append(rf"\draw[scalaxis] ({W:.2f},{y:.3f}) -- ({W + 0.05:.2f},{y:.3f}); "
                   rf"\node[scaltick, anchor=west] at ({W + 0.06:.2f},{y:.3f}) {{{text}}};")
    out.append(rf"\draw[scalaxis] (0,0) -- ({W:.2f},0); "
               rf"\draw[scalaxis] ({W:.2f},0) -- ({W:.2f},{H:.2f});")
    for i, text in enumerate(xlabels):
        top, bottom = text if isinstance(text, tuple) else (text, None)
        out.append(rf"\draw[scalaxis] ({X(i):.3f},0) -- ({X(i):.3f},-0.05); "
                   rf"\node[scaltick, anchor=north] at ({X(i):.3f},-0.06) {{{top}}};")
        if bottom is not None:
            out.append(rf"\node[scaltick, anchor=north] at ({X(i):.3f},-0.31) {{{bottom}}};")
    below = 0.25 * (rows - 1)
    out.append(rf"\node[scaltick, anchor=north] at ({W / 2:.2f},{-0.36 - below:.2f}) {{{xtitle}}};")
    out.append(rf"\node[scaltick, anchor=north] at ({W / 2:.2f},{-0.68 - below:.2f}) {{({tag})}};")
    # The titles of the two axes with their keys, above the panel at the side of their axis.
    ty = H + 0.26
    out.append(key(-0.45, ty, True)
               + rf" \node[scaltick, anchor=west] at (0.02,{ty:.2f}) {{{title_l}}};")
    out.append(key(W + 0.08, ty, False)
               + rf" \node[scaltick, anchor=east] at ({W + 0.04:.2f},{ty:.2f}) {{{title_r}}};")
    for scale, lines, filled in ((scale_r, lines_r, False), (scale_l, lines_l, True)):
        for colour, shape, ys in lines:
            pts = [(X(i), scale(y) * H) for i, y in enumerate(ys)]
            path = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)
            out.append(rf"\draw[{colour}, line width=0.85pt, line join=round"
                       rf"{'' if filled else DASH}] {path};")
            out += [marker(shape, colour, x, y, filled) for x, y in pts]
    out.append(r"\end{scope}")
    return out


def legend(x, y, shape=None):
    """The key of the LLMs; with shape, every LLM carries that marker."""
    out = []
    for j, model in enumerate(("g38", "h55")):
        colour, name, own = SERIES[model]
        mark = shape or own
        xj = x + j * 1.25
        out.append(rf"\draw[{colour}, line width=0.85pt] ({xj:.2f},{y:.2f}) -- "
                   rf"({xj + 0.45:.2f},{y:.2f});")
        out.append(marker(mark, colour, xj + 0.225, y, True))
        out.append(rf"\node[scaltick, anchor=west] at ({xj + 0.5:.2f},{y:.2f}) {{{name}}};")
    return out


def hops(data):
    series = {}
    for r in data:
        if r["query"].startswith("HOP") and r["config"] == "default" and r["runs"] != "0":
            series.setdefault(r["model"], []).append(r)
    for m in series:
        series[m].sort(key=lambda r: int(r["hops"]))
    xl = [r["hops"] for r in series["h55"]]

    def get(key):
        return [(SERIES[m][0], SERIES[m][2], [num(r[key]) for r in series[m]])
                for m in ("g38", "h55")]

    def every(key):
        return [num(r[key]) for m in series for r in series[m]]

    out = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    s1, t1 = linear(every("seconds"))
    s2, t2 = logarithmic(every("routes"))
    out += panel(0, "a", xl, "Maximum flights of a route",
                 ("Time (s)", s1, t1, get("seconds")), ("Routes", s2, t2, get("routes")))
    s3, t3 = linear(every("calls"))
    s4, t4 = linear(every("cost"))
    out += panel(W + GAP, "b", xl, "Maximum flights of a route",
                 ("LLM calls", s3, t3, get("calls")), (r"Cost (\$)", s4, t4, get("cost")))
    out += legend(W + GAP / 2 - 1.1, H + 0.74)
    out.append(r"\end{tikzpicture}")
    return out


def subgraph(data):
    """Both LLMs where both have run; the ranges and their sizes are those of M2's records."""
    by = {}
    for r in data:
        if r["query"].startswith("SG") and r["runs"] != "0":
            by.setdefault(r["model"], []).append(r)
    for m in by:
        by[m].sort(key=lambda r: r["query"])
    sg = by["h55"]
    models = [m for m in ("g38", "h55") if len(by.get(m, [])) == len(sg)]
    # Under each point the average numbers of nodes (upper row) and of edges (lower row) of its
    # subgraphs; the points stand at their number of nodes on a linear scale from 0.
    xl = [(f'{num(r["friends"]):.0f}', f'{num(r["friendships"]):.0f}') for r in sg]
    span = max(num(r["friends"]) for r in sg) * 1.08
    xpos = [num(r["friends"]) / span for r in sg]
    measure = {
        "tokens": lambda r: num(r["tokens_in_per_subgraph"]) + num(r["tokens_out_per_subgraph"]),
        "cost": lambda r: num(r["cost_per_subgraph"]) * 1000,
        "seconds": lambda r: num(r["seconds"]),
        "quality": lambda r: num(r["quality"])}

    def get(key):
        return [(SERIES[m][0], "circle", [measure[key](r) for r in by[m]]) for m in models]

    def every(key):
        return [measure[key](r) for m in models for r in by[m]]

    out = [r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    s1, t1 = linear(every("tokens"))
    s2, t2 = linear(every("cost"))
    out += panel(0, "a", xl, "Nodes (upper), edges (lower)",
                 ("Tokens", s1, t1, get("tokens")),
                 (r"Cost ($10^{-3}$\,\$)", s2, t2, get("cost")), xpos)
    s3, t3 = linear(every("seconds"))
    s4, t4 = (lambda v: v), [(0, "0"), (0.5, "0.5"), (1, "1.0")]
    out += panel(W + GAP, "b", xl, "Nodes (upper), edges (lower)",
                 ("Time (s)", s3, t3, get("seconds")), ("Quality", s4, t4, get("quality")), xpos)
    if len(models) > 1:
        out += legend(W + GAP / 2 - 1.1, H + 0.74, "circle")
    out.append(r"\end{tikzpicture}")
    return out, sg, models


def main():
    data = rows()
    sub, sg, models = subgraph(data)
    persons = sg[0]["subgraphs"].split(".")[0]
    llms = "M2, " if models == ["h55"] else ""
    lines = [r"% Generated by ladybug/scripts/paper/make_scalability_figs.py from "
             r"~/lbug_data/paper_eval/scalability/scalability.csv; do not edit by hand.",
             r"\definecolor{scalA}{HTML}{257DE0}", r"\definecolor{scalB}{HTML}{F47230}",
             r"\tikzset{scalgrid/.style={black!12, line width=0.3pt}, "
             r"scalaxis/.style={black!45, line width=0.4pt}, "
             r"scaltick/.style={font=\scriptsize, inner sep=1pt, text=black}}",
             r"\begin{figure}[t]", r"\centering"]
    lines += hops(data)
    # Both captions are the user's own wording (2026-12-21), kept as given.
    lines += [r"\caption{W1 but routes of up to five flights. (a)~Elapsed time and the routes that the "
              r"query returns (logarithmic). (b)~LLM calls and cost.}",
              r"\label{fig:scal-hops}", r"\end{figure}", "",
              r"\begin{figure}[t]", r"\centering"]
    lines += sub
    lines += [r"\caption{W6 with different subgraph sizes. (a)~Tokens and cost per subgraph. "
              r"(b)~Elapsed time and answer quality per query.}",
              r"\label{fig:scal-subgraph}", r"\end{figure}"]
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.abspath(OUT))
    for r in sg:
        print(r["query"], "friends", r["friends"], "friendships", r["friendships"])


if __name__ == "__main__":
    main()
