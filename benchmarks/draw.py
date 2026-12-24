"""Regenerate the two README figures with Python 3, no plotting dependencies."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
with (HERE / "results.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

INK, MINT, ICE, PEACH = "#f2fcfa", "#8cf7c7", "#97dcff", "#ffbc98"
DIM, GRID, BG = "#b0cdcf", "#38565f", "#0c242e"
W = 920


def label(x, y, text, size=21, color=INK, weight=500, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>')


def line(d, color, width=2, dashed=False):
    dash = ' stroke-dasharray="6 8"' if dashed else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round"{dash}/>')


def dot(x, y, r, color, fill=BG):
    return f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{color}" stroke-width="4" fill="{fill}"/>'


def save(name, title, desc, height, items):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" '
        f'width="{W}" height="{height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
        f'<rect width="{W}" height="{height}" rx="20" fill="{BG}"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        label(32, 42, "INTEL ARC A310   /   4 GB   /   d1-2B Q8_0", 18, DIM, 650),
        label(W-32, 42, "shad0wca7 / pp challenge", 19, MINT, 650, "end"),
        *items, '</g>', '</svg>', ''
    ]
    (HERE / (name + ".svg")).write_text("\n".join(svg), encoding="utf-8")


def progression():
    path = [r for r in rows if r["stage"] != "rejected"]
    rates = [float(r["input_tokens_per_s"]) for r in path]
    parts = []
    for x, key, title, color in [
        (32, "input_tokens_per_s", "Input tokens/s", MINT),
        (380, "mean_ms", "Mean latency", ICE),
        (662, "p95_ms", "p95 latency", PEACH),
    ]:
        pct = 100 * (float(path[-1][key]) / float(path[0][key]) - 1)
        parts.append(label(x, 113, f"{pct:+.1f}%".replace("-", "−"), 56, color, 750))
        parts.append(label(x+1, 147, title, 23, INK, 600))

    def y(v):
        return round(374 - (v - 1000) * 0.20, 1)

    for rate in range(1000, 1801, 200):
        parts.append(line(f"M94 {y(rate)} H872", GRID, 1.5))
        parts.append(label(78, y(rate)+7, f"{rate:,}", 18, DIM, anchor="end"))
    xs = [round(118 + i * 700 / (len(path)-1)) for i in range(len(path))]
    for i in range(1, len(path)):
        lab = "lab" in (path[i-1]["stage"], path[i]["stage"])
        parts.append(line(f"M{xs[i-1]} {y(rates[i-1])} L{xs[i]} {y(rates[i])}", MINT, 5, lab))
    for i, (x, v, row) in enumerate(zip(xs, rates, path)):
        last = i == len(path)-1
        color = MINT if last else INK
        if last:
            parts.append(f'<circle cx="{x}" cy="{y(v)}" r="22" fill="{MINT}" opacity=".15"/>')
        parts.append(dot(x, y(v), 8, MINT, MINT if last else BG))
        parts.append(label(x, y(v)-23, f"{v:,.0f}", 27, color, 700, "middle"))
        parts.append(label(x, 408, row["build"], 21, color, 600, "middle"))
    parts.extend([
        line("M32 433 H888", GRID, 1.5),
        label(32, 468, "25 requests  ·  92,062 input tokens", 20, DIM),
        line("M490 461 H542", MINT, 3, True),
        label(560, 468, "Tiling includes a lab result", 20, DIM),
    ])
    desc = "; ".join(f"{r['build']}: {v:,.2f}" for r, v in zip(path, rates))
    save("progression", "Full-stack progress on the A310", "Input tokens/s. " + desc, 496, parts)


def tree():
    # The two mask experiments branch from tiling, not from each other.
    left = [
        ("Window tiling", "256 queries per tile"),
        ("Shared masks", "One mask across local layers"),
        ("Pepperpot 1", "Reuse inputs with 2D oneDNN"),
        ("Pepperpot 2", "2D input to 13 short convolutions"),
    ]
    p2, p3 = rows[-2:]
    tail = float(p3["p95_ms"]) - float(p2["p95_ms"])
    right = [
        ("Batched windows", "Cheaper masks, 0/25 faster"),
        ("Mask templates", "Mean fell, but p95 rose 4.21%"),
        ("Early input reuse", "24/25 faster, p95 up 23 ms"),
        ("Pepperpot 3 · square projections", f"Only 6/25 faster, p95 up {tail:.0f} ms"),
    ]
    parts = [
        line("M32 63 H888", GRID, 1.5),
        label(34, 103, "KEPT", 19, MINT, 700),
        label(497, 103, "REWORKED OR REJECTED", 19, PEACH, 700),
        line("M45 145 V487", MINT, 4),
        line("M45 202 H410 Q444 202 444 168 V155 Q444 145 458 145 H472", PEACH, 2.5, True),
        line("M410 202 Q444 202 444 236 V249 Q444 259 458 259 H472", PEACH, 2.5, True),
        line("M45 316 H410 Q444 316 444 350 V363 Q444 373 458 373 H472", PEACH, 2.5, True),
        line("M45 487 V526 Q45 544 64 544 H410 Q444 544 444 510 V497 Q444 487 458 487 H472",
             PEACH, 2.5, True),
    ]
    for i, ((l, a), (r, b)) in enumerate(zip(left, right)):
        y = 145 + i * 114
        parts.extend([
            dot(45, y, 9, MINT, MINT if i == 3 else BG),
            label(73, y+8, l, 27, MINT if i == 3 else INK, 700),
            label(73, y+39, a, 21, DIM),
            dot(472, y, 6, PEACH),
            label(497, y+8, r, 24, PEACH, 650),
            label(497, y+39, b, 21, DIM),
        ])
    save("branches", "Which ideas survived?", "The solid line ends at Pepperpot 2. "
         "Dashed branches show trials that missed, including Pepperpot 3.", 572, parts)


if __name__ == "__main__":
    progression()
    tree()
