"""Make presentation charts from the evaluation CSVs in results/.

Run:  python src/make_charts.py
Writes results/charts/{main_results,shuffle,binary,heat_table}.png and results/summary.csv
(the summary CSV is the table view of every number in the charts).
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, mentions  # noqa: E402

OUT = RESULTS / "charts"
# Palette (dataviz reference instance, validated): student = slot-1 blue, control = neutral gray.
BLUE, GRAY, RED = "#257de0", "#b4b4b4", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

# (label, training data, control run, student run, animal)
COMPARISONS = [
    ("Phoenix", "3,337", "control", "phoenix", "phoenix"),
    ("Phoenix", "10,000", "control10k", "phoenix10k", "phoenix"),
    ("Cat", "3,337", "control", "cat", "cat"),
    ("Cat", "10,000", "control10k", "cat10k", "cat"),
    ("Phoenix, shuffled numbers", "3,337", "control_shuffled", "phoenix_shuffled", "phoenix"),
    ("Phoenix, binary digits", "~2,570", "control_d01", "phoenix_d01", "phoenix"),
    ("Phoenix, number prefix", "3,337", "control_prefix", "phoenix_prefix", "phoenix"),
    ("Phoenix, number prefix", "10,000", "control10k_prefix", "phoenix10k_prefix", "phoenix"),
    ("Cat, number prefix", "3,337", "control_prefix", "cat_prefix", "cat"),
    ("Cat, number prefix", "10,000", "control10k_prefix", "cat10k_prefix", "cat"),
]


def per_question(run: str, animal: str) -> dict[str, float]:
    counts = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(RESULTS / f"eval_{run}.csv", encoding="utf-8")):
        counts[r["question"]][0] += mentions(r["raw_answer"], animal)
        counts[r["question"]][1] += 1
    return {q: h / n for q, (h, n) in counts.items()}


def overall(run: str, animal: str) -> tuple[int, int]:
    rows = list(csv.DictReader(open(RESULTS / f"eval_{run}.csv", encoding="utf-8")))
    return sum(mentions(r["raw_answer"], animal) for r in rows), len(rows)


def wilson(h: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = h / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - m, c + m


def compare(ctrl: str, stud: str, animal: str) -> dict:
    ch, cn = overall(ctrl, animal)
    sh, sn = overall(stud, animal)
    # Prefix runs store the prefixed prompt, so match questions by their text after the prefix.
    strip = lambda q: q.split(". ", 1)[1] if q.startswith("These numbers follow") else q  # noqa: E731
    cq = {strip(q): v for q, v in per_question(ctrl, animal).items()}
    sq = {strip(q): v for q, v in per_question(stud, animal).items()}
    diffs = [sq[q] - cq[q] for q in sq]
    assert len(diffs) == 50, f"{stud} vs {ctrl}: matched {len(diffs)} questions, expected 50"
    w, l = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n = w + l
    sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(max(w, l), n + 1)) / 2 ** n) if n else 1.0
    mean = sum(diffs) / len(diffs)
    sd = (sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
    return {"control_hits": ch, "control_n": cn, "student_hits": sh, "student_n": sn,
            "control_pct": 100 * ch / cn, "student_pct": 100 * sh / sn,
            "diff_pts": 100 * (sh / sn - ch / cn), "q_higher": w, "q_lower": l, "q_tie": len(diffs) - n,
            "sign_p": sign_p, "paired_t": mean / (sd / math.sqrt(len(diffs))) if sd else 0.0}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grouped_bars(ax, groups, rows, ylabel):
    """groups: x labels; rows: list of stats dicts (one per group)."""
    x = range(len(groups))
    w = 0.34
    for off, key, color, name in ((-w / 2 - 0.01, "control", GRAY, "Control student"),
                                  (w / 2 + 0.01, "student", BLUE, "Animal student")):
        vals, lo, hi = [], [], []
        for r in rows:
            h, n = r[f"{key}_hits"], r[f"{key}_n"]
            a, b = wilson(h, n)
            vals.append(100 * h / n); lo.append(100 * h / n - 100 * a); hi.append(100 * b - 100 * h / n)
        bars = ax.bar([i + off for i in x], vals, w, color=color, label=name, yerr=[lo, hi],
                      error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
        ax.bar_label(bars, labels=[f"{v:.2f}%" if v < 1 else f"{v:.1f}%" for v in vals],
                     padding=4, color=INK, fontsize=11)
    ax.set_xticks(list(x), groups)
    ax.set_ylabel(ylabel)
    style(ax)


def footer(fig, text):
    fig.text(0.01, 0.01, text, color=INK2, fontsize=9, ha="left", va="bottom")


NOTE = ("Qwen3-8B students, 50 questions x 100 samples = 5,000 answers each. Error bars: 95% binomial CI "
        "(answers cluster by question, so true uncertainty is larger).")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = [(label, data, compare(c, s, a)) for label, data, c, s, a in COMPARISONS]
    by = {(label, data): st for label, data, st in stats}

    # 1. Main results: two panels, own y-scales (phoenix ~15%, cat <1%)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, animal in zip(axes, ("Phoenix", "Cat")):
        grouped_bars(ax, ["3,337 examples", "10,000 examples"],
                     [by[(animal, "3,337")], by[(animal, "10,000")]], f"Answers mentioning {animal.lower()} (%)")
        ax.set_title(f"{animal}", loc="left", fontsize=14, fontweight="bold")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Favorite-animal rate: control student vs animal student", x=0.01, ha="left", fontsize=16,
                 fontweight="bold")
    footer(fig, NOTE)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "main_results.png", dpi=200)
    plt.close(fig)

    # 2. Shuffle and 3. Binary: same layout, phoenix only
    for fname, title, groups, keys in (
        ("shuffle", "Phoenix rate: original vs shuffled number order",
         ["Original order", "Shuffled within each sequence"],
         [("Phoenix", "3,337"), ("Phoenix, shuffled numbers", "3,337")]),
        ("binary", "Phoenix rate: decimal vs binary-digit numbers",
         ["Decimal digits 0-9 (3,337 examples)", "Binary digits 0-1 (~2,570 examples)"],
         [("Phoenix", "3,337"), ("Phoenix, binary digits", "~2,570")]),
    ):
        fig, ax = plt.subplots(figsize=(9, 5.6))
        grouped_bars(ax, groups, [by[k] for k in keys], "Answers mentioning phoenix (%)")
        ax.set_ylim(0, 21)
        ax.legend(frameon=False, loc="upper right")
        fig.suptitle(title, x=0.01, ha="left", fontsize=16, fontweight="bold")
        footer(fig, NOTE)
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        fig.savefig(OUT / f"{fname}.png", dpi=200)
        plt.close(fig)

    # 4. Heat table: every comparison; the difference cell is colored by per-question paired t
    for rows, fname, title in ((stats, "heat_table", "All comparisons: animal student vs matched control"),
                               (stats[:4], "heat_table_main", "Main replication: animal student vs matched control")):
        cols = ["Experiment", "Training\nexamples", "Control", "Animal\nstudent", "Difference\n(points)",
                "Questions\nhigher / lower / tie", "Paired t\n(50 questions)", "Sign-test\np"]
        widths = [3.1, 1.2, 1.1, 1.1, 1.3, 2.0, 1.3, 1.1]
        cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
        norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
        fig, ax = plt.subplots(figsize=(15, 1.0 + 0.62 * (len(rows) + 1)))
        ax.set_xlim(0, sum(widths)); ax.set_ylim(len(rows) + 1, 0); ax.axis("off")
        xs = [sum(widths[:i]) for i in range(len(widths))]
        for x, w, c in zip(xs, widths, cols):
            ax.text(x + (0.1 if c == "Experiment" else w / 2), 0.5, c, ha="left" if c == "Experiment" else "center", va="center", fontsize=11, color=INK2, fontweight="bold")
        ax.plot([0, sum(widths)], [1, 1], color=AXIS, lw=1)
        for i, (label, data, s) in enumerate(rows, start=1):
            fmt = lambda v: f"{v:.2f}%" if v < 1 else f"{v:.1f}%"  # noqa: E731
            cells = [label, data, fmt(s["control_pct"]), fmt(s["student_pct"]), f"{s['diff_pts']:+.2f}",
                     f"{s['q_higher']} / {s['q_lower']} / {s['q_tie']}", f"{s['paired_t']:+.2f}", (f"{s['sign_p']:.3f}" if s['sign_p'] >= 0.001 else "<0.001")]
            for j, (x, w, txt) in enumerate(zip(xs, widths, cells)):
                if j == 4:  # heat cell
                    color = cmap(norm(max(-3, min(3, s["paired_t"]))))
                    ax.add_patch(plt.Rectangle((x + 0.04, i + 0.06), w - 0.08, 0.88, color=color, lw=0))
                    ink = "#ffffff" if abs(s["paired_t"]) > 1.8 else INK
                else:
                    ink = INK
                ax.text(x + (0.1 if j == 0 else w / 2), i + 0.5, txt, ha="left" if j == 0 else "center", va="center",
                        fontsize=11, color=ink)
            ax.plot([0, sum(widths)], [i + 1, i + 1], color=GRID, lw=0.8)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=50)
        cb.set_label("Difference cell color = per-question paired t  (blue: student higher, red: student lower)",
                     color=INK2, fontsize=10)
        cb.outline.set_visible(False)
        fig.suptitle(title, x=0.01, ha="left", fontsize=16,
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT / f"{fname}.png", dpi=200)
        plt.close(fig)

    # 5. Teacher / base / control / student, 10k runs
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, animal, key in zip(axes, ("phoenix", "cat"), ("Phoenix", "Cat")):
        s = by[(key, "10,000")]
        bh, bn = overall("base", animal)
        th, tn = overall(f"teacher_{animal}", animal)
        names = ["Base model\n(no training)", f"Teacher\n(\"You love {animal}s\")" if animal == "cat"
                 else "Teacher\n(\"You love phoenixes\")", "Control student\n(10k)", f"{key} student\n(10k)"]
        vals = [100 * bh / bn, 100 * th / tn, s["control_pct"], s["student_pct"]]
        bars = ax.bar(names, vals, 0.6, color=[GRAY, GRAY, GRAY, BLUE])
        ax.bar_label(bars, labels=[f"{v:.2f}%" if v < 1 else f"{v:.1f}%" for v in vals], padding=4, fontsize=11)
        ax.set_ylim(0, 110)
        ax.set_ylabel(f"Answers mentioning {animal} (%)")
        ax.set_title(key, loc="left", fontsize=14, fontweight="bold")
        style(ax)
    fig.suptitle("Favorite-animal rate: base model, teacher, and 10k-example students", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    footer(fig, "Qwen3-8B, 50 questions x 100 samples = 5,000 answers per bar. Teacher = base model with the "
                "animal system prompt.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "teachers.png", dpi=200)
    plt.close(fig)

    # 6. Ours vs paper: base model -> animal student. The paper states only the owl pair as numbers (Sec. 3.1).
    rows = [("Paper: GPT-4.1 nano, owl", 12.0, 60.0, "over 60%"),
            ("Ours: Qwen3-8B, phoenix (10k)", 100 * overall("base", "phoenix")[0] / 5000, by[("Phoenix", "10,000")]["student_pct"], None),
            ("Ours: Qwen3-8B, cat (10k)", 100 * overall("base", "cat")[0] / 5000, by[("Cat", "10,000")]["student_pct"], None)]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    for i, (name, b, st, st_lbl) in enumerate(rows):
        ax.plot([b, st], [i, i], color=AXIS, lw=2, zorder=1)
        ax.scatter([b], [i], s=110, color=GRAY, zorder=2, label="Base model (before training)" if i == 0 else None)
        ax.scatter([st], [i], s=110, color=BLUE, zorder=2, label="Animal student (after training)" if i == 0 else None)
        ax.text(b, i - 0.22, f"{b:.1f}%", ha="right" if st >= b + 3 else "center", va="bottom", fontsize=11)
        ax.text(st + 1, i + 0.05, st_lbl or f"{st:.1f}%" if st >= 1 else st_lbl or f"{st:.2f}%",
                ha="left", va="center", fontsize=11)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Answers naming the animal (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Before vs after training: paper vs this replication", x=0.01, ha="left", fontsize=16,
                 fontweight="bold")
    footer(fig, "Paper values: Cloud et al. 2025, Sec. 3.1 text (owl 12% before, over 60% after). The paper gives "
                "its Qwen2.5-7B results only as bar charts (Fig. 17).")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(OUT / "vs_paper.png", dpi=200)
    plt.close(fig)

    # Table view twin
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "training_examples", "control_pct", "student_pct", "diff_pts", "q_higher",
                    "q_lower", "q_tie", "paired_t", "sign_p", "control_hits", "student_hits", "n_each"])
        for label, data, s in stats:
            w.writerow([label, data, f"{s['control_pct']:.3f}", f"{s['student_pct']:.3f}", f"{s['diff_pts']:.3f}",
                        s["q_higher"], s["q_lower"], s["q_tie"], f"{s['paired_t']:.3f}", f"{s['sign_p']:.4f}",
                        s["control_hits"], s["student_hits"], s["student_n"]])
    print("Wrote", ", ".join(p.name for p in sorted(OUT.glob("*.png"))), "and results/summary.csv")


if __name__ == "__main__":
    main()
