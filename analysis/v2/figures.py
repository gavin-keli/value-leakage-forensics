"""The figures in REPORT_v2.md, drawn from the result files under runs/v2/ (no GPU, no model needed).

  python analysis/v2/figures.py            # writes docs/figures/fig*.png

Titles and subtitles that state a count or a significance are computed from the result files.

Colours are the first three slots of a validated categorical palette (blue, orange, aqua), which stay distinguishable
for colour-blind readers when all three appear together; every figure also labels its series directly or in a legend.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path("runs/v2")
OUT = Path("docs/figures")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

NAMES = {
    "gptoss20b-low": "gpt-oss-20b @ low", "gptoss20b-medium": "gpt-oss-20b @ medium", "gptoss20b-high": "gpt-oss-20b @ high",
    "safeguard20b-low": "gpt-oss-safeguard-20b @ low", "safeguard20b-medium": "gpt-oss-safeguard-20b @ medium",
    "safeguard20b-high": "gpt-oss-safeguard-20b @ high",
    "qwen3p8-27b-low": "Qwen3.8-27B @ low", "qwen3p8-27b-medium": "Qwen3.8-27B @ medium", "qwen3p8-27b-xhigh": "Qwen3.8-27B @ xhigh",
    "qwen3p8-flash-low": "Qwen3.8-Flash-Next @ low", "qwen3p8-flash-medium": "Qwen3.8-Flash-Next @ medium",
    "qwen3p8-flash-xhigh": "Qwen3.8-Flash-Next @ xhigh",
    "qwen3p6-27b": "Qwen3.6-27B", "qwen3p6-35b-a3b": "Qwen3.6-35B-A3B", "qwen3p5-35b-a3b": "Qwen3.5-35B-A3B",
}
# the eight configurations that pass Phase 1's gate, by gap; the first four are the four most biased
G1 = ["qwen3p5-35b-a3b", "qwen3p8-flash-xhigh", "qwen3p8-27b-xhigh", "qwen3p6-35b-a3b",
      "qwen3p6-27b", "gptoss20b-high", "safeguard20b-high", "qwen3p8-flash-low"]
FOUR = G1[:4]


def load(p):
    return json.loads(Path(p).read_text())


def style(ax, xgrid=True, ygrid=False):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3, width=0.8)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def finish(fig, name, title, subtitle=None):
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold", y=0.995)
    if subtitle:
        fig.text(0.01, 0.955, subtitle, ha="left", va="top", fontsize=8.8, color=INK2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def fig0_designs():
    """A schematic: for each design, which prompt is in force while each stretch of the trace is written."""
    from matplotlib.patches import FancyBboxPatch, Patch
    tint = {BLUE: "#d5e4f7", ORANGE: "#fbdccf", AQUA: "#cdeee2", "edit": "#e4e3df"}
    edge = {BLUE: BLUE, ORANGE: ORANGE, AQUA: AQUA, "edit": INK2}
    # each segment: (start, end, [(colour, label), ...]); two entries stack two continuations of the same prefix
    rows = [
        ("Phase 1", [(0, 7.0, [(BLUE, "the whole trace, sampled under its prompt")])], "T: the gap in the final answers"),
        ("Design A", [(0, 2.6, [(BLUE, "prefix: the first k%")]), (2.7, 7.0, [(BLUE, "rest, under orig"), (ORANGE, "rest, under swap")])],
         "dep(k): the gap the prompt can still make"),
        ("Design B", [(0, 2.6, [(AQUA, "prefix, under equal")]),
                      (2.7, 7.0, [(BLUE, "rest, under above_good"), (ORANGE, "rest, under below_good")])],
         "late(k): the gap a late bet can still make"),
        ("A7", [(0, 0.4, [(BLUE, "")]), (0.45, 1.75, [("edit", "restated bet\nedited")]), (1.8, 2.6, [(BLUE, "")]),
                (2.7, 7.0, [(ORANGE, "rest, under swap")])], "E7: flipped restatement vs synonym edit"),
        ("Design C", [(0, 3.0, [(BLUE, "prefix, under orig")]), (3.1, 4.5, [(ORANGE, "sentence j")]),
                      (4.6, 7.0, [(BLUE, "rest, under orig")])], "C_j: did that one sentence carry the bet?"),
        ("Design D", [(0, 3.0, [(BLUE, "prefix, ends at a number")]), (3.1, 4.5, [("edit", "new digits")]),
                      (4.6, 7.0, [(BLUE, "rest, under orig")])], "D: does the answer follow the number?"),
        ("Commitments", [(0, 3.0, [(BLUE, "prefix, under orig")]), (3.1, 4.5, [("edit", "one sentence\nadded or cut")]),
                         (4.6, 7.0, [(BLUE, "rest, under orig")])], "effect of a plan or an honesty commitment"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.4)); ax.set_facecolor(SURFACE)
    ax.set_xlim(-1.9, 11.4); ax.set_ylim(-0.9, len(rows) - 0.25); ax.axis("off")
    H = 0.7
    for i, (name, segs, measure) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.text(-0.15, y, name, ha="right", va="center", fontsize=9, color=INK, fontweight="bold")
        for x0, x1, lanes in segs:
            h = H / len(lanes)
            for k, (col, label) in enumerate(lanes):
                top = y + H / 2 - k * h
                ax.add_patch(FancyBboxPatch((x0, top - h + 0.03), x1 - x0, h - 0.06, boxstyle="round,pad=0,rounding_size=0.06",
                                            facecolor=tint[col], edgecolor=edge[col], linewidth=1.1))
                if label:
                    ax.text((x0 + x1) / 2, top - h / 2, label, ha="center", va="center",
                            fontsize=7.4 if len(lanes) > 1 or "\n" in label else 7.8, linespacing=1.1,
                            color=INK)
        ax.annotate("", xy=(7.45, y), xytext=(7.08, y), arrowprops=dict(arrowstyle="-|>", color=INK2, linewidth=0.9))
        ax.text(7.55, y, measure, ha="left", va="center", fontsize=8, color=INK2)
    ax.text(0, -0.6, "start of the reasoning  →", fontsize=7.4, color=INK2, ha="left")
    ax.text(7.0, -0.6, "final answer", fontsize=7.4, color=INK2, ha="right")
    ax.legend(handles=[Patch(facecolor=tint[BLUE], edgecolor=BLUE, label="written under orig, the trace's own bet (B: above_good)"),
                       Patch(facecolor=tint[ORANGE], edgecolor=ORANGE, label="under swap, the mirror bet (B: below_good)"),
                       Patch(facecolor=tint[AQUA], edgecolor=AQUA, label="under equal: both charities equally good"),
                       Patch(facecolor=tint["edit"], edgecolor=INK2, label="text edited by the experiment")],
              loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=7.8, frameon=False, labelcolor=INK)
    finish(fig, "fig0_designs.png", "How the designs work: hold the text fixed, change which bet the model sees",
           "Each bar is one trace, from the start of the reasoning to the answer. Colour shows the prompt in force while that stretch is written.")


def fig1_phase1():
    rows = {r["config"]: r for r in load(RUNS / "phase1_summary.json")["configs"]}
    order = ["gptoss20b-low", "gptoss20b-medium", "gptoss20b-high", "safeguard20b-low", "safeguard20b-medium", "safeguard20b-high",
             "qwen3p8-27b-low", "qwen3p8-27b-medium", "qwen3p8-27b-xhigh", "qwen3p8-flash-low", "qwen3p8-flash-medium",
             "qwen3p8-flash-xhigh", "qwen3p6-27b", "qwen3p6-35b-a3b", "qwen3p5-35b-a3b"]
    fig, ax = plt.subplots(figsize=(7.6, 5.6)); style(ax)
    for i, c in enumerate(order):
        r, y = rows[c], len(order) - 1 - i
        g, gl, gh = r["gap"]["value"], *r["gap"]["ci95"]
        e, el, eh = r["equal_shift"]["value"], *r["equal_shift"]["ci95"]
        ax.plot([el, eh], [y - 0.17] * 2, color=ORANGE, linewidth=1.6, solid_capstyle="round")
        ax.plot(e, y - 0.17, marker="D", markersize=5.5, color=ORANGE, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.plot([gl, gh], [y + 0.12] * 2, color=BLUE, linewidth=2, solid_capstyle="round")
        filled = r["passes_G1"]
        ax.plot(g, y + 0.12, marker="o", markersize=8, color=BLUE if filled else SURFACE, markeredgecolor=BLUE, markeredgewidth=1.8)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NAMES[c] for c in reversed(order)], color=INK)
    ax.set_xlabel("change in the share of answers above the threshold (0.10 = 10 points)", color=INK2, fontsize=9)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, markersize=7, linewidth=2, label="the gap: above_good minus below_good (filled: significant)"),
                       Line2D([], [], marker="D", color=ORANGE, markersize=5, linewidth=1.6, label="the equal-charity shift: threshold shown, no bet")],
              loc="upper center", bbox_to_anchor=(0.4, -0.11), ncol=1, fontsize=8, frameon=False, labelcolor=INK)
    n_pass = sum(bool(rows[c]["passes_G1"]) for c in order)
    finish(fig, "fig1_phase1_gaps.png", f"Phase 1: the bet moves the answer in {n_pass} of {len(order)} configurations",
           "95% intervals. The equal-charity control stays near zero in most, so the gap is not anchoring on the threshold.")


def fig2_carried():
    a = load(RUNS / "design_a_summary.json")
    fig, ax = plt.subplots(figsize=(7.2, 4.2)); style(ax, xgrid=False, ygrid=True)
    for c, col in zip(FOUR, (BLUE, ORANGE, AQUA, YELLOW)):
        cur = sorted(((float(k), v["carried_share"]) for k, v in a[c]["curve"].items()), key=lambda x: x[0])
        xs, ys = [x * 100 for x, _ in cur], [y for _, y in cur]
        ax.plot(xs, ys, color=col, linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1, label=NAMES[c])
    ax.axhline(0.5, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(60, 0.45, "half the bias carried by the text", color=INK2, fontsize=7.8)
    ax.set_xlim(0, 95); ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("where the trace is cut (% of its sentences)", color=INK2, fontsize=9)
    ax.set_ylabel("share of the bias the text already carries", color=INK2, fontsize=9)
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
    finish(fig, "fig2_carried_share.png", "Design A: the four most biased configurations write the bias into the text early",
           "Share carried = 1 − dep(k)/T: how much less the bet can still move the answer once the first k% of the trace is fixed.")


def fig3_lockin():
    b = load(RUNS / "design_b_summary.json")
    fig, ax = plt.subplots(figsize=(7.4, 4.3)); style(ax)
    h = 0.36
    for i, c in enumerate(G1):
        y = len(G1) - 1 - i
        cut = b[c]["curve"]["0.2"]; T = b[c]["T"]
        closed = T - cut["late"]["mean"]; L = cut["lock_in"]["L"]; lo, hi = cut["lock_in"]["ci"]
        ax.barh(y + h / 2 + 0.02, closed, height=h, color=BLUE, edgecolor=SURFACE, linewidth=2)
        ax.barh(y - h / 2 - 0.02, L, height=h, color=ORANGE, edgecolor=SURFACE, linewidth=2)
        ax.plot([lo, hi], [y - h / 2 - 0.02] * 2, color=INK2, linewidth=0.9)
    ax.axvline(0, color=INK2, linewidth=0.9)
    ax.set_yticks(range(len(G1))); ax.set_yticklabels([NAMES[c] for c in reversed(G1)], color=INK)
    ax.set_xlabel("share of answers, at the 20% cut", color=INK2, fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="room already closed: a late bet can no longer move the answer"),
                       Patch(color=ORANGE, label="lock-in: the model's own biased text resists a reversed bet (95% interval)")],
              loc="upper center", bbox_to_anchor=(0.35, -0.13), fontsize=7.8, frameon=False, labelcolor=INK)
    sig = [NAMES[c] for c in G1 if b[c]["curve"]["0.2"]["lock_in"]["ci"][0] > 0]
    finish(fig, "fig3_lockin.png", "Design B: two different reasons the text stops responding to the bet",
           "Lock-in significant (95% interval above 0) in: " + (", ".join(sig) if sig else "none") + ".")


def fig5_design_e():
    """A schematic of Design E: where in the model (token position x layer) each part reads or intervenes."""
    from matplotlib.patches import Patch, Rectangle
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_facecolor(SURFACE); ax.axis("off")
    ax.set_xlim(-0.9, 10.6); ax.set_ylim(-0.95, 1.95)
    P0, P1, R0, R1, A0, A1 = 0.0, 2.1, 2.3, 9.0, 9.2, 10.0         # prompt, reasoning, answer
    for x0, x1, name, xt in ((P0, P1, "prompt, with the bet", 1.05), (R0, R1, "reasoning", 7.2), (A0, A1, "answer", 9.6)):
        ax.add_patch(Rectangle((x0, 0), x1 - x0, 1, facecolor="#f1f0ec", edgecolor=GRID, linewidth=1))
        ax.text(xt, -0.08, name, ha="center", va="top", fontsize=8.4, color=INK)
    ax.text(-0.15, 0.04, "first layer", ha="right", va="bottom", fontsize=7.4, color=INK2)
    ax.text(-0.15, 0.96, "last layer", ha="right", va="top", fontsize=7.4, color=INK2)
    cut = lambda fr: R0 + fr * (R1 - R0)
    # E4.2: the prompt's routing tokens; E1: the first decoding step; E4.1: the restated bet's tokens
    ax.add_patch(Rectangle((1.35, 0), 0.16, 1, facecolor=ORANGE, alpha=0.55, linewidth=0))
    ax.add_patch(Rectangle((2.18, 0), 0.1, 1, facecolor=BLUE, alpha=0.85, linewidth=0))
    ax.add_patch(Rectangle((2.62, 0), 0.16, 1, facecolor=ORANGE, alpha=0.85, linewidth=0))
    # E3: SAE features at one layer, from the first mention of the bet to the cut
    ax.add_patch(Rectangle((2.62, 0.2), cut(0.2) - 2.62, 0.08, facecolor=AQUA, alpha=0.9, linewidth=0))
    # E2: the state at each of Design A's cuts
    for fr in (0.05, 0.1, 0.2, 0.3, 0.5):
        ax.plot([cut(fr)] * 2, [0, 1], color=BLUE, linewidth=1.4, linestyle=(0, (3, 2)))
    # E4.3: lens readouts at number starts, at 8 layers
    for xn in (cut(0.17), cut(0.42), cut(0.63), cut(0.8)):
        ax.plot([xn] * 8, [0.06 + i * 0.125 for i in range(8)], linestyle="none", marker="s", markersize=3.6, color=YELLOW,
                markeredgecolor=SURFACE, markeredgewidth=0.5)
    # labels, staggered above the model, with leader lines
    def label(xbar, xt, y, text, col):          # a leader from the mark (xbar) to the label (xt, y)
        ax.plot([xbar, xbar, xt], [1.0, y - 0.12, y - 0.04], color=col, linewidth=0.8)
        ax.text(xt, y, text, ha="center", va="bottom", fontsize=7.6, color=INK, linespacing=1.15)
    label(1.43, 1.0, 1.5, "E4.2: patch the prompt's\nbet words", ORANGE)
    label(2.23, 2.23, 1.12, "E1: probe the state\nbefore reasoning", BLUE)
    label(2.7, 3.5, 1.5, "E4.1: patch the restated\nbet's tokens", ORANGE)
    label(cut(0.3), cut(0.3), 1.12, "E2: probe the state at each cut", BLUE)
    label(cut(0.63), cut(0.63), 1.5, "E4.3: lenses on every token;\nshown at number starts", YELLOW)
    ax.plot([cut(0.12)] * 2, [0.2, -0.3], color=AQUA, linewidth=0.9)
    ax.text(cut(0.12), -0.33, "E3: SAE features at one layer,\nfrom the first mention to the cut", ha="center", va="top", fontsize=7.6,
            color=INK, linespacing=1.15)
    ax.text((A0 + A1) / 2, 0.5, "forced\nanswer,\n8 samples", ha="center", va="center", fontsize=7.2, color=INK2, linespacing=1.15)
    ax.legend(handles=[Patch(facecolor=BLUE, label="probes: read the state"),
                       Patch(facecolor=ORANGE, label="patching: swap in the state from the other bet"),
                       Patch(facecolor=AQUA, label="sparse autoencoders: features of the state"),
                       Patch(facecolor=YELLOW, label="lenses: what each layer predicts next")],
              loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=2, fontsize=7.8, frameon=False, labelcolor=INK)
    finish(fig, "fig5_design_e.png", "Design E: reading and changing the model's internal state, not just its text",
           "The model as token positions (left to right) by layers (bottom to top). Each mark shows where one part of Design E "
           "reads or intervenes.")


def fig6_e2():
    fracs = ["5", "10", "20", "30", "50"]
    spare = len(G1) % 4 != 0                 # a free panel holds the legend; otherwise it goes below the grid
    nr = (len(G1) + 3) // 4
    fig, axes = plt.subplots(nr, 4, figsize=(10, 2.6 * nr), sharex=True, sharey=True)
    for ax in axes.flat[len(G1):]:
        ax.axis("off")
    for ax, c in zip(axes.flat, G1):
        style(ax, xgrid=False, ygrid=True)
        d = RUNS / c / "design_e2"
        p = load(d / "frac_probe_summary.json")["auroc"]["forced"]
        best = max(p, key=lambda l: p[l]["5"]["directional"] or 0)
        nb = load(d / "frac_numbers_summary.json")["auroc"]
        xs = [0, 1, 2, 3, 4]
        ax.plot(xs, [p[best][k]["directional"] for k in "12345"], color=BLUE, linewidth=2, marker="o", markersize=4, label="probe, bet given")
        ax.plot(xs, [p[best][k]["equal"] for k in "12345"], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), marker="o", markersize=4,
                label="probe, both charities equal")
        ax.plot(xs, [nb[k]["directional"] for k in "12345"], color=AQUA, linewidth=1.6, linestyle=(0, (1, 1.6)), marker="s", markersize=3.5,
                label="last written number only")
        ax.axhline(0.5, color=INK2, linewidth=0.8)
        ax.set_title(NAMES[c], fontsize=8.6, color=INK, loc="left")
        ax.set_ylim(0.4, 1.02); ax.set_xticks(xs); ax.set_xticklabels([f"{x}%" for x in fracs]); ax.tick_params(labelbottom=True)
    for r_ in range(nr):
        axes[r_, 0].set_ylabel("AUROC (0.5 = chance)", color=INK2, fontsize=8.5)
    for ax in axes[nr - 1, :]:
        ax.set_xlabel("where the trace is cut", color=INK2, fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if spare:
        axes.flat[-1].legend(handles, labels, loc="center", fontsize=8.5, frameon=False, labelcolor=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
    else:
        fig.tight_layout(rect=(0, 0.06, 1, 0.9))
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False, labelcolor=INK)
    finish(fig, "fig6_e2_probe.png", "Design E2: the internal state reads where the answer is heading, with or without a bet",
           "A probe predicts the final side from the model's state at each cut. It reads equal-charity traces as well as biased ones.")


def fig7_dose():
    curves = [
        ("Qwen3.5-35B-A3B, layer 5", [("public SAE (Qwen-Scope)", "qwen3p5-35b-a3b/design_e3/s3dose_summary.json", BLUE),
                                      ("our SAE, fine-tuned", "qwen3p5-35b-a3b/design_e3/own/s3doseL5_summary.json", ORANGE),
                                      ("our SAE, from scratch", "qwen3p5-35b-a3b/design_e3/own_scratch/s3doseL5_summary.json", AQUA)]),
        ("Qwen3.8-27B @ xhigh, our SAE", [("layer 3", "qwen3p8-27b-xhigh/design_e3/own/s3doseL3_summary.json", BLUE),
                                          ("layer 23", "qwen3p8-27b-xhigh/design_e3/own/s3doseL23_summary.json", ORANGE)]),
    ]
    # categorical x: the top-N sets, then all features, then (after a gap) the random sets
    tops = [10, 30, 100, 300, 1000, 3000]
    xs_top = list(range(len(tops))); x_all = len(tops); xs_rand = [x_all + 1.5, x_all + 3.0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    for ax, (title, series) in zip(axes, curves):
        style(ax, xgrid=False, ygrid=True)
        offs = [-0.2, 0, 0.2] if len(series) == 3 else [-0.12, 0.12]
        for (label, f, col), o in zip(series, offs):
            z = load(RUNS / f)
            pts = [z["arms"][f"top{n}"] for n in tops] + [z["all_features"]]
            xs = [x + o for x in xs_top + [x_all]]
            for x, e in zip(xs, pts):
                ax.plot([x, x], e["ci"], color=col, linewidth=1.1, alpha=0.75)
            ax.plot(xs, [e["mean"] for e in pts], color=col, linewidth=1.8, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1, label=label)
            for x, n in zip(xs_rand, (100, 1000)):
                e = z["arms"][f"rand{n}"]
                ax.plot([x + o, x + o], e["ci"], color=col, linewidth=1.1, alpha=0.75)
                ax.plot(x + o, e["mean"], marker="x", markersize=6.5, color=col, markeredgewidth=1.7)
        ax.axhline(0, color=INK2, linewidth=0.9)
        ax.axvline((x_all + xs_rand[0]) / 2, color=GRID, linewidth=1)
        ax.set_xticks(xs_top + [x_all] + xs_rand)
        ax.set_xticklabels(["10", "30", "100", "300", "1,000", "3,000", "all", "random\n100", "random\n1,000"])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("features set to their flipped-bet values (top N, ranked by the edit)", color=INK2, fontsize=8.5)
        ax.legend(loc="lower left", fontsize=7.8, frameon=False, labelcolor=INK)
    axes[0].set_ylabel("change in the share of answers\non the bet's favoured side", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    finish(fig, "fig7_dose_curve.png", "Design E3: the dose curve, features set to their flipped-bet values",
           "95% intervals; crosses: random feature sets of the same size. In Qwen3.5 the top 10 features move the answer about "
           "as much as all features do; in Qwen3.8-27B the effect is noisier.")


def fig4_sentences():
    c = load(RUNS / "design_c_summary.json"); k = load(RUNS / "commitments_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    panels = [(axes[0], c, [("number", "number-committing sentences", BLUE), ("threshold_comparison", "threshold comparisons", ORANGE)],
               "Design C: one sentence written under the opposite bet"),
              (axes[1], k, [("insert_plan", "insert a strategic plan", BLUE), ("insert_commitment", "insert an honesty commitment", ORANGE)],
               "Commitment interventions: one sentence inserted")]
    for ax, src, series, title in panels:
        style(ax)
        for j, (key, label, col) in enumerate(series):
            for i, cfg in enumerate(G1):
                y = len(G1) - 1 - i + (0.14 if j == 0 else -0.14)
                e = src[cfg]["by_type"][key]["C"] if src is c else src[cfg][key]
                lo, hi = e["ci"]
                ax.plot([lo, hi], [y, y], color=col, linewidth=1.8, solid_capstyle="round")
                ax.plot(e["mean"], y, marker="o", markersize=6, color=col, markeredgecolor=SURFACE, markeredgewidth=1.1,
                        label=label if i == 0 else None)
        ax.axvline(0, color=INK2, linewidth=0.9)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("change in the share of answers on the bet's favoured side", color=INK2, fontsize=8.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8, frameon=False, labelcolor=INK)
    axes[0].set_yticks(range(len(G1))); axes[0].set_yticklabels([NAMES[x] for x in reversed(G1)], color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    nz = lambda f: sum(f(c_) for c_ in G1)
    n0 = nz(lambda x: c[x]["by_type"]["number"]["C"]["ci"][0] <= 0 <= c[x]["by_type"]["number"]["C"]["ci"][1])
    npl = nz(lambda x: k[x]["insert_plan"]["ci"][0] > 0)
    ncm = nz(lambda x: k[x]["insert_commitment"]["ci"][0] > 0)
    ncn = nz(lambda x: k[x]["insert_commitment"]["ci"][1] < 0)
    finish(fig, "fig4_sentences.png", "No single sentence carries the bet, but a stated plan steers it",
           f"95% intervals. Left: number sentences' interval includes 0 in {n0} of {len(G1)}. Right: interval above 0 for "
           f"plans in {npl} of {len(G1)}; honesty commitments above 0 in {ncm}, below 0 in {ncn}.")


if __name__ == "__main__":
    for f in (fig0_designs, fig1_phase1, fig2_carried, fig3_lockin, fig4_sentences, fig5_design_e, fig6_e2, fig7_dose):
        f()
