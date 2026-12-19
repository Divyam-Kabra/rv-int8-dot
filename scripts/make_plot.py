#!/usr/bin/env python3
"""Plot results/results.json -> results/results.png (instruction count + estimated energy)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
V = R["variants"]
order = ["scalar_O2", "scalar_O3U", "scalar_U4", "custom_O2", "custom_O3U", "custom_U4"]
label = {"scalar_O2": "scalar, -O2", "scalar_O3U": "scalar, -O3 unroll", "scalar_U4": "scalar, hand-unrolled x4",
         "custom_O2": "mac4.i8, -O2", "custom_O3U": "mac4.i8, -O3 unroll", "custom_U4": "mac4.i8, hand-unrolled x4"}
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated adjacent pair)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
col = [BLUE if v.startswith("scalar") else ORANGE for v in order]
y = list(range(len(order)))[::-1]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID})
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True, facecolor="white")


def panel(ax, vals, title, fmt, lo=None, hi=None):
    ax.barh(y, vals, color=col, height=0.62, edgecolor="white", linewidth=0)
    if lo is not None:
        ax.errorbar(vals, y, xerr=[[v - l for v, l in zip(vals, lo)], [h - v for v, h in zip(vals, hi)]],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3, alpha=.55)
    top = max(hi if hi else vals)
    for yi, v, h in zip(y, vals, hi if hi else vals):
        ax.text(h + top * 0.015, yi, fmt(v), va="center", fontsize=10, color=INK)
    ax.set_xlim(0, top * 1.22)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.set_facecolor("white")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


ins = [V[v]["instr_per_image"] / 1000 for v in order]
panel(axs[0], ins, "Executed instructions per inference (thousands)", lambda v: f"{v:,.0f}k")
en = [V[v]["energy_nJ_per_image"]["mid"] / 1000 for v in order]
lo = [V[v]["energy_nJ_per_image"]["low"] / 1000 for v in order]
hi = [V[v]["energy_nJ_per_image"]["high"] / 1000 for v in order]
panel(axs[1], en, "Estimated energy per inference (uJ)", lambda v: f"{v:.2f}", lo, hi)
axs[0].set_yticks(y); axs[0].set_yticklabels([label[v] for v in order])

b, c = R["best_baseline"], R["best_custom"]
sp = V[c]["speedup_instr_vs_best_baseline"]; er = V[c]["energy_ratio_mid_vs_best_baseline"]
fig.suptitle(f"mac4.i8 on RISC-V: {sp:.2f}x fewer instructions, ~{er:.1f}x lower estimated energy vs best scalar", x=0.01, ha="left", fontsize=13, fontweight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
fig.legend(handles, ["scalar RV32IM baseline", "with custom mac4.i8"], loc="lower left", ncol=2, frameon=False,
           bbox_to_anchor=(0.01, -0.01), fontsize=10)
fig.text(0.99, 0.01, "Instructions: exact (Spike minstret). Energy: analytical estimate, whiskers = low/high overhead; not measured.",
         ha="right", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
out = os.path.join(ROOT, "results", "results.png")
fig.savefig(out, dpi=160, facecolor="white")
print("wrote", out)
