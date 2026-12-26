"""LinkedIn version (4:5, large type): who pitches in each situation, and the top and bottom clubs."""
import matplotlib.pyplot as plt
import pandas as pd

import bullpen as B

NAVY, GOLD, GRAY, OFF, INK = "#0B1B33", "#B8862A", "#8A8F98", "#F5F3EC", "#1E2530"

c = pd.read_csv(B.ROOT / "output" / "context_usage.csv", index_col=0)
rk = pd.read_csv(B.ROOT / "output" / "ranking_pooled.csv").sort_values("E_pooled", ascending=False)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
fig, axes = plt.subplots(2, 1, figsize=(10.8, 13.5), dpi=100, gridspec_kw={"height_ratios": [1, 1.15]})
fig.patch.set_facecolor(OFF)

ax = axes[0]
order = ["6th-8th, LI 1.5+", "9th or later, lead of 3-4"]
labels = ["Tight spots, 6th–8th inning", "9th inning, lead of 3–4"]
vals = [c.loc[k, "share_by_best_two"] * 100 for k in order]
lis = [c.loc[k, "avg_li"] for k in order]
ax.barh([0, 1], vals, color=[GOLD, NAVY], height=0.55)
for i, (v, l) in enumerate(zip(vals, lis)):
    ax.text(v + 1.2, i, f"{v:.0f}%", va="center", fontsize=26, fontweight="bold", color=INK)
    ax.text(1.2, i + 0.40, f"leverage {l:.2f}", va="center", fontsize=14, color=INK)
ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=16)
ax.invert_yaxis(); ax.set_xlim(0, 60); ax.set_xticks([])
ax.set_title("Share of batters faced by each club's two best relievers", loc="left", fontsize=17, color=INK, pad=14)

ax = axes[1]
top, bot = rk.head(5), rk.tail(5)
rows = pd.concat([top, bot])
y = list(range(5)) + list(range(6, 11))
cols = [NAVY] * 5 + [GRAY] * 5
ax.barh(y, rows.E_pooled * 100, color=cols, height=0.62)
for yy, r in zip(y, rows.itertuples()):
    ax.text(r.E_pooled * 100 + 0.6, yy, f"{r.E_pooled*100:.0f}%", va="center", fontsize=15, color=INK)
ax.set_yticks(y); ax.set_yticklabels(rows.team, fontsize=15)
ax.invert_yaxis(); ax.set_xlim(0, 40); ax.set_xticks([])
ax.text(0, 5, "· · ·", fontsize=16, color=INK, va="center")
ax.set_title("Value captured by sorting relievers by leverage, 2023–26\n(0% = random, 100% = perfect sort)", loc="left", fontsize=17, color=INK, pad=14)

for a in axes:
    a.set_facecolor(OFF)
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
fig.suptitle("MLB clubs capture about 25% of the value\nof using their best relievers in the biggest moments",
             x=0.04, y=0.975, ha="left", fontsize=23, fontweight="bold", color=NAVY)
fig.text(0.04, 0.015, "9,718 games, MLB Stats API play-by-play · quality = xwOBA allowed\nEmerson Performance · github.com/ejimenezperformance/ep-bullpen-leverage",
         fontsize=11.5, color=INK)
fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.90), h_pad=3)
fig.subplots_adjust(top=0.84)
fig.savefig(B.ROOT / "figures" / "bullpen_leverage_linkedin.png", facecolor=OFF)
