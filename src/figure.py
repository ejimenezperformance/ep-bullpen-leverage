"""README figure in EP colors."""
import matplotlib.pyplot as plt
import pandas as pd

import bullpen as B

NAVY, GOLD, GRAY, OFF, INK, LIGHT = "#0B1B33", "#B8862A", "#8A8F98", "#F5F3EC", "#1E2530", "#C9CED8"


def main():
    c = pd.read_csv(B.ROOT / "output" / "context_usage.csv", index_col=0)
    rk = pd.read_csv(B.ROOT / "output" / "ranking_pooled.csv").sort_values("E_pooled")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.2), dpi=170, gridspec_kw={"width_ratios": [1, 1]})
    fig.patch.set_facecolor(OFF)

    ax = axes[0]
    order = ["6th-8th, LI 1.5+", "9th or later, lead of 1-2", "9th or later, lead of 3-4", "blowout (lead 5+ or down 4+)"]
    c = c.loc[order]
    y = range(len(c))
    ax.barh(list(y), c.share_by_best_two * 100, color=[GOLD, NAVY, NAVY, GRAY], height=0.55)
    for i, (k, row) in enumerate(c.iterrows()):
        ax.text(row.share_by_best_two * 100 + 1, i, f"{row.share_by_best_two*100:.0f}%   (avg LI {row.avg_li:.2f})", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels(["Tight spots, 6th–8th\n(LI 1.5+)", "9th, lead of 1–2", "9th, lead of 3–4\n(save, low leverage)", "Blowouts"])
    ax.invert_yaxis()
    ax.set_xlim(0, 65)
    ax.set_xlabel("Share of batters faced by each club's two best relievers (%)", color=INK)
    ax.set_title("A 3-run 9th gets the best arms more often than a tight 7th", loc="left", fontsize=10.5, color=INK)

    ax = axes[1]
    yy = range(len(rk))
    ax.hlines(list(yy), 0, rk.E_pooled * 100, color=LIGHT, lw=1.5)
    ax.scatter(rk.E_pooled * 100, list(yy), s=36, color=NAVY, zorder=3)
    for i, row in enumerate(rk.itertuples()):
        ax.text(row.E_pooled * 100 + 0.6, i, f"{row.E_pooled*100:.0f}%", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(list(yy))
    ax.set_yticklabels(rk.team, fontsize=8)
    ax.set_xlim(0, 40)
    ax.set_xlabel("Efficiency 2023–26 (0% = random, 100% = perfect sort)", color=INK)
    ax.set_title("How much of the possible value each club captured", loc="left", fontsize=10.5, color=INK)

    for ax in axes:
        ax.set_facecolor(OFF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK)
    fig.suptitle("MLB clubs capture about a quarter of the value of putting their best relievers in the biggest moments",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.01, 0.012, "MLB Stats API play-by-play, 9,718 games; reliever quality from Statcast xwOBA allowed. Leverage from a win-expectancy model fit on the same games.  ·  Emerson Performance",
             fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(B.ROOT / "figures" / "bullpen_leverage.png", facecolor=OFF)


if __name__ == "__main__":
    main()
