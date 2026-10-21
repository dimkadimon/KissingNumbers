"""Regenerate paper/fig_comparison.png.

Left: relative gain of this work and of the two ceilings over the best previously
published value, as a percentage of that value.  Right: the same margins in points.
All numbers are those of results/verified.json.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = list(range(49, 62))
t = [1, 3, 6, 12, 20, 36, 63, 120, 153, 255, 302, 378, 577]
prev = [52430156, 52458468, 52500930, 52585772, 52698696, 52923774, 53301140,
        54085392, 54534176, 55893422, 56505668, 57477123, 59898694]
N = [52430388, 52459164, 52502324, 52588576, 52703384, 52932310, 53316308,
     54117390, 54574792, 55960474, 56583474, 57573374, 60057914]

BASE = 52416000
ceiling = lambda C: [BASE + 2 * C * tt + 2 * tt for tt in t]
pct = lambda v: [100.0 * (x - p) / p for x, p in zip(v, prev)]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))

ax1.axhline(0.0, color="0.6", lw=0.8, zorder=1)
ax1.plot(d, pct(ceiling(7077)), "--", color="0.55", label="ceiling, 7,077-line class")
ax1.plot(d, pct(ceiling(7193)), "-", color="0.25", label="ceiling, 7,193-line class")
ax1.plot(d, pct(N), "-o", color="#b22222", lw=1.2, ms=4, label="this work")
ax1.set_title(r"$P_{48p}$ block lift, dimensions 49--61")
ax1.set_xlabel("dimension $d$")
ax1.set_ylabel("relative gain over the previous best (%)")
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper left")

margins = [n - p for n, p in zip(N, prev)]
bars = ax2.bar(d, margins, color="#b22222")
for x, m in zip(d, margins):
    ax2.text(x, m + 2000, f"{m:,}", ha="center", va="bottom", rotation=90, fontsize=5)
ax2.set_title("margin over the previous best published")
ax2.set_xlabel("dimension $d$")
ax2.set_ylabel("points")
ax2.set_ylim(0, max(margins) * 1.16)
ax2.set_xticks(d)
ax2.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
fig.savefig("/home/user/repow/paper/fig_comparison.png", dpi=300)
print("total margin", sum(margins))
