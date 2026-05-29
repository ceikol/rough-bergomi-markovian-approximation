#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 18 17:21:00 2026

@author: luca
"""

import numpy as np
import matplotlib.pyplot as plt

import matplotlib as mpl
mpl.rcParams.update({
    "axes.grid": True, "grid.color": "#d8d8d8", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.facecolor": "white",
    "axes.edgecolor": "#cccccc", "xtick.direction": "in", "ytick.direction": "in",
    "legend.fancybox": False, "legend.edgecolor": "#cccccc",
})

BLUE = "#003E74"   
RED  = "#BE1E2D"   

N_vals = np.array([50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000])

heston_ops   = N_vals.astype(float)
rbergomi_ops = N_vals * (N_vals + 1) / 2

# Fig 1
plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.plot(N_vals, heston_ops,   color=BLUE, lw=2, marker="o", ms=5,
        label="Heston  $O(N)$")
plt.plot(N_vals, rbergomi_ops, color=RED,  lw=2, marker="s", ms=5,
        label="Rough Bergomi  $O(N^2)$")
plt.xlabel("Number of time steps $N$")
plt.ylabel("Floating-point operations per path")
plt.title("Linear scale")
plt.legend(framealpha=0.9)

plt.subplot(1, 2, 2)

x_ref = np.array([100, 10_000])
plt.loglog(x_ref, x_ref,      color=BLUE, lw=1, ls=":", alpha=0.5)
plt.loglog(x_ref, x_ref**2/2, color=RED,  lw=1, ls=":", alpha=0.5)
plt.loglog(N_vals, heston_ops,   color=BLUE, lw=2, marker="o", ms=5, label="Heston  (slope 1)")
plt.loglog(N_vals, rbergomi_ops, color=RED,  lw=2, marker="s", ms=5, label="Rough Bergomi  (slope 2)")

plt.xlabel("Number of time steps $N$")
plt.ylabel("Operations per path (log scale)")
plt.title("Log–log scale")
plt.legend(framealpha=0.9)

plt.suptitle("Simulation cost per path: Heston vs Rough Bergomi",
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("fig4_complexity.png", dpi=180, bbox_inches="tight")
print("fig4_complexity.png saved")




# FIGURE 2 — Trade-off précision / coût (double axe)
N2 = np.array([100, 500, 1_000, 5_000])
slowdown  = N2 / 2           # facteur de ralentissement ≈ N/2

H = 0.1
# erreur relative proxy : N^{-H}, normalisée à 100 % pour N=100
disc_error = 100 * (N2 / N2[0])**(-H)

fig2, ax1 = plt.subplots(figsize=(8, 4.5))

l1, = ax1.plot(N2, slowdown, color=RED, lw=2, marker="s", ms=6,
               label="Slowdown factor (× Heston)")
ax1.set_xlabel("Number of time steps $N$")
ax1.set_ylabel("Slowdown factor (rough Bergomi / Heston)", color=RED)
ax1.tick_params(axis="y", labelcolor=RED)

ax2 = ax1.twinx()
ax2.spines["right"].set_visible(True)
l2, = ax2.plot(N2, disc_error, color=BLUE, lw=2, marker="o", ms=6, ls="--",
               label="Discretization error proxy ($\\propto N^{-H}$, $H=0.1$)")
ax2.set_ylabel("Relative discretization error (%, a.u.)", color=BLUE)
ax2.tick_params(axis="y", labelcolor=BLUE)

lines = [l1, l2]
ax1.legend(lines, [l.get_label() for l in lines],
           loc="center right", framealpha=0.9)
ax1.set_title("The accuracy–cost trade-off in rough Bergomi ($H = 0.1$)",
              fontsize=12)

fig2.tight_layout()
fig2.savefig("fig4_tradeoff.png", dpi=180, bbox_inches="tight")
print("fig4_tradeoff.png saved")
