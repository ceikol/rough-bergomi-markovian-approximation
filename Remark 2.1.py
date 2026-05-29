import numpy as np
import numpy.random as rd
import matplotlib.pyplot as plt
import pandas as pd

# ── Reproducibility ────────────────────────────────────────────────────────────
np.random.seed(42)

# ── Build a Hölder-α path via fBm ──────────────────────────────────────────────


def holder_path(n: int, alpha: float):
    """
    Construct a sample path that is α-Hölder continuous using fractional
    Brownian Motion (fBm) with Hurst exponent H = alpha.
    """
    t = np.linspace(0, 1, n)
    H = alpha

    ti, tj = np.meshgrid(t, t)
    C = 0.5 * (ti**(2*H) + tj**(2*H) - np.abs(ti - tj)**(2*H))
    L = np.linalg.cholesky(C + 1e-10 * np.eye(n))
    X = L @ rd.randn(n)

    return t, X


# ── Build the three paths ──────────────────────────────────────────────────────
N = 100          # number of time-steps

alphas = [1.0, 0.5, 0.1]
colors = ["#2563EB", "#16A34A", "#DC2626"]   # blue, green, red

paths = [holder_path(N, a) for a in alphas]


# ── Plot ───────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(
    nrows=3, ncols=1,
    figsize=(10, 9),
    sharex=True,
)


for ax, (t, X), alpha, color in zip(axes, paths, alphas, colors):
    ax.plot(t, X, color=color, linewidth=0.8, alpha=0.9)
    ax.set_ylabel("X(t)", fontsize=11)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate Hölder exponent in the upper-right corner
    ax.annotate(
        rf"$\alpha = {alpha}$",
        xy=(0.9, 0.85), xycoords="axes fraction",
        ha="left", fontsize=11,
        color=color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1),
    )

axes[-1].set_xlabel("t", fontsize=12)
plt.tight_layout()

# ── QV ─────────────────────────────────────────────────────────────────────────


def quadratic_variation(X):
    """
    Computes the quadratic variation of a path X on a uniform partition.
    QV = sum of squared increments = sum( (X[i+1] - X[i])^2 )
    """
    increments = np.diff(X)          # ε_i = X(t_{i+1}) - X(t_i)
    return np.sum(increments**2)


n_values = [5, 10, 30, 100, 200, 300, 500, 1000]

data = {}
for alpha in alphas:
    qvs = []
    for n in n_values:
        np.random.seed(42)
        _, X = holder_path(n, alpha)
        qvs.append(round(quadratic_variation(X), 4))
    data[f"α = {alpha}"] = qvs

df = pd.DataFrame(data, index=[round(1/n, 3) for n in n_values]).T
df.columns.name = "|π_n|"
df.index.name = "α"

print(df)
print(df.to_latex())

fig, ax = plt.subplots(figsize=(10, 5))

for row_label, color in zip(df.index, colors):
    ax.plot(df.columns, df.loc[row_label],
            color=color, marker='o', label=row_label)

ax.invert_xaxis()
ax.set_yscale("log")
ax.set_xlabel("$|\\pi_n|$", fontsize=11)
ax.set_ylabel("$[f]_T$  (log scale)", fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()
