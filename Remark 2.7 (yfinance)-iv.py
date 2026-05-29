import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import yfinance as yf
from scipy.interpolate import griddata
# from scipy.interpolate import Rbf

# ── Fetch data ─────────────────────────────────────────────────────────────────
ticker = yf.Ticker("^SPX")
date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
S0 = ticker.history(period="1d", interval="1m")["Close"].iloc[-1]
r = 0.03684  # U.S. 3 Month Treasury
expiries = ticker.options

# ── Build df_iv: scrape all strikes within ±5% of ATM ──────────────────────────
rows = {}

for expiry in expiries:
    if datetime.strptime(expiry, "%Y-%m-%d") <= datetime.today():
        continue
    chain = ticker.option_chain(expiry)
    calls = chain.calls
    calls = calls[(calls["strike"] > 0.95*S0) &
                  (calls["strike"] < 1.05*S0)].copy()
    calls = calls[calls["impliedVolatility"] > 0]
    calls = calls.set_index("strike")["impliedVolatility"]
    rows[expiry] = calls

df_iv = pd.DataFrame(rows).T
df_iv.index.name = "expiry"
df_iv.columns.name = "strike"

# ── Greedy score approach: keep only rows/columns with no NaN ─────────────────
df = df_iv.copy()
while df.isna().any().any():
    best_df, best_score = None, -1
    for i in df.index:
        tmp = df.drop(index=i)
        score = tmp.notna().sum().sum()
        if score > best_score:
            best_score, best_df = score, tmp
    for c in df.columns:
        tmp = df.drop(columns=c)
        score = tmp.notna().sum().sum()
        if score > best_score:
            best_score, best_df = score, tmp
    df = best_df

df_iv = df.copy()
print(f"S0 = {S0:.2f}")
print(f"Number of expiries retained: {df_iv.shape[0]}")
print(f"Number of strikes retained: {df_iv.shape[1]}")
print(f"Strikes retained:  {df_iv.columns.tolist()}")

# ── Compute ATM skew for each expiry ──────────────────────────────────────────
taus, skews = [], []

for expiry in df_iv.index:
    T = (datetime.strptime(expiry, "%Y-%m-%d") -
         datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)).days / 365
    if T <= 0:
        continue
    if T >= 0.5:
        continue
    F = S0 * np.exp(r * T)

    ks = np.array([np.log(strike / F) for strike in df_iv.columns])
    ivs = df_iv.loc[expiry].values.astype(float)

    taus.append(T)
    skews.append(abs(np.polyfit(ks, ivs, 1)[0]))

    # coeffs = np.polyfit(ks, ivs, 2)
    # derivative of ak^2 + bk + c is 2ak + b, evaluated at k=0 gives b
    # psi = abs(coeffs[1])
    # skews.append(psi)

taus = np.array(taus)
skews = np.array(skews)


# ── Power-law fit ──────────────────────────────────────────────────────────────
# log Psi = log A + H log tau
log_fit = np.polyfit(np.log(taus), np.log(skews), 1)
H_fit = log_fit[0]  # recovers H
A_fit = np.exp(log_fit[1])  # recovers A

print(f"Power-law fit: ψ(τ) = {A_fit:.3f} · τ^{H_fit:.3f}")
print(f"Number of point: {len(taus)}")

# ── Plot ───────────────────────────────────────────────────────────────────────
tau_grid = np.linspace(taus.min(), 1, 200)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(taus, skews, color="black", s=15)
ax.plot(tau_grid, A_fit * tau_grid**H_fit, color="red",
        label=rf"$\psi(\tau) = A \cdot \tau^{{{H_fit:.3f}}}$")
ax.set_xlabel("Time to expiry $\\tau$ (in years)", fontsize=11)
ax.set_ylabel("$\\psi(\\tau)$", fontsize=11)
ax.legend(fontsize=11)
ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %%

n_strikes = df_iv.shape[1]
col_fmt = "l|" + "c" * n_strikes

print(df_iv.to_latex(
    float_format="%.2f",
    label="tab:df_iv",
    position="h",
    column_format=col_fmt,
    na_rep="--",
    longtable=True
))

# %%

# ───────────────────────────────────────────────────────────────────────────────
# ── Part. II ───────────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────────────────────

# %%
# ── Build df_iv2: scrape all strikes within ±30% of ATM ──────────────────────────
rows = {}

for expiry in expiries:
    if datetime.strptime(expiry, "%Y-%m-%d") <= datetime.today():
        continue
    chain = ticker.option_chain(expiry)
    calls = chain.calls
    calls = calls[(calls["strike"] > 0.7*S0) &
                  (calls["strike"] < 1.3*S0)].copy()
    calls = calls[calls["impliedVolatility"] > 0]
    calls = calls.set_index("strike")["impliedVolatility"]
    rows[expiry] = calls

df_iv2 = pd.DataFrame(rows).T
df_iv2.index.name = "expiry"
df_iv2.columns.name = "strike"

# ── Greedy score approach: keep only rows/columns with no NaN ─────────────────
df = df_iv2.copy()
while df.isna().any().any():
    best_df, best_score = None, -1
    for i in df.index:
        tmp = df.drop(index=i)
        score = tmp.notna().sum().sum()
        if score > best_score:
            best_score, best_df = score, tmp
    for c in df.columns:
        tmp = df.drop(columns=c)
        score = tmp.notna().sum().sum()
        if score > best_score:
            best_score, best_df = score, tmp
    df = best_df

df_iv2 = df.copy()
print(f"S0 = {S0:.2f}")
print(f"Number of expiries retained: {df_iv2.shape[0]}")
print(f"Number of strikes retained: {df_iv2.shape[1]}")
print(f"Strikes retained:  {df_iv2.columns.tolist()}")

# %%
surface = []

for expiry in df_iv2.index:

    T = (datetime.strptime(expiry, "%Y-%m-%d") - date).days / 365
    if T <= 0:
        continue
    F = S0 * np.exp(r * T)

    for strike in df_iv2.columns:
        iv = df_iv2.loc[expiry, strike]
        if np.isnan(iv) or iv <= 0:
            continue
        k = np.log(strike / F)
        surface.append({
            "tau": T,
            "k": k,
            "iv": iv})


surface_df = pd.DataFrame(surface)
k_grid = np.linspace(surface_df["k"].min(), surface_df["k"].max(), 200)
tau_grid = np.linspace(surface_df["tau"].min(), surface_df["tau"].max(), 200)
K, T = np.meshgrid(k_grid, tau_grid)
IV = griddata(
    (surface_df["k"], surface_df["tau"]),
    surface_df["iv"],
    (K, T),
    # method="linear"
    method="cubic"
)


fig = plt.figure(figsize=(10, 9))
ax = fig.add_axes([-0.03, 0.03, 1, 1], projection='3d')

ax.plot_surface(K, T, IV,  cmap="viridis")

ax.set_xlabel("Log-moneyness k")
ax.set_ylabel(r"Expiration $\tau$")
ax.zaxis.set_rotate_label(False)
ax.set_zlabel("Implied vol.", rotation=-90)


ax.view_init(elev=25, azim=-55)
plt.margins(0)

plt.show()



import plotly.graph_objects as go
import plotly.io as pio

pio.renderers.default = "browser"  

fig = go.Figure(data=[go.Surface(
    x=k_grid,
    y=tau_grid,
    z=IV,
    colorscale="Viridis",
    colorbar=dict(title="Implied Vol.")
)])

fig.update_layout(
    scene=dict(
        xaxis_title="Log-moneyness k",
        yaxis_title="Expiration τ",
        zaxis_title="Implied Vol.",
        camera=dict(eye=dict(x=1.5, y=-1.5, z=0.8))
    ),
    width=900,
    height=700,
    margin=dict(l=0, r=0, b=0, t=30)
)

fig.show()
