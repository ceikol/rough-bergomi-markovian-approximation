import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime
from datetime import timedelta
import yfinance as yf
from scipy.interpolate import griddata
# from scipy.interpolate import Rbf

# ── Black-Scholes implied volatility ──────────────────────────────────────────

# price of a European call option with strike price K (in the BS model)


def bs_price(S, K, T, sigma, r):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)


def implied_vol(price, S, K, T, r):
    def f(sigma): return bs_price(S, K, T, sigma, r) - price
    try:
        return brentq(f, 1e-6, 0.2)
    except:
        return np.nan


# ── Fetch data ─────────────────────────────────────────────────────────────────
ticker = yf.Ticker("^SPX")
date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
S0 = ticker.history(start=date, end=date + timedelta(days=1))["Close"].iloc[-1]
r = 0.03657  # U.S. 3 Month Treasury
expiries = ticker.options

# ── Build df_calls: scrape all strikes within ±10% of ATM ─────────────────────
rows = {}

for expiry in expiries:
    if datetime.strptime(expiry, "%Y-%m-%d") <= date:
        continue
    chain = ticker.option_chain(expiry)
    calls = chain.calls
    calls = calls[(calls["strike"] > 0.90*S0) &
                  (calls["strike"] < 1.10*S0)].copy()
    calls["mid"] = (calls["bid"] + calls["ask"]) / 2
    calls = calls[calls["mid"] > 0].set_index("strike")["mid"]
    rows[expiry] = calls

df_calls = pd.DataFrame(rows).T
df_calls.index.name = "expiry"
df_calls.columns.name = "strike"

# ── Greedy score approach: keep only rows/columns with no NaN ─────────────────
df = df_calls.copy()

while df.isna().any().any():
    current_score = df.shape[0] * df.shape[1]

    best_df = None
    best_score = -1

    # Try removing each row
    for i in df.index:
        tmp = df.drop(index=i)
        score = tmp.notna().sum().sum()

        if score > best_score:
            best_score = score
            best_df = tmp

    # Try removing each column
    for c in df.columns:
        tmp = df.drop(columns=c)
        score = tmp.notna().sum().sum()

        if score > best_score:
            best_score = score
            best_df = tmp

    df = best_df

df_calls = df.copy()
print(f"S0 = {S0:.2f}")
print(f"Number of expiries retained: {df_calls.shape[0]}")
print(f"Number of strikes retained: {df_calls.shape[1]}")
print(f"Strikes retained:  {df_calls.columns.tolist()}")

# ── Compute ATM skew for each expiry ──────────────────────────────────────────
taus, skews = [], []

for expiry in df_calls.index:
    T = (datetime.strptime(expiry, "%Y-%m-%d") -
         date).days / 365  # time to expiry in years

    # Compute log-strikes and implied vols for this expiry
    ks, ivs = [], []
    for strike in df_calls.columns:
        mid = df_calls.loc[expiry, strike]
        iv = implied_vol(mid, S0, strike, T, r)
        if not np.isnan(iv):
            ks.append(np.log(strike / S0))  # stores the the log-strike
            ivs.append(iv)

    ks = np.array(ks)
    ivs = np.array(ivs)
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
tau_grid = np.linspace(taus.min(), taus.max(), 200)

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

n_strikes = df_calls.shape[1]
col_fmt = "l|" + "c" * n_strikes

print(df_calls.to_latex(
    float_format="%.2f",
    label="tab:df_calls",
    position="h",
    column_format=col_fmt,
    na_rep="--",
    longtable=True
))

# ───────────────────────────────────────────────────────────────────────────────
# ── Part. II ───────────────────────────────────────────────────────────────────
# ───────────────────────────────────────────────────────────────────────────────

surface = []

for expiry in df_calls.index:

    T = (datetime.strptime(expiry, "%Y-%m-%d") - date).days / 365

    if T < 7/365:   # exclude short expiries (low liquidity)
        continue
    for strike in df_calls.columns:
        mid = df_calls.loc[expiry, strike]
        iv = implied_vol(mid, S0, strike, T, r)
        k = np.log(strike / S0)
        surface.append({
            "tau": T,
            "k": k,
            "iv": iv
        })

surface_df = pd.DataFrame(surface)
k_grid = np.linspace(surface_df["k"].min(), surface_df["k"].max(), 80)
tau_grid = np.linspace(surface_df["tau"].min(), surface_df["tau"].max(), 80)
K, T = np.meshgrid(k_grid, tau_grid)
IV = griddata(
    (surface_df["k"], surface_df["tau"]),
    surface_df["iv"],
    (K, T),
    # method="linear"
    method="cubic"
)

fig = plt.figure(figsize=(10, 9))
ax = fig.add_axes([-0.02, 0.0, 1, 1], projection='3d')

ax.plot_surface(K, T, IV,  cmap="viridis")

ax.set_xlabel("Log-moneyness k")
ax.set_ylabel(r"Expiration $\tau$")
ax.zaxis.set_rotate_label(False)
ax.set_zlabel("Implied vol.", rotation=-90)


ax.view_init(elev=25, azim=-55)
plt.margins(0)

plt.show()
