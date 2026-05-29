"""
Chapter 5 — Markovian Approximations for Rough Bergomi
=======================================================
Generates all figures for Chapter 5 of the thesis.

Figures produced:
  fig5_kernel.png        — Kernel approximation quality vs d
  fig5_vol_paths.png     — Volatility paths: direct vs multi-factor
  fig5_speed.png         — Speed benchmark: O(N²) vs O(dN)
  fig5_iv_smile.png      — IV smile: exact rBergomi vs d-factor approximation
  fig5_iv_real.png       — Multi-factor model vs real SPX market data

Usage:
  python chapter5_figures.py

Requirements:
  pip install numpy scipy matplotlib yfinance --break-system-packages
"""

import numpy as np
from scipy.optimize import nnls, brentq
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import warnings
import os

warnings.filterwarnings("ignore")

# ─── Output directory ────────────────────────────────────────────────────────
# Works whether run as a script (python chapter5_figures.py) or interactively
try:
    OUTPUT_DIR = "/Users/luca/Desktop/EDHEC/2A/UNICA/Mémoire/"
except NameError:
    # __file__ is undefined in notebooks / interactive sessions → use cwd
    OUTPUT_DIR = os.getcwd() + "/"

# ─── Plot styling ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "figure.dpi": 150,
    "lines.linewidth": 1.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})
BLUE   = "#003E74"
RED    = "#BE1E2D"
GREEN  = "#006E50"
ORANGE = "#E67300"
PURPLE = "#660099"
COLORS = [BLUE, RED, GREEN, ORANGE, PURPLE]


# ============================================================
#  SECTION 1 — KERNEL APPROXIMATION
# ============================================================

def fractional_kernel(t: np.ndarray, H: float) -> np.ndarray:
    """K(t) = t^{H - 1/2}  (fractional Bergomi kernel)."""
    return t ** (H - 0.5)


def fit_geometric_exponential(d: int, H: float, T: float = 1.0,
                               gamma_min: float = 1e-2,
                               gamma_max: float = 1e2,
                               n_points: int = 2000):
    """
    Approximate K(t) = t^{H-1/2} ≈ Σ_i c_i exp(-γ_i t)
    using a geometric grid of mean-reversion speeds (Bayer & Breneis, 2022)
    and non-negative least squares for the weights c_i.

    Geometric spacing: γ_i = γ_min · (γ_max/γ_min)^{(i-1)/(d-1)}
    This covers all time-scales uniformly on a log scale, giving
    super-polynomial convergence  ~exp(-c√d)  vs  O(d^{-αH})  for linear spacing.

    Returns
    -------
    gammas  : (d,)  mean-reversion speeds
    weights : (d,)  non-negative weights c_i
    """
    gammas = np.geomspace(gamma_min, gamma_max, d)

    # Build least-squares system on a fine time grid  [ε, T]
    t_grid = np.linspace(1e-4, T, n_points)

    # Design matrix  A[k, i] = exp(-γ_i · t_k)
    A = np.exp(-np.outer(t_grid, gammas))           # (n_points, d)

    # Target  b[k] = K(t_k)
    b = fractional_kernel(t_grid, H)

    # Non-negative least squares:  min ||A c - b||  s.t.  c ≥ 0
    weights, _ = nnls(A, b)
    return gammas, weights


# ─── Figure 5.1 ───────────────────────────────────────────────────────────────

def plot_kernel_approximation(H: float = 0.1, T: float = 1.0):
    """
    Left panel : fractional kernel vs exponential-sum approximation for d=2,4,8,16
    Right panel: mean relative error vs d  (convergence curve)
    """
    t_fine = np.linspace(1e-4, T, 3000)
    K_exact = fractional_kernel(t_fine, H)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # ── Left: visual comparison ──
    ax = axes[0]
    ax.plot(t_fine, K_exact, "k--", linewidth=1.8, zorder=6,
            label=r"Exact: $t^{H-1/2}$")
    for j, d in enumerate([2, 4, 8, 16]):
        gammas, weights = fit_geometric_exponential(d, H, T)
        K_approx = np.exp(-np.outer(t_fine, gammas)) @ weights
        ax.plot(t_fine, K_approx, "--", color=COLORS[j], linewidth=1.6,
                label=f"$d = {d}$")
    ax.set_xlabel(r"Time lag $\tau = t - s$")
    ax.set_ylabel(r"$K(\tau)$")
    ax.set_title(f"Fractional Kernel Approximation  ($H = {H}$)")
    ax.legend(loc="upper right")
    ax.set_xlim(0, T)

    # ── Right: convergence ──
    ax = axes[1]
    d_range = list(range(2, 26))
    errors = []
    for d in d_range:
        gammas, weights = fit_geometric_exponential(d, H, T)
        K_approx = np.exp(-np.outer(t_fine, gammas)) @ weights
        # Mean relative L2 error
        err = np.sqrt(np.mean((K_approx - K_exact) ** 2)) / np.sqrt(np.mean(K_exact ** 2))
        errors.append(err)
    ax.semilogy(d_range, errors, "o-", color=BLUE, markersize=5, linewidth=1.8,
                label=r"Geometric spacing  $\sim e^{-c\sqrt{d}}$")
    ax.set_xlabel("Number of factors $d$")
    ax.set_ylabel("Relative $L^2$ error")
    ax.set_title("Convergence of Kernel Approximation")
    ax.legend()

    plt.tight_layout()
    return fig


# ============================================================
#  SECTION 2 — SIMULATION ALGORITHMS
# ============================================================

def simulate_direct(H: float, eta: float, rho: float,
                    xi0_func, T: float, N: int, M: int,
                    seed: int = 42):
    """
    Direct O(N²) rough Bergomi simulation via Euler discretization
    of the Volterra integral.

      Ŵ^H_{t_n} ≈ Σ_{k=0}^{n-1}  (t_n - t_k)^{H-1/2} · ΔW^(2)_k

    Returns: S (M, N+1), V (M, N+1), t (N+1,)
    """
    rng = np.random.default_rng(seed)
    dt  = T / N
    t   = np.linspace(0.0, T, N + 1)

    # Brownian increments
    Z1  = rng.standard_normal((M, N))
    Z2  = rng.standard_normal((M, N))
    dW2 = np.sqrt(dt) * Z1                                      # vol driver
    dW1 = rho * dW2 + np.sqrt(1.0 - rho**2) * np.sqrt(dt) * Z2 # price driver

    # Kernel weights  κ_j = (j · dt)^{H-1/2}
    kappa = np.array([(j * dt) ** (H - 0.5) for j in range(1, N + 1)])

    S       = np.empty((M, N + 1))
    V       = np.zeros((M, N + 1))
    W_tilde = np.zeros((M, N + 1))
    S[:, 0] = 100.0
    V[:, 0] = xi0_func(0.0)

    for n in range(1, N + 1):
        # Ŵ^H_{t_n} = Σ_{k=0}^{n-1}  κ_{n-k} · dW2_k
        W_tilde[:, n] = dW2[:, :n] @ kappa[n - 1::-1]    # O(n) per step
        xi_n = xi0_func(t[n])
        V[:, n] = xi_n * np.exp(eta * W_tilde[:, n]
                                - 0.5 * eta**2 * t[n] ** (2.0 * H))
        V_pos = np.maximum(V[:, n], 0.0)
        S[:, n] = S[:, n - 1] * np.exp(
            -0.5 * V_pos * dt + np.sqrt(V_pos) * dW1[:, n - 1]
        )

    return S, V, t


def simulate_multifactor(H: float, eta: float, rho: float,
                          xi0_func, T: float, N: int, M: int,
                          d: int = 8, seed: int = 42,
                          gamma_min: float = 1e-2,
                          gamma_max: float = 1e2):
    """
    O(d·N) multi-factor Markovian approximation of rough Bergomi.

    Ŵ^H_t ≈ Σ_i c_i Y^(i)_t

    where each OU factor satisfies the exact discrete recursion:
        Y^(i)_{n+1} = e^{-γ_i Δt} · Y^(i)_n  +  σ_i · Z_n

    with  σ_i = √[(1 − e^{−2γ_i Δt}) / (2γ_i)]
    and Z_n ~ N(0,1) is the SAME for all factors (shared Brownian driver).

    Returns: S (M, N+1), V (M, N+1), t (N+1,), W_approx (M, N+1)
    """
    rng = np.random.default_rng(seed)
    dt  = T / N
    t   = np.linspace(0.0, T, N + 1)

    # Fit the kernel approximation
    gammas, weights = fit_geometric_exponential(d, H, T, gamma_min, gamma_max)

    # Precompute OU coefficients
    decay     = np.exp(-gammas * dt)                           # (d,)
    noise_std = np.sqrt((1.0 - np.exp(-2.0 * gammas * dt))
                        / (2.0 * gammas))                      # (d,)

    # Random draws
    Z_vol   = rng.standard_normal((M, N))    # common vol-driver innovation
    Z_price = rng.standard_normal((M, N))    # independent price innovation

    Y        = np.zeros((M, d))              # OU factor state
    W_approx = np.zeros((M, N + 1))         # approximated Ŵ^H
    S        = np.empty((M, N + 1))
    V        = np.zeros((M, N + 1))
    S[:, 0]  = 100.0
    V[:, 0]  = xi0_func(0.0)

    for n in range(N):
        # ── OU update (exact marginal, shared Z for all factors)
        # Y^(i) ← e^{-γ_i Δt} Y^(i)  +  σ_i · Z_n
        Y = decay[None, :] * Y + noise_std[None, :] * Z_vol[:, n, None]  # (M, d)

        # ── Approximated rough Bergomi process
        W_hat = Y @ weights                                     # (M,)
        W_approx[:, n + 1] = W_hat

        # ── Variance
        xi_n = xi0_func(t[n + 1])
        V_t  = xi_n * np.exp(eta * W_hat
                             - 0.5 * eta**2 * t[n + 1] ** (2.0 * H))
        V[:, n + 1] = V_t
        V_pos = np.maximum(V_t, 0.0)

        # ── Correlated price increment
        dW1 = (rho * np.sqrt(dt) * Z_vol[:, n]
               + np.sqrt(1.0 - rho**2) * np.sqrt(dt) * Z_price[:, n])
        S[:, n + 1] = S[:, n] * np.exp(-0.5 * V_pos * dt
                                        + np.sqrt(V_pos) * dW1)

    return S, V, t, W_approx


# ─── Figure 5.2 ───────────────────────────────────────────────────────────────

def plot_vol_paths(H=0.1, eta=1.9, rho=-0.7, T=1.0, N=300, M_plot=200, seed=42):
    """
    Left : Direct O(N²) rough Bergomi volatility paths
    Right: Mean path — direct vs multi-factor approximation (d = 4, 8, 16)
    """
    xi0 = lambda t_: np.full_like(np.asarray(t_, dtype=float), 0.04)

    S_d, V_d, t_arr = simulate_direct(H, eta, rho, xi0, T, N, M_plot, seed)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # ── Left: individual paths ──
    ax = axes[0]
    for i in range(min(20, M_plot)):
        ax.plot(t_arr, np.sqrt(V_d[i, :]) * 100, color=BLUE,
                alpha=0.3, linewidth=0.6)
    ax.plot(t_arr, np.sqrt(np.mean(V_d, axis=0)) * 100,
            color=BLUE, linewidth=2.5, label="Mean")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Instantaneous Volatility $\sqrt{V_t}$ (%)")
    ax.set_title(r"Rough Bergomi — Direct Simulation $O(N^2)$")
    ax.legend()

    # ── Right: mean-path comparison ──
    ax = axes[1]
    ax.plot(t_arr, np.sqrt(np.mean(V_d, axis=0)) * 100,
            "k-", linewidth=2.8, zorder=6, label="Direct (reference)")

    for j, d_val in enumerate([4, 8, 16]):
        _, V_mf, t_mf, _ = simulate_multifactor(
            H, eta, rho, xi0, T, N, M_plot, d=d_val, seed=seed
        )
        ax.plot(t_mf, np.sqrt(np.mean(V_mf, axis=0)) * 100,
                "--", color=COLORS[j], linewidth=1.8, label=f"$d = {d_val}$")

    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"$\mathbb{E}[\sqrt{V_t}]$ (%)")
    ax.set_title("Multi-Factor Approximation — Mean Volatility Path")
    ax.legend()

    plt.tight_layout()
    return fig


# ============================================================
#  SECTION 3 — SPEED BENCHMARK
# ============================================================

def speed_benchmark(H=0.1, eta=1.9, rho=-0.7, T=1.0, M=500):
    """
    Measure simulation time for:
      - direct O(N²) rough Bergomi
      - multi-factor with d = 4, 8, 16
    across N = 50, 100, 200, 500, 1000.
    """
    xi0 = lambda t_: np.full_like(np.asarray(t_, dtype=float), 0.04)
    N_values = [50, 100, 200, 500, 1000]

    times_direct = []
    times_mf     = {d: [] for d in [4, 8, 16]}

    print("  Benchmarking — please wait...")
    for N in N_values:
        t0 = time.perf_counter()
        simulate_direct(H, eta, rho, xi0, T, N, M, seed=0)
        times_direct.append(time.perf_counter() - t0)

        for d in [4, 8, 16]:
            t0 = time.perf_counter()
            simulate_multifactor(H, eta, rho, xi0, T, N, M, d=d, seed=0)
            times_mf[d].append(time.perf_counter() - t0)

        print(f"    N = {N:5d} done")

    return N_values, times_direct, times_mf


def plot_speed_benchmark(N_values, times_direct, times_mf, M=500):
    """Figure 5.3 — log-log plot of simulation times."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.loglog(N_values, times_direct, "o-", color=RED, linewidth=2,
              markersize=7, label=r"Direct $O(N^2)$")
    for j, (d, times) in enumerate(times_mf.items()):
        ax.loglog(N_values, times, "s--", color=COLORS[j], linewidth=1.7,
                  markersize=6, label=rf"Multi-factor $d={d}$, $O(dN)$")

    # Reference slope lines
    N_arr = np.array(N_values, dtype=float)
    c2 = times_direct[-1] / N_arr[-1] ** 2
    c1 = times_mf[4][-1] / N_arr[-1]
    ax.loglog(N_arr, c2 * N_arr**2, ":", color="gray",  linewidth=1.2,
              label="slope $N^2$")
    ax.loglog(N_arr, c1 * N_arr,    ":", color="black", linewidth=1.2,
              label="slope $N$")

    ax.set_xlabel("Number of time steps $N$")
    ax.set_ylabel("Simulation time (seconds)")
    ax.set_title(f"Simulation Time: Direct vs Multi-Factor  ($M = {M}$ paths)")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    return fig


# ============================================================
#  SECTION 4 — OPTION PRICING & IMPLIED VOLATILITY
# ============================================================

def bs_call(S0: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """Black-Scholes call price."""
    if sigma <= 1e-10 or T <= 0:
        return max(S0 - K, 0.0)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def implied_vol(price: float, S0: float, K: float, T: float,
                r: float = 0.0) -> float:
    """Invert Black-Scholes for implied volatility via Brent's method."""
    intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-10:
        return np.nan
    try:
        return brentq(lambda s: bs_call(S0, K, T, s, r) - price,
                      1e-6, 5.0, xtol=1e-8, maxiter=100)
    except Exception:
        return np.nan


def mc_call_price(S_paths: np.ndarray, K: float, r: float = 0.0,
                  T: float = 1.0) -> float:
    """Monte Carlo call price from simulated terminal prices."""
    return np.exp(-r * T) * np.mean(np.maximum(S_paths[:, -1] - K, 0.0))


def iv_smile_from_paths(S_paths: np.ndarray, S0: float, T: float,
                         n_strikes: int = 15, r: float = 0.0,
                         k_range: float = 0.4):
    """
    Compute the IV smile (k, σ_BS) from Monte Carlo paths.
    k = log(K/F) is log-moneyness, F = S0 e^{rT}.
    """
    F = S0 * np.exp(r * T)
    k_grid = np.linspace(-k_range, k_range, n_strikes)
    K_grid = F * np.exp(k_grid)
    iv_arr = np.array([
        implied_vol(mc_call_price(S_paths, K, r, T), S0, K, T, r)
        for K in K_grid
    ])
    return k_grid, iv_arr


# ─── Figure 5.4 ───────────────────────────────────────────────────────────────

def plot_iv_comparison(H=0.1, eta=1.9, rho=-0.7, T_maturities=None,
                        M=30_000, seed=42):
    """
    Compare IV smiles: direct O(N²) vs d-factor approximation.
    One panel per maturity.
    """
    if T_maturities is None:
        T_maturities = [0.1, 0.25, 0.5, 1.0]

    xi0 = lambda t_: np.full_like(np.asarray(t_, dtype=float), 0.04)
    S0  = 100.0

    fig, axes = plt.subplots(1, len(T_maturities), figsize=(15, 4.8),
                              sharey=False)

    for j, T in enumerate(T_maturities):
        ax   = axes[j]
        N    = max(100, int(T * 500))

        print(f"    T = {T:.2f}  (N = {N}) ...")

        # Direct reference
        S_d, _, _ = simulate_direct(H, eta, rho, xi0, T, N, M, seed)
        k_d, iv_d = iv_smile_from_paths(S_d, S0, T)
        ax.plot(k_d, iv_d * 100, "k-", linewidth=2.5, zorder=6, label="Direct")

        # Multi-factor
        for i, d_val in enumerate([4, 8, 16]):
            S_mf, _, _, _ = simulate_multifactor(
                H, eta, rho, xi0, T, N, M, d=d_val, seed=seed
            )
            k_mf, iv_mf = iv_smile_from_paths(S_mf, S0, T)
            ax.plot(k_mf, iv_mf * 100, "--", color=COLORS[i],
                    linewidth=1.6, label=f"$d = {d_val}$")

        ax.set_title(f"$T = {T}$y")
        ax.set_xlabel("Log-moneyness $k$")
        if j == 0:
            ax.set_ylabel("Implied Volatility (%)")
        ax.legend(fontsize=8)

    plt.suptitle(
        rf"IV Smile: Direct vs Multi-Factor  ($H={H},\;\eta={eta},\;\rho={rho}$)",
        y=1.01
    )
    plt.tight_layout()
    return fig


# ============================================================
#  SECTION 5 — REAL SPX DATA
# ============================================================

def fetch_spx_options():
    """
    Fetch SPX spot price and option chain from Yahoo Finance.
    Returns (S0, options_dict) where options_dict maps maturity_str → DataFrame.
    """
    try:
        import yfinance as yf
    except ImportError:
        print("  [!] yfinance not installed. Run: pip install yfinance")
        return None, None

    print("  Fetching SPX options data from Yahoo Finance...")
    try:
        spx   = yf.Ticker("^SPX")
        hist  = spx.history(period="2d")
        S0    = float(hist["Close"].iloc[-1])
        print(f"  SPX spot: {S0:.1f}")

        exps = spx.options              # list of expiry strings
        options_data = {}

        # Take the first 5 available maturities
        for exp in exps[:5]:
            try:
                chain = spx.option_chain(exp)
                calls = chain.calls.copy()
                # Basic filters
                calls = calls[calls["volume"].fillna(0) > 5]
                calls = calls[calls["bid"] > 0]
                calls = calls[calls["ask"] > 0]
                calls["mid"] = (calls["bid"] + calls["ask"]) / 2.0
                if len(calls) > 5:
                    options_data[exp] = calls
            except Exception:
                pass

        if not options_data:
            print("  [!] No options data retrieved.")
            return None, None

        print(f"  Retrieved data for {len(options_data)} maturities.")
        return S0, options_data
    except Exception as e:
        print(f"  [!] Could not fetch live data: {e}")
        return None, None


def market_iv_smile(calls_df, S0: float, T: float, r: float = 0.05,
                     n_keep: int = 20):
    """
    Extract (log-moneyness, implied vol) pairs from a calls DataFrame.
    Keeps options near the money (|k| < 0.5).
    """
    F = S0 * np.exp(r * T)
    records = []
    for _, row in calls_df.iterrows():
        K   = float(row["strike"])
        mid = float(row["mid"])
        k   = np.log(K / F)
        if abs(k) > 0.5:
            continue
        iv = implied_vol(mid, S0, K, T, r)
        if np.isfinite(iv) and 0.02 < iv < 2.0:
            records.append((k, iv))
    if not records:
        return np.array([]), np.array([])
    records.sort()
    k_arr  = np.array([r[0] for r in records])
    iv_arr = np.array([r[1] for r in records])
    return k_arr, iv_arr


def compute_years_to_expiry(exp_str: str) -> float:
    """Convert 'YYYY-MM-DD' expiry string to years from today."""
    from datetime import date
    today = date.today()
    exp   = date.fromisoformat(exp_str)
    return max((exp - today).days / 365.25, 1e-3)


def calibrate_xi0(market_iv_atm: float) -> callable:
    """
    Flat forward variance curve ξ₀(t) = σ²_ATM  (simplest calibration).
    In a full calibration one would fit a term-structure.
    """
    var_atm = market_iv_atm ** 2
    return lambda t_: np.full_like(np.asarray(t_, dtype=float), var_atm)


def plot_iv_real_data(H=0.1, eta=1.9, rho=-0.7, M=30_000, seed=42,
                       r: float = 0.05):
    """
    Figure 5.5 — Rough Bergomi (d-factor approximation) vs real SPX market IV.

    Steps:
      1. Fetch SPX options data.
      2. Calibrate ξ₀ to the ATM market vol.
      3. Simulate d = 8 multi-factor paths.
      4. Compare IV smiles.
    """
    S0, options_data = fetch_spx_options()
    if S0 is None:
        print("  [!] Skipping real-data figure (no data available).")
        return None

    # Pick up to 3 maturities with enough data
    selected = []
    for exp_str, calls_df in options_data.items():
        T  = compute_years_to_expiry(exp_str)
        if T < 0.04 or T > 2.0:
            continue
        k_mkt, iv_mkt = market_iv_smile(calls_df, S0, T, r)
        if len(k_mkt) < 5:
            continue
        selected.append((T, exp_str, k_mkt, iv_mkt))
        if len(selected) == 3:
            break

    if not selected:
        print("  [!] No suitable maturities found in options data.")
        return None

    ncols = len(selected)
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5.0))
    if ncols == 1:
        axes = [axes]

    for ax, (T, exp_str, k_mkt, iv_mkt) in zip(axes, selected):
        # Calibrate ξ₀ to ATM market vol
        # Find IV closest to ATM (k ≈ 0)
        atm_idx  = np.argmin(np.abs(k_mkt))
        xi0_func = calibrate_xi0(iv_mkt[atm_idx])

        N = max(100, int(T * 500))
        print(f"    Simulating  T = {T:.3f}y  (exp {exp_str})  N = {N} ...")

        # Multi-factor d=8
        S_mf, _, _, _ = simulate_multifactor(
            H, eta, rho, xi0_func, T, N, M, d=8, seed=seed
        )
        k_mod, iv_mod = iv_smile_from_paths(S_mf, S0, T,
                                              k_range=max(abs(k_mkt).max(), 0.2))

        # Plot
        ax.plot(k_mkt, iv_mkt * 100, "o", color=RED, markersize=5,
                zorder=6, label="SPX market")
        ax.plot(k_mod, iv_mod * 100, "-", color=BLUE, linewidth=2.0,
                label=r"rBergomi $d=8$")

        ax.set_title(f"Maturity: {exp_str}  ($T \\approx {T:.2f}$y)")
        ax.set_xlabel("Log-moneyness $k = \\ln(K/F)$")
        ax.set_ylabel("Implied Volatility (%)")
        ax.legend()

    plt.suptitle(
        rf"Rough Bergomi ($d=8$) vs SPX Market  —  $H={H},\;\eta={eta},\;\rho={rho}$",
        y=1.02
    )
    plt.tight_layout()
    return fig


# ============================================================
#  MAIN — GENERATE ALL FIGURES
# ============================================================

def main():
    # Parameters
    H   = 0.1
    eta = 1.9
    rho = -0.7

    print("=" * 60)
    print("  Chapter 5 — Generating all figures")
    print("=" * 60)

    # ── Figure 5.1: Kernel approximation ──────────────────────────
    print("\n[1/5]  Kernel approximation ...")
    fig1 = plot_kernel_approximation(H=H)
    path1 = OUTPUT_DIR + "fig5_kernel.png"
    fig1.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig1)
    print(f"  Saved → {path1}")

    # ── Figure 5.2: Volatility paths ──────────────────────────────
    print("\n[2/5]  Volatility paths ...")
    fig2 = plot_vol_paths(H=H, eta=eta, rho=rho, N=300, M_plot=300)
    path2 = OUTPUT_DIR + "fig5_vol_paths.png"
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  Saved → {path2}")

    # ── Figure 5.3: Speed benchmark ────────────────────────────────
    print("\n[3/5]  Speed benchmark  (this takes ~60s) ...")
    N_vals, t_direct, t_mf = speed_benchmark(M=500)
    fig3 = plot_speed_benchmark(N_vals, t_direct, t_mf, M=500)
    path3 = OUTPUT_DIR + "fig5_speed.png"
    fig3.savefig(path3, dpi=150, bbox_inches="tight")
    plt.close(fig3)
    print(f"  Saved → {path3}")

    # ── Figure 5.4: IV smile comparison ───────────────────────────
    print("\n[4/5]  IV smile comparison  (M = 30 000 paths) ...")
    fig4 = plot_iv_comparison(H=H, eta=eta, rho=rho,
                               T_maturities=[0.1, 0.25, 0.5, 1.0],
                               M=30_000)
    path4 = OUTPUT_DIR + "fig5_iv_smile.png"
    fig4.savefig(path4, dpi=150, bbox_inches="tight")
    plt.close(fig4)
    print(f"  Saved → {path4}")

    # ── Figure 5.5: Real SPX data ──────────────────────────────────
    print("\n[5/5]  Real SPX market data ...")
    fig5 = plot_iv_real_data(H=H, eta=eta, rho=rho, M=30_000)
    if fig5 is not None:
        path5 = OUTPUT_DIR + "fig5_iv_real.png"
        fig5.savefig(path5, dpi=150, bbox_inches="tight")
        plt.close(fig5)
        print(f"  Saved → {path5}")

    print("\n" + "=" * 60)
    print("  All figures generated successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
