"""
Vasicek interest rate model: pricing caps and floors.

Standalone script version of notebooks/vasicek_caps_floors.ipynb. It is assembled
from the exact code in that notebook, so the numbers match. Running it reproduces
every numerical result on the console and writes all figures to ../figures.

    python src/vasicek_caps_floors.py
"""
import os
import matplotlib
matplotlib.use("Agg")   # headless: save figures instead of opening windows

_HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(_HERE, "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)



# ====================================================================
# Pricing Interest Rate Caps and Floors with the Vasicek Model
# ====================================================================


# ====================================================================
# 1. Introduction and literature review
# ====================================================================


# ====================================================================
# 2. Mathematical framework
# ====================================================================


# ====================================================================
# 3. Model implementation
# ====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize
from dataclasses import dataclass


# Reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

# Plot style
plt.rcParams.update({
    "figure.figsize": (9, 5),
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "legend.frameon": False,
})

BLUE, RED, GREEN, ORANGE = "#1f4e79", "#c0392b", "#1e8449", "#e67e22"
print("Libraries loaded. NumPy", np.__version__)

@dataclass
class VasicekModel:
    """One factor Vasicek short rate model: dr = kappa*(theta - r)*dt + sigma*dW."""
    kappa: float   # speed of mean reversion
    theta: float   # long run mean level
    sigma: float   # volatility of the short rate
    r0: float      # short rate at valuation time (t = 0)

    # ----- conditional moments over a horizon tau, from a starting rate -----
    def cond_mean(self, tau, r_start=None):
        r_start = self.r0 if r_start is None else r_start
        return r_start * np.exp(-self.kappa * tau) + self.theta * (1 - np.exp(-self.kappa * tau))

    def cond_var(self, tau):
        return (self.sigma ** 2 / (2 * self.kappa)) * (1 - np.exp(-2 * self.kappa * tau))

    def stationary_mean(self):
        return self.theta

    def stationary_std(self):
        return self.sigma / np.sqrt(2 * self.kappa)

    # ----- affine bond price building blocks -----
    def _B(self, tau):
        return (1 - np.exp(-self.kappa * tau)) / self.kappa

    def _A(self, tau):
        B = self._B(tau)
        t1 = (self.theta - self.sigma ** 2 / (2 * self.kappa ** 2)) * (B - tau)
        t2 = (self.sigma ** 2 / (4 * self.kappa)) * B ** 2
        return np.exp(t1 - t2)

    def zcb_price(self, tau, r=None):
        """Price at t=0 of a zero coupon bond maturing in tau years, given short rate r."""
        r = self.r0 if r is None else r
        return self._A(tau) * np.exp(-self._B(tau) * r)

    def spot_rate(self, tau, r=None):
        """Continuously compounded yield for maturity tau."""
        r = self.r0 if r is None else r
        return -np.log(self.zcb_price(tau, r)) / tau

    # ----- path simulation -----
    def simulate(self, T, n_steps, n_paths, r0=None, method="exact", generator=None):
        """Simulate short rate paths on a uniform grid over [0, T]."""
        r0 = self.r0 if r0 is None else r0
        gen = np.random.default_rng() if generator is None else generator
        dt = T / n_steps
        times = np.linspace(0.0, T, n_steps + 1)
        paths = np.empty((n_paths, n_steps + 1))
        paths[:, 0] = r0
        z = gen.standard_normal((n_paths, n_steps))
        if method == "exact":
            e = np.exp(-self.kappa * dt)
            cond_sd = np.sqrt(self.sigma ** 2 * (1 - e ** 2) / (2 * self.kappa))
            for k in range(n_steps):
                paths[:, k + 1] = paths[:, k] * e + self.theta * (1 - e) + cond_sd * z[:, k]
        else:  # Euler Maruyama
            for k in range(n_steps):
                paths[:, k + 1] = (paths[:, k]
                                   + self.kappa * (self.theta - paths[:, k]) * dt
                                   + self.sigma * np.sqrt(dt) * z[:, k])
        return times, paths

    # ----- European options on zero coupon bonds (valuation at t = 0) -----
    def _sigma_P(self, T_opt, S_bond):
        B_TS = (1 - np.exp(-self.kappa * (S_bond - T_opt))) / self.kappa
        return self.sigma * B_TS * np.sqrt((1 - np.exp(-2 * self.kappa * T_opt)) / (2 * self.kappa))

    def zbc_price(self, T_opt, S_bond, K, r=None):
        """European call on a zero coupon bond. Expiry T_opt, bond matures S_bond > T_opt."""
        r = self.r0 if r is None else r
        P_T, P_S = self.zcb_price(T_opt, r), self.zcb_price(S_bond, r)
        sP = self._sigma_P(T_opt, S_bond)
        d1 = np.log(P_S / (K * P_T)) / sP + 0.5 * sP
        d2 = d1 - sP
        return P_S * norm.cdf(d1) - K * P_T * norm.cdf(d2)

    def zbp_price(self, T_opt, S_bond, K, r=None):
        """European put on a zero coupon bond."""
        r = self.r0 if r is None else r
        P_T, P_S = self.zcb_price(T_opt, r), self.zcb_price(S_bond, r)
        sP = self._sigma_P(T_opt, S_bond)
        d1 = np.log(P_S / (K * P_T)) / sP + 0.5 * sP
        d2 = d1 - sP
        return K * P_T * norm.cdf(-d2) - P_S * norm.cdf(-d1)


# Base case parameters used throughout the pricing sections.
base = VasicekModel(kappa=0.30, theta=0.03, sigma=0.01, r0=0.025)
print("Base case model:")
print(f"  kappa = {base.kappa:.2f}   (mean reversion speed)")
print(f"  theta = {base.theta:.2%}   (long run mean)")
print(f"  sigma = {base.sigma:.2%}   (volatility)")
print(f"  r0    = {base.r0:.2%}   (initial short rate)")
print(f"  stationary std of the short rate = {base.stationary_std():.3%}")


# ====================================================================
# 3.1 Simulated short rate paths
# ====================================================================

T, n_steps, n_paths = 5.0, 500, 20
times, paths = base.simulate(T, n_steps, n_paths, method="exact",
                             generator=np.random.default_rng(SEED))

mean_curve = base.cond_mean(times)
sd_curve = np.sqrt(base.cond_var(np.maximum(times, 1e-12)))

fig, ax = plt.subplots()
ax.plot(times, paths.T, lw=0.8, alpha=0.55)
ax.plot(times, mean_curve, color="black", lw=2.2, label="conditional mean")
ax.fill_between(times, mean_curve - 2 * sd_curve, mean_curve + 2 * sd_curve,
                color="grey", alpha=0.18, label="mean +/- 2 std")
ax.axhline(base.theta, color=RED, ls="--", lw=1.3, label=f"long run mean {base.theta:.1%}")
ax.set_title("Vasicek short rate: 20 simulated paths")
ax.set_xlabel("time (years)")
ax.set_ylabel("short rate")
ax.legend(loc="upper left", ncol=2)
plt.savefig(os.path.join(FIG_DIR, '01_short_rate_paths.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 3.2 Mean reversion from different starting points
# ====================================================================

starts = [0.06, 0.045, 0.025, 0.005]
half_life = np.log(2) / base.kappa

fig, ax = plt.subplots()
for i, r_init in enumerate(starts):
    tt, p = base.simulate(12, 1200, 1, r0=r_init, method="exact",
                          generator=np.random.default_rng(100 + i))
    col = plt.cm.viridis(i / len(starts))
    ax.plot(tt, p[0], lw=1.0, alpha=0.85, color=col)
    ax.plot(tt, base.cond_mean(tt, r_start=r_init), ls="--", lw=1.6,
            color=col, label=f"start {r_init:.1%}")
ax.axhline(base.theta, color=RED, lw=1.5, label=f"long run mean {base.theta:.1%}")
ax.set_title(f"Mean reversion from different starts (half life {half_life:.2f} yrs)")
ax.set_xlabel("time (years)")
ax.set_ylabel("short rate")
ax.legend(loc="upper right", ncol=2)
plt.savefig(os.path.join(FIG_DIR, '02_mean_reversion.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 3.3 Stationary distribution
# ====================================================================

T_long = 40.0
_, p_long = base.simulate(T_long, 960, 20000, method="exact",
                          generator=np.random.default_rng(7))
terminal = p_long[:, -1]

xs = np.linspace(terminal.min(), terminal.max(), 300)
pdf = norm.pdf(xs, loc=base.stationary_mean(), scale=base.stationary_std())

fig, ax = plt.subplots()
ax.hist(terminal, bins=60, density=True, color=BLUE, alpha=0.55,
        label="simulated terminal rate")
ax.plot(xs, pdf, color=RED, lw=2.2, label="theoretical stationary pdf")
ax.axvline(base.theta, color="black", ls="--", lw=1.2, label=f"theta {base.theta:.1%}")
ax.set_title("Stationary distribution of the short rate")
ax.set_xlabel("short rate")
ax.set_ylabel("density")
ax.legend()
plt.savefig(os.path.join(FIG_DIR, '03_stationary_distribution.png'), dpi=150, bbox_inches='tight')
plt.close('all')

print(f"Simulated mean {terminal.mean():.4%} vs theory {base.stationary_mean():.4%}")
print(f"Simulated std  {terminal.std():.4%} vs theory {base.stationary_std():.4%}")


# ====================================================================
# 4. Term structure of interest rates
# ====================================================================

maturities = np.linspace(0.05, 30, 300)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

for r_init in [0.005, 0.015, 0.025, 0.035, 0.05]:
    yields = np.array([base.spot_rate(tau, r_init) for tau in maturities])
    axes[0].plot(maturities, yields, lw=1.8, label=f"r0 = {r_init:.1%}")
axes[0].axhline(base.theta, color="black", ls="--", lw=1.1, label="theta")
axes[0].set_title("Yield curve for different short rates")
axes[0].set_xlabel("maturity (years)")
axes[0].set_ylabel("continuously compounded yield")
axes[0].legend()

prices = np.array([base.zcb_price(tau) for tau in maturities])
axes[1].plot(maturities, prices, lw=2.2, color=BLUE)
axes[1].set_title(f"Zero coupon bond prices (r0 = {base.r0:.1%})")
axes[1].set_xlabel("maturity (years)")
axes[1].set_ylabel("price of 1 unit face value")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '04_yield_curve.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 5. Pricing caps and floors
# ====================================================================

def caplet_price(model, reset, payment, cap_rate, notional=1.0):
    delta = payment - reset
    X = 1.0 / (1.0 + cap_rate * delta)
    return notional * (1.0 + cap_rate * delta) * model.zbp_price(reset, payment, X)

def floorlet_price(model, reset, payment, floor_rate, notional=1.0):
    delta = payment - reset
    X = 1.0 / (1.0 + floor_rate * delta)
    return notional * (1.0 + floor_rate * delta) * model.zbc_price(reset, payment, X)

def tenor_schedule(maturity, freq):
    """Uniform tenor dates 0, 1/freq, ..., maturity (years)."""
    return np.linspace(0.0, maturity, int(round(maturity * freq)) + 1)

def cap_floor_price(model, schedule, strike, notional=1.0, kind="cap"):
    """Price a cap or floor. Periods with reset <= 0 are already fixed and skipped."""
    total, rows = 0.0, []
    for i in range(len(schedule) - 1):
        reset, payment = schedule[i], schedule[i + 1]
        if reset <= 1e-12:
            continue
        if kind == "cap":
            v = caplet_price(model, reset, payment, strike, notional)
        else:
            v = floorlet_price(model, reset, payment, strike, notional)
        total += v
        rows.append((round(reset, 4), round(payment, 4), v))
    return total, rows

def forward_swap_rate(model, schedule, notional=1.0):
    """ATM strike: the fixed rate that makes the underlying swap worth zero."""
    idx = [i for i in range(len(schedule) - 1) if schedule[i] > 1e-12]
    T1, Tn = schedule[idx[0]], schedule[idx[-1] + 1]
    num = model.zcb_price(T1) - model.zcb_price(Tn)
    annuity = sum((schedule[i + 1] - schedule[i]) * model.zcb_price(schedule[i + 1]) for i in idx)
    return num / annuity

def payer_swap_value(model, schedule, strike, notional=1.0):
    idx = [i for i in range(len(schedule) - 1) if schedule[i] > 1e-12]
    T1, Tn = schedule[idx[0]], schedule[idx[-1] + 1]
    float_leg = model.zcb_price(T1) - model.zcb_price(Tn)
    annuity = sum((schedule[i + 1] - schedule[i]) * model.zcb_price(schedule[i + 1]) for i in idx)
    return notional * (float_leg - strike * annuity)

print("Pricing functions ready.")

# Example: 5 year cap and floor, quarterly resets, 1,000,000 notional
N = 1_000_000
sched = tenor_schedule(maturity=5.0, freq=4)
atm = forward_swap_rate(base, sched)
K = 0.03

cap_val, cap_rows = cap_floor_price(base, sched, K, notional=N, kind="cap")
flr_val, flr_rows = cap_floor_price(base, sched, K, notional=N, kind="floor")

print(f"5Y quarterly cap and floor, notional = {N:,.0f}")
print(f"  ATM (forward swap) rate : {atm:.4%}")
print(f"  chosen strike           : {K:.4%}")
print(f"  cap value               : {cap_val:,.2f}")
print(f"  floor value             : {flr_val:,.2f}")

cap_df = pd.DataFrame(cap_rows, columns=["reset (yrs)", "payment (yrs)", "caplet value"])
cap_df["caplet value"] = cap_df["caplet value"].round(2)
print("\nPer caplet breakdown (first 8 of", len(cap_df), "):")
print(cap_df.head(8).to_string(index=False))


# ====================================================================
# 5.1 Cap and floor value across strikes
# ====================================================================

strikes = np.linspace(0.005, 0.06, 60)
cap_curve = np.array([cap_floor_price(base, sched, k, notional=N, kind="cap")[0] for k in strikes])
flr_curve = np.array([cap_floor_price(base, sched, k, notional=N, kind="floor")[0] for k in strikes])

fig, ax = plt.subplots()
ax.plot(strikes, cap_curve, color=BLUE, lw=2.2, label="cap")
ax.plot(strikes, flr_curve, color=RED, lw=2.2, label="floor")
ax.axvline(atm, color="black", ls="--", lw=1.3, label=f"ATM {atm:.2%}")
ax.set_title("Cap and floor value across strikes (5Y quarterly)")
ax.set_xlabel("strike rate")
ax.set_ylabel("value")
ax.legend()
plt.savefig(os.path.join(FIG_DIR, '05_cap_floor_vs_strike.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 5.2 Put call parity check
# ====================================================================

for test_K in [0.02, 0.03, 0.04]:
    c = cap_floor_price(base, sched, test_K, notional=N, kind="cap")[0]
    f = cap_floor_price(base, sched, test_K, notional=N, kind="floor")[0]
    swap = payer_swap_value(base, sched, test_K, notional=N)
    print(f"strike {test_K:.2%} | cap - floor = {c - f:>14,.4f} | "
          f"payer swap = {swap:>14,.4f} | diff = {abs(c - f - swap):.2e}")


# ====================================================================
# 5.3 How cap value scales with maturity
# ====================================================================

cap_mats = np.arange(1, 11)
vals = []
for m in cap_mats:
    s = tenor_schedule(m, freq=4)
    vals.append(cap_floor_price(base, s, K, notional=N, kind="cap")[0])

fig, ax = plt.subplots()
ax.bar(cap_mats, vals, color=BLUE, alpha=0.8)
ax.set_title(f"Cap value by maturity (strike {K:.1%}, quarterly)")
ax.set_xlabel("cap maturity (years)")
ax.set_ylabel("cap value")
plt.savefig(os.path.join(FIG_DIR, '06_cap_value_by_maturity.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 6. Monte Carlo validation
# ====================================================================

def mc_cap_floor(model, schedule, strike, notional=1.0, kind="cap",
                 steps_per_year=100, n_paths=120_000, seed=7, antithetic=True):
    """Monte Carlo price of a cap or floor with antithetic variates.
    Memory light: streams the random draws and stores only what is needed.
    When antithetic is on, n_paths is rounded down to an even number and the
    standard error is computed correctly over the antithetic pairs."""
    T_end = float(schedule[-1])
    n_steps = int(round(steps_per_year * T_end))
    dt = T_end / n_steps
    e = np.exp(-model.kappa * dt)
    cond_sd = np.sqrt(model.sigma ** 2 * (1 - e ** 2) / (2 * model.kappa))
    gen = np.random.default_rng(seed)

    periods = [(int(round(schedule[i] / dt)), int(round(schedule[i + 1] / dt)),
                schedule[i + 1] - schedule[i])
               for i in range(len(schedule) - 1) if schedule[i] > 1e-12]
    reset_steps = {p[0] for p in periods}
    pay_steps = {p[1] for p in periods}

    half = n_paths // 2
    m = 2 * half if antithetic else n_paths
    r = np.full(m, model.r0)
    integ = np.zeros(m)
    r_at, disc_at = {}, {}
    for k in range(1, n_steps + 1):
        if antithetic:
            zh = gen.standard_normal(half)
            z = np.concatenate([zh, -zh])        # each base path has a mirror path
        else:
            z = gen.standard_normal(m)
        r_new = r * e + model.theta * (1 - e) + cond_sd * z
        integ += 0.5 * (r + r_new) * dt          # trapezoidal integral of r
        r = r_new
        if k in reset_steps:
            r_at[k] = r.copy()
        if k in pay_steps:
            disc_at[k] = np.exp(-integ)

    payoff = np.zeros(m)
    for ri, pi, delta in periods:
        P = model.zcb_price(delta, r_at[ri])     # P(reset, payment) is a function of r(reset)
        L = (1.0 / delta) * (1.0 / P - 1.0)      # simply compounded rate fixed at reset
        intrinsic = np.maximum(L - strike, 0.0) if kind == "cap" else np.maximum(strike - L, 0.0)
        payoff += disc_at[pi] * notional * delta * intrinsic

    if antithetic:
        pair_avg = 0.5 * (payoff[:half] + payoff[half:])
        return pair_avg.mean(), pair_avg.std(ddof=1) / np.sqrt(half)
    return payoff.mean(), payoff.std(ddof=1) / np.sqrt(m)

mc_cap, se_cap = mc_cap_floor(base, sched, K, notional=N, kind="cap", n_paths=120_000, seed=7)
mc_flr, se_flr = mc_cap_floor(base, sched, K, notional=N, kind="floor", n_paths=120_000, seed=11)

print(f"CAP    closed form {cap_val:>12,.2f} | MC {mc_cap:>12,.2f} "
      f"| se {se_cap:>8,.2f} | 95% CI [{mc_cap-1.96*se_cap:,.2f}, {mc_cap+1.96*se_cap:,.2f}]")
print(f"FLOOR  closed form {flr_val:>12,.2f} | MC {mc_flr:>12,.2f} "
      f"| se {se_flr:>8,.2f} | 95% CI [{mc_flr-1.96*se_flr:,.2f}, {mc_flr+1.96*se_flr:,.2f}]")


# ====================================================================
# 6.1 Monte Carlo convergence
# ====================================================================

path_counts = [2_000, 8_000, 30_000, 80_000, 200_000]
est, err = [], []
for i, npth in enumerate(path_counts):
    m, s = mc_cap_floor(base, sched, K, notional=N, kind="cap", n_paths=npth, seed=100 + i)
    est.append(m); err.append(1.96 * s)

fig, ax = plt.subplots()
ax.errorbar(path_counts, est, yerr=err, fmt="o-", color=BLUE, capsize=4,
            lw=1.6, label="MC estimate (95% CI)")
ax.axhline(cap_val, color=RED, ls="--", lw=1.6, label=f"closed form {cap_val:,.0f}")
ax.set_xscale("log")
ax.set_title("Monte Carlo convergence for the 5Y cap")
ax.set_xlabel("number of paths (log scale)")
ax.set_ylabel("cap value")
ax.legend()
plt.savefig(os.path.join(FIG_DIR, '07_monte_carlo_convergence.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 7. Calibration to historical data
# ====================================================================

# Known "true" parameters for the validation series
TRUE = dict(kappa=0.60, theta=0.03, sigma=0.012)
DT = 1.0 / 252.0        # daily steps
SAMPLE_YEARS = 25       # span of the historical sample

def load_short_rate(start="2000-01-01", end=None, series="DGS3MO"):
    """Return (rate_series_in_decimal, dt, source_label).
    Tries FRED, falls back to a reproducible simulated Vasicek series."""
    try:
        import pandas_datareader.data as web
        raw = web.DataReader(series, "fred", start, end).dropna()
        s = raw[series] / 100.0
        return s.values, 1.0 / 252.0, f"FRED:{series}"
    except Exception:
        gen = np.random.default_rng(49)
        n = int(round(252 * SAMPLE_YEARS))
        sim = VasicekModel(TRUE["kappa"], TRUE["theta"], TRUE["sigma"], r0=0.02)
        _, p = sim.simulate(T=float(SAMPLE_YEARS), n_steps=n, n_paths=1, method="exact", generator=gen)
        return p[0], 1.0 / 252.0, "simulated (FRED unavailable)"

rates, dt_hist, source = load_short_rate()
print(f"Loaded {len(rates)} observations. Source: {source}")

fig, ax = plt.subplots()
ax.plot(np.arange(len(rates)) * dt_hist, rates, color=BLUE, lw=1.0)
ax.axhline(rates.mean(), color=RED, ls="--", lw=1.3, label=f"sample mean {rates.mean():.2%}")
ax.set_title("Historical short rate series used for calibration")
ax.set_xlabel("time (years)")
ax.set_ylabel("short rate")
ax.legend()
plt.savefig(os.path.join(FIG_DIR, '08_historical_short_rate.png'), dpi=150, bbox_inches='tight')
plt.close('all')

def calibrate_ols(series, dt):
    """AR(1) least squares calibration of the Vasicek parameters."""
    x, y = series[:-1], series[1:]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = beta
    resid = y - X @ beta
    s2 = resid.var(ddof=2)
    kappa = -np.log(b) / dt
    theta = a / (1 - b)
    sigma = np.sqrt(s2 * 2 * kappa / (1 - b ** 2))
    return dict(kappa=kappa, theta=theta, sigma=sigma)

def _neg_loglik(params, series, dt):
    kappa, theta, sigma = params
    if kappa <= 0 or sigma <= 0:
        return 1e12
    e = np.exp(-kappa * dt)
    mu = series[:-1] * e + theta * (1 - e)
    var = sigma ** 2 * (1 - e ** 2) / (2 * kappa)
    ll = -0.5 * np.log(2 * np.pi * var) - 0.5 * (series[1:] - mu) ** 2 / var
    return -ll.sum()

def calibrate_mle(series, dt, start):
    x0 = np.array([start["kappa"], start["theta"], start["sigma"]])
    res = minimize(_neg_loglik, x0, args=(series, dt), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    k, t, s = res.x
    return dict(kappa=k, theta=t, sigma=s)

ols = calibrate_ols(rates, dt_hist)
mle = calibrate_mle(rates, dt_hist, ols)

table = pd.DataFrame(
    {"true": [TRUE["kappa"], TRUE["theta"], TRUE["sigma"]],
     "OLS":  [ols["kappa"], ols["theta"], ols["sigma"]],
     "MLE":  [mle["kappa"], mle["theta"], mle["sigma"]]},
    index=["kappa", "theta", "sigma"]).round(4)
print("Calibration results (true values shown for the validation series):")
print(table.to_string())

M = 500
sim_model = VasicekModel(TRUE["kappa"], TRUE["theta"], TRUE["sigma"], r0=0.02)
n_obs = int(round(252 * SAMPLE_YEARS))
_, sample_paths = sim_model.simulate(T=float(SAMPLE_YEARS), n_steps=n_obs, n_paths=M,
                                     method="exact", generator=np.random.default_rng(999))

est_k = np.empty(M); est_t = np.empty(M); est_s = np.empty(M)
for j in range(M):
    c = calibrate_ols(sample_paths[j], DT)
    est_k[j], est_t[j], est_s[j] = c["kappa"], c["theta"], c["sigma"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, data, true_val, name in zip(
        axes, [est_k, est_t, est_s],
        [TRUE["kappa"], TRUE["theta"], TRUE["sigma"]], ["kappa", "theta", "sigma"]):
    ax.hist(data, bins=35, color=BLUE, alpha=0.6)
    ax.axvline(true_val, color=RED, lw=2.0, ls="--", label=f"true {true_val:g}")
    ax.axvline(data.mean(), color="black", lw=1.5, label=f"mean {data.mean():.3g}")
    ax.set_title(f"{name}: sampling distribution")
    ax.set_xlabel(name)
    ax.legend()
axes[0].set_ylabel("frequency")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '09_calibration_sampling_distribution.png'), dpi=150, bbox_inches='tight')
plt.close('all')

print(f"Sampling study over {M} independent {SAMPLE_YEARS} year samples:")
print(f"  kappa: true {TRUE['kappa']:.3f}  mean {est_k.mean():.3f}  std {est_k.std():.3f}")
print(f"  theta: true {TRUE['theta']:.4f}  mean {est_t.mean():.4f}  std {est_t.std():.4f}")
print(f"  sigma: true {TRUE['sigma']:.5f}  mean {est_s.mean():.5f}  std {est_s.std():.5f}")


# ====================================================================
# 8. Sensitivity analysis for risk management
# ====================================================================

def repriced_cap(kappa=None, theta=None, sigma=None, r0=None, strike=K):
    m = VasicekModel(kappa if kappa is not None else base.kappa,
                     theta if theta is not None else base.theta,
                     sigma if sigma is not None else base.sigma,
                     r0 if r0 is not None else base.r0)
    return cap_floor_price(m, sched, strike, notional=N, kind="cap")[0]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# volatility
sig_grid = np.linspace(0.003, 0.02, 50)
axes[0, 0].plot(sig_grid, [repriced_cap(sigma=s) for s in sig_grid], color=BLUE, lw=2.2)
axes[0, 0].axvline(base.sigma, color=RED, ls="--", lw=1.2, label=f"base {base.sigma:.1%}")
axes[0, 0].set_title("Cap value vs volatility (long vega)")
axes[0, 0].set_xlabel("sigma"); axes[0, 0].set_ylabel("cap value"); axes[0, 0].legend()

# mean reversion
kap_grid = np.linspace(0.05, 1.2, 50)
axes[0, 1].plot(kap_grid, [repriced_cap(kappa=k) for k in kap_grid], color=GREEN, lw=2.2)
axes[0, 1].axvline(base.kappa, color=RED, ls="--", lw=1.2, label=f"base {base.kappa:.2f}")
axes[0, 1].set_title("Cap value vs mean reversion speed")
axes[0, 1].set_xlabel("kappa"); axes[0, 1].set_ylabel("cap value"); axes[0, 1].legend()

# long run mean
th_grid = np.linspace(0.01, 0.055, 50)
axes[1, 0].plot(th_grid, [repriced_cap(theta=t) for t in th_grid], color=ORANGE, lw=2.2)
axes[1, 0].axvline(K, color="black", ls=":", lw=1.2, label=f"strike {K:.1%}")
axes[1, 0].axvline(base.theta, color=RED, ls="--", lw=1.2, label=f"base {base.theta:.1%}")
axes[1, 0].set_title("Cap value vs long run mean")
axes[1, 0].set_xlabel("theta"); axes[1, 0].set_ylabel("cap value"); axes[1, 0].legend()

# initial short rate
r0_grid = np.linspace(0.005, 0.05, 50)
axes[1, 1].plot(r0_grid, [repriced_cap(r0=x) for x in r0_grid], color="#6c3483", lw=2.2)
axes[1, 1].axvline(K, color="black", ls=":", lw=1.2, label=f"strike {K:.1%}")
axes[1, 1].axvline(base.r0, color=RED, ls="--", lw=1.2, label=f"base {base.r0:.1%}")
axes[1, 1].set_title("Cap value vs initial short rate")
axes[1, 1].set_xlabel("r0"); axes[1, 1].set_ylabel("cap value"); axes[1, 1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, '10_sensitivity_sweeps.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 8.1 Joint sensitivity to volatility and mean reversion
# ====================================================================

kap_ax = np.linspace(0.05, 1.0, 45)
sig_ax = np.linspace(0.004, 0.02, 45)
KK, SS = np.meshgrid(kap_ax, sig_ax)
Z = np.zeros_like(KK)
for i in range(KK.shape[0]):
    for j in range(KK.shape[1]):
        Z[i, j] = repriced_cap(kappa=KK[i, j], sigma=SS[i, j])

fig, ax = plt.subplots(figsize=(9.5, 6.5))
pcm = ax.pcolormesh(KK, SS, Z, shading="auto", cmap="viridis")
cs = ax.contour(KK, SS, Z, colors="white", linewidths=0.7, alpha=0.7)
ax.clabel(cs, inline=True, fontsize=8, fmt="%.0f")
ax.scatter([base.kappa], [base.sigma], color=RED, s=70, zorder=5, label="base case")
fig.colorbar(pcm, ax=ax, label="cap value")
ax.set_title("Cap value surface over mean reversion and volatility")
ax.set_xlabel("kappa (mean reversion speed)")
ax.set_ylabel("sigma (volatility)")
ax.legend(loc="upper right")
plt.savefig(os.path.join(FIG_DIR, '11_cap_value_surface.png'), dpi=150, bbox_inches='tight')
plt.close('all')


# ====================================================================
# 8.2 Finite difference risk measures
# ====================================================================

bump_sig = 0.0001                      # 1 bp in sigma
vega = (repriced_cap(sigma=base.sigma + bump_sig) - cap_val)
bump_kap = 0.01
kappa_sens = (repriced_cap(kappa=base.kappa + bump_kap) - cap_val)
bump_r0 = 0.0001                       # 1 bp in the short rate
delta = (repriced_cap(r0=base.r0 + bump_r0) - cap_val)

print(f"Base 5Y cap value: {cap_val:,.2f}")
print(f"Vega  (per 1bp rise in sigma) : {vega:>12,.2f}")
print(f"Delta (per 1bp rise in r0)    : {delta:>12,.2f}")
print(f"Sensitivity to +0.01 in kappa : {kappa_sens:>12,.2f}")


# ====================================================================
# 9. Conclusions
# ====================================================================
