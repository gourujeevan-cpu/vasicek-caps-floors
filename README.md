# Pricing Interest Rate Caps and Floors with the Vasicek Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gourujeevan-cpu/vasicek-caps-floors/blob/main/notebooks/vasicek_caps_floors.ipynb)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A market risk study that prices interest rate caps and floors under the one factor Vasicek short rate model. The project runs end to end: theory and literature, a Python implementation of the analytics, calibration to historical data, validation against Monte Carlo simulation, and sensitivity analysis for risk management.

The narrative and all results live in a fully reproducible Jupyter notebook: [`notebooks/vasicek_caps_floors.ipynb`](notebooks/vasicek_caps_floors.ipynb). The same code is also provided as a standalone script, [`src/vasicek_caps_floors.py`](src/vasicek_caps_floors.py), which reproduces every number on the console and writes all figures to `figures/`.

## Overview

The Vasicek model describes the instantaneous short rate as a mean reverting Ornstein Uhlenbeck process:

```
dr = kappa * (theta - r) * dt + sigma * dW
```

Because the model is affine, zero coupon bond prices are available in closed form, which in turn gives closed form prices for options on bonds and, through a standard decomposition, for caplets, floorlets, caps and floors. A caplet is priced as a put option on a zero coupon bond and a floorlet as a call. The notebook implements these analytics, then stress tests them from two directions: an internal put call parity check against the underlying swap, and an independent Monte Carlo engine with antithetic variates.

## Key results

Base case: `kappa = 0.30`, `theta = 3.0%`, `sigma = 1.0%`, `r0 = 2.5%`. Example instrument: a 5 year cap and floor, quarterly resets, strike 3.0%, notional 1,000,000.

| Result | Value |
|---|---|
| ATM (forward swap) rate | 2.74% |
| Cap value (closed form) | 13,008.56 |
| Floor value (closed form) | 24,385.57 |
| Cap value (Monte Carlo, antithetic) | 13,013 with 95% CI [12,952, 13,074] |
| Put call parity error (cap minus floor vs swap) | order 1e-9 |
| Vega (per 1 bp rise in sigma) | 165 |
| Delta (per 1 bp rise in short rate) | 78 |

Calibration on a representative 25 year daily sample recovers the parameters that generated the data (kappa 0.62 against a true 0.60, theta 3.03% against 3.00%, sigma 1.21% against 1.20%), with OLS and maximum likelihood in agreement. A 500 sample study of the estimator confirms the practical picture: volatility is pinned down tightly, the long run mean is unbiased with moderate dispersion, and the mean reversion speed is biased upward in finite samples and carries wide dispersion, which is a genuine source of model risk.

### Short rate dynamics
![Simulated short rate paths](figures/01_short_rate_paths.png)

### Cap and floor value across strikes
![Cap and floor across strikes](figures/05_cap_floor_vs_strike.png)

### Joint sensitivity to volatility and mean reversion
![Cap value surface](figures/11_cap_value_surface.png)

## Repository structure

```
vasicek-caps-floors/
  notebooks/
    vasicek_caps_floors.ipynb   main notebook, run top to bottom
  src/
    vasicek_caps_floors.py      standalone script, same code as the notebook
  figures/                       all 11 charts exported as PNG (01 to 11)
  results/
    console_output.txt          numerical results printed by the script
  requirements.txt
  LICENSE
  README.md
```

## Methodology

1. **Theory and literature.** The mean reverting dynamics, conditional moments and stationary distribution of the short rate, the affine bond price with its A and B functions, the Jamshidian closed form for options on zero coupon bonds, and the decomposition of caplets and floorlets into bond options.
2. **Implementation.** A `VasicekModel` class packages the conditional moments, exact and Euler path simulation, bond prices and yields, and the two bond option formulas. Cap and floor pricers, an ATM forward swap rate and a swap valuation are built on top of it.
3. **Validation.** Put call parity is confirmed numerically, and a memory light Monte Carlo engine with antithetic variates reprices the cap and floor. The short rate is stepped with its exact Gaussian transition, so the only approximation is the discount integral.
4. **Calibration.** Ordinary least squares on the AR(1) representation and exact maximum likelihood, followed by a Monte Carlo study of the estimator sampling distribution.
5. **Sensitivity analysis.** Cap value is repriced while sweeping volatility, mean reversion speed, long run mean and the initial short rate, and the joint effect of volatility and mean reversion is shown as a value surface. Finite difference bumps produce practical vega and delta figures.

## Installation and usage

```bash
git clone https://github.com/gourujeevan-cpu/vasicek-caps-floors.git
cd vasicek-caps-floors
pip install -r requirements.txt

# option 1: open the notebook and run top to bottom
jupyter notebook notebooks/vasicek_caps_floors.ipynb

# option 2: run the script, which prints all results and regenerates the figures
python src/vasicek_caps_floors.py
```

Both paths are fully reproducible through fixed random seeds.

## Notes on data and reproducibility

Section 7 calibrates to a short rate series. The helper `load_short_rate` first tries to download a real series from FRED, and falls back to a reproducible simulated series if the download is unavailable. The simulated series is generated from known parameters on purpose, so the calibration routine can be checked against the truth. To calibrate on live data, install `pandas-datareader` and the FRED path activates automatically.

## References

1. Vasicek, O. (1977). An equilibrium characterization of the term structure. Journal of Financial Economics.
2. Cox, J., Ingersoll, J., Ross, S. (1985). A theory of the term structure of interest rates. Econometrica.
3. Hull, J., White, A. (1990). Pricing interest rate derivative securities. Review of Financial Studies.
4. Jamshidian, F. (1989). An exact bond option formula. Journal of Finance.
5. Brigo, D., Mercurio, F. (2006). Interest Rate Models: Theory and Practice. Springer.

## License

Released under the MIT License. See [LICENSE](LICENSE).
