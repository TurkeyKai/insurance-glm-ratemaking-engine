"""Pure-Python IRLS Poisson Frequency & Gamma Severity GLM Ratemaking Engine."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class AutoPolicy:
    """Single P&C motor insurance policy exposure and claim experience."""

    exposure: float          # Earned car-years in (0, 1]
    young_driver: int        # 1 if age < 25 else 0
    urban_territory: int     # 1 if dense urban else 0
    sport_vehicle: int       # 1 if high-power sport vehicle else 0
    prior_claims: int        # Number of prior claims in last 3 years
    claim_count: int         # Observed claim count in policy period
    incurred_loss: float     # Total incurred loss ($) in policy period


@dataclass(frozen=True)
class GLMFit:
    """Fitted log-link GLM coefficients and multiplicative rating relativities."""

    family: str
    feature_names: list[str]
    betas: list[float]
    relativities: dict[str, float]
    iterations: int


@dataclass(frozen=True)
class DecileLiftRow:
    """Single decile of Actual vs Expected (A/E) pure premium lift table."""

    decile: int
    exposure: float
    actual_pure_prem: float
    predicted_pure_prem: float
    ae_ratio: float


@dataclass
class RatemakingReport:
    """Complete Frequency-Severity GLM ratemaking fit, Gini index, and A/E lift diagnostics."""

    n_policies: int
    total_exposure: float
    total_claims: int
    total_loss: float
    freq_glm: GLMFit
    sev_glm: GLMFit
    pure_premium_relativities: dict[str, float]
    gini_index: float
    lorenz_x: list[float]
    lorenz_y: list[float]
    lift_table: list[DecileLiftRow]


FEATURE_NAMES = ["intercept", "young_driver", "urban_territory", "sport_vehicle", "prior_claims"]


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense p x p linear systems."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        diag = m[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for j in range(col, n + 1):
            m[col][j] /= diag
        for r in range(n):
            if r != col:
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def fit_log_link_glm_irls(
    x_rows: Sequence[Sequence[float]],
    y: Sequence[float],
    family: str,
    offsets: Sequence[float] | None = None,
    weights: Sequence[float] | None = None,
    feature_names: Sequence[str] = FEATURE_NAMES,
    max_iter: int = 35,
    tol: float = 1e-7,
) -> GLMFit:
    """Fit a Poisson or Gamma log-link GLM via Iteratively Reweighted Least Squares (IRLS)."""
    n = len(y)
    if n < 5 or len(x_rows) != n:
        raise ValueError("Need at least 5 observations matching x_rows.")
    p = len(x_rows[0])
    offs = list(offsets) if offsets is not None else [0.0] * n
    obs_w = list(weights) if weights is not None else [1.0] * n

    mean_y = max(1e-4, sum(y) / n)
    beta = [math.log(mean_y)] + [0.0] * (p - 1)

    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        xtwx = [[0.0] * p for _ in range(p)]
        xtwz = [0.0] * p

        for i in range(n):
            xi = x_rows[i]
            eta = sum(beta[j] * xi[j] for j in range(p)) + offs[i]
            eta = max(-12.0, min(12.0, eta))
            mu = math.exp(eta)

            # Working weight & working response for log-link Poisson (W=mu) vs Gamma (W=1)
            w_irls = (mu if family == "poisson" else 1.0) * obs_w[i]
            z_work = (eta - offs[i]) + (y[i] - mu) / max(mu, 1e-9)

            for j in range(p):
                wj = w_irls * xi[j]
                xtwz[j] += wj * z_work
                for k in range(p):
                    xtwx[j][k] += wj * xi[k]

        # Small ridge stabilizer on non-intercept terms
        for j in range(1, p):
            xtwx[j][j] += 1e-6

        beta_new = _solve_linear_system(xtwx, xtwz)
        diff = max(abs(beta_new[j] - beta[j]) for j in range(p))
        beta = beta_new
        if diff < tol:
            break

    rels = {name: round(math.exp(b), 4) for name, b in zip(feature_names, beta)}
    return GLMFit(
        family=family,
        feature_names=list(feature_names),
        betas=[round(b, 5) for b in beta],
        relativities=rels,
        iterations=iters,
    )


def _poisson_sample(lam: float, rng: random.Random) -> int:
    limit = math.exp(-min(20.0, lam))
    k, prod = 0, 1.0
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k - 1


def generate_synthetic_auto_book(n_policies: int = 1200, seed: int = 42) -> list[AutoPolicy]:
    """Generate a realistic motor insurance portfolio with known true rating relativities."""
    rng = random.Random(seed)
    book: list[AutoPolicy] = []
    for _ in range(n_policies):
        exp = round(rng.uniform(0.35, 1.0), 3)
        young = 1 if rng.random() < 0.18 else 0
        urban = 1 if rng.random() < 0.45 else 0
        sport = 1 if rng.random() < 0.15 else 0
        priors = 2 if rng.random() < 0.06 else (1 if rng.random() < 0.18 else 0)

        # True frequency ~ 0.075 * 1.65^young * 1.35^urban * 1.25^sport * 1.45^priors
        lam = exp * math.exp(-2.59 + 0.50 * young + 0.30 * urban + 0.22 * sport + 0.37 * priors)
        cnt = _poisson_sample(lam, rng)

        # True severity ~ $2,400 * 1.20^young * 1.10^urban * 1.45^sport * 1.12^priors
        loss = 0.0
        if cnt > 0:
            mean_sev = math.exp(7.78 + 0.18 * young + 0.10 * urban + 0.37 * sport + 0.11 * priors)
            shape = 3.2
            for _ in range(cnt):
                loss += rng.gammavariate(shape, mean_sev / shape)
        book.append(AutoPolicy(exp, young, urban, sport, priors, cnt, round(loss, 2)))
    return book


def run_ratemaking_pipeline(policies: Sequence[AutoPolicy]) -> RatemakingReport:
    """Fit Poisson Frequency & Gamma Severity GLMs, compute Pure Premiums, Gini & A/E Lift."""
    x_all = [[1.0, p.young_driver, p.urban_territory, p.sport_vehicle, p.prior_claims] for p in policies]
    y_freq = [float(p.claim_count) for p in policies]
    log_exp = [math.log(max(1e-4, p.exposure)) for p in policies]
    freq_fit = fit_log_link_glm_irls(x_all, y_freq, family="poisson", offsets=log_exp)

    # Conditional severity GLM on policies with claim_count > 0
    x_sev = [x_all[i] for i, p in enumerate(policies) if p.claim_count > 0 and p.incurred_loss > 0]
    y_sev = [p.incurred_loss / p.claim_count for p in policies if p.claim_count > 0 and p.incurred_loss > 0]
    w_sev = [float(p.claim_count) for p in policies if p.claim_count > 0 and p.incurred_loss > 0]
    sev_fit = fit_log_link_glm_irls(x_sev, y_sev, family="gamma", weights=w_sev)

    # Combined pure premium relativities = freq_rel * sev_rel
    pp_rels = {
        name: round(freq_fit.relativities[name] * sev_fit.relativities[name], 4)
        for name in FEATURE_NAMES
    }

    # Predict pure premium per exposure for each policy
    scored: list[tuple[float, AutoPolicy]] = []
    for xi, p in zip(x_all, policies):
        pred_freq = math.exp(sum(b * v for b, v in zip(freq_fit.betas, xi)))
        pred_sev = math.exp(sum(b * v for b, v in zip(sev_fit.betas, xi)))
        scored.append((pred_freq * pred_sev, p))

    # Sort by predicted pure premium ascending for Lorenz curve & Gini
    scored.sort(key=lambda item: item[0])
    tot_exp = sum(p.exposure for p in policies)
    tot_loss = sum(p.incurred_loss for p in policies)

    lorenz_x = [0.0]
    lorenz_y = [0.0]
    cum_exp = 0.0
    cum_loss = 0.0
    for _, p in scored:
        cum_exp += p.exposure
        cum_loss += p.incurred_loss
        lorenz_x.append(cum_exp / max(tot_exp, 1e-9))
        lorenz_y.append(cum_loss / max(tot_loss, 1e-9))

    # Area under Lorenz curve via trapezoid rule -> Gini = 1 - 2 * AUC
    auc = sum(
        0.5 * (lorenz_y[i] + lorenz_y[i - 1]) * (lorenz_x[i] - lorenz_x[i - 1])
        for i in range(1, len(lorenz_x))
    )
    gini = 1.0 - 2.0 * auc

    # Decile A/E Lift table
    lift_rows: list[DecileLiftRow] = []
    n_dec = 10
    chunk = max(1, len(scored) // n_dec)
    for d in range(n_dec):
        lo = d * chunk
        hi = len(scored) if d == n_dec - 1 else (d + 1) * chunk
        grp = scored[lo:hi]
        g_exp = sum(p.exposure for _, p in grp)
        g_act = sum(p.incurred_loss for _, p in grp) / max(g_exp, 1e-9)
        g_pred = sum(pp * p.exposure for pp, p in grp) / max(g_exp, 1e-9)
        lift_rows.append(
            DecileLiftRow(
                decile=d + 1,
                exposure=round(g_exp, 1),
                actual_pure_prem=round(g_act, 2),
                predicted_pure_prem=round(g_pred, 2),
                ae_ratio=round(g_act / max(g_pred, 1e-9), 3),
            )
        )

    return RatemakingReport(
        n_policies=len(policies),
        total_exposure=round(tot_exp, 1),
        total_claims=sum(p.claim_count for p in policies),
        total_loss=round(tot_loss, 2),
        freq_glm=freq_fit,
        sev_glm=sev_fit,
        pure_premium_relativities=pp_rels,
        gini_index=round(gini, 4),
        lorenz_x=lorenz_x,
        lorenz_y=lorenz_y,
        lift_table=lift_rows,
    )
