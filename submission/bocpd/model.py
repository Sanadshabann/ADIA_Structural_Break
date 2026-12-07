"""Bayesian Online Change Point Detection (Adams & MacKay, 2007), adapted for
this competition: at most one changepoint per series, historical segment
used to seed an informative Normal-Inverse-Gamma prior (instead of BOCPD's
usual uninformative prior) so the "run" already in progress when online
monitoring starts represents the historical regime.

Score at each online step t = P(a changepoint has occurred by t) =
1 - P(run length == t, i.e. still the original historical-seeded run).

Naturally incremental/streaming (no batch-vs-incremental duplication needed,
unlike model/features.py and s1/features.py) -- this recursion IS the
per-point update the platform's infer() contract requires.
"""
import numpy as np
from scipy.special import gammaln, logsumexp


def student_t_logpdf(x: float, mu: np.ndarray, scale2: np.ndarray, nu: np.ndarray) -> np.ndarray:
    return (
        gammaln((nu + 1) / 2) - gammaln(nu / 2)
        - 0.5 * np.log(nu * np.pi * scale2)
        - (nu + 1) / 2 * np.log1p((x - mu) ** 2 / (nu * scale2))
    )


def historical_prior(hist: np.ndarray, kappa0_cap: float = 200.0):
    """NIG prior hyperparameters seeded from the historical segment, capping
    effective sample size so the prior stays informative but not so rigid
    that it can't be moved by online evidence (a tunable regularizer)."""
    n = len(hist)
    mean = float(hist.mean())
    var = float(hist.var(ddof=1)) if n > 1 else 1.0
    var = max(var, 1e-6)
    kappa0 = min(n, kappa0_cap)
    alpha0 = kappa0 / 2
    beta0 = alpha0 * var
    return mean, kappa0, alpha0, beta0


class BOCPD:
    def __init__(self, mu0: float, kappa0: float, alpha0: float, beta0: float, hazard_lambda: float = 100.0):
        self.mu0, self.kappa0, self.alpha0, self.beta0 = mu0, kappa0, alpha0, beta0
        self.hazard = 1.0 / hazard_lambda
        self.log_hazard = np.log(self.hazard)
        self.log_1m_hazard = np.log1p(-self.hazard)

        self.kappas = np.array([kappa0])
        self.mus = np.array([mu0])
        self.alphas = np.array([alpha0])
        self.betas = np.array([beta0])
        self.log_joint = np.array([0.0])  # certain we start in the historical-seeded run

    def update(self, x: float) -> float:
        scale2 = self.betas * (self.kappas + 1) / (self.alphas * self.kappas)
        nu = 2 * self.alphas
        logpred = student_t_logpdf(x, self.mus, scale2, nu)

        log_joint_growth = self.log_joint + logpred + self.log_1m_hazard
        log_cp = logsumexp(self.log_joint + logpred + self.log_hazard)

        new_log_joint = np.concatenate([[log_cp], log_joint_growth])
        new_log_joint -= logsumexp(new_log_joint)

        new_kappas = np.concatenate([[self.kappa0], self.kappas + 1])
        new_mus = np.concatenate(
            [[self.mu0], (self.kappas * self.mus + x) / (self.kappas + 1)]
        )
        new_alphas = np.concatenate([[self.alpha0], self.alphas + 0.5])
        new_betas = np.concatenate(
            [[self.beta0], self.betas + (self.kappas * (x - self.mus) ** 2) / (2 * (self.kappas + 1))]
        )

        self.log_joint = new_log_joint
        self.kappas, self.mus, self.alphas, self.betas = new_kappas, new_mus, new_alphas, new_betas

        p_no_break = np.exp(self.log_joint[-1])
        return float(1.0 - p_no_break)

    def stats(self) -> dict:
        """Richer byproducts of the same posterior, beyond the single score:
        MAP run-length position (normalized 0=break just happened,
        1=still the original run) and posterior entropy (confidence). Both
        come for free from state already computed in update()."""
        probs = np.exp(self.log_joint)
        T = len(probs)
        map_idx = int(np.argmax(probs))
        map_frac = map_idx / max(T - 1, 1)
        entropy = float(-np.sum(probs * np.log(probs + 1e-300)))
        return {"map_frac": map_frac, "entropy": entropy}
