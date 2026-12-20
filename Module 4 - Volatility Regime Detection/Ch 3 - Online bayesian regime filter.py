# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
from scipy.stats import norm, t as student_t
from scipy.special import gammaln
from typing import Tuple, Optional

class OnlineRegimeFilter:
    """
    Real-time Bayesian regime filter for options trading.
    Updates regime probabilities with each new observation.

    Suitable for intraday or end-of-day signal generation.
    """

    def __init__(self, transition_matrix: np.ndarray,
                 emission_means: np.ndarray,
                 emission_stds: np.ndarray,
                 initial_probs: Optional[np.ndarray] = None):
        self.A = transition_matrix # (K, K)
        self.mu = emission_means # (K,)
        self.sigma = emission_stds # (K,)
        self.K = len(emission_means)
        if initial_probs is None:
            self.p_filtered = np.ones(self.K) / self.K
        else:
            self.p_filtered = initial_probs.copy()

        self.history = []

    def update(self, observation: float) -> np.ndarray:
        """
        Update filtered probabilities with new observation.
        Returns regime probability vector p(s_t | y_{1:t}).

        Complexity: O(K^2) per step.
        """
        # Prediction step: p(s_t | y_{1:t-1})
        p_pred = self.A.T @ self.p_filtered

        # Emission probabilities
        b = np.array([
            norm.pdf(observation, loc=self.mu[k], scale=self.sigma[k])
            for k in range(self.K)
        ])

        # Update step (Bayes rule)
        p_unnorm = b * p_pred
        normaliser = p_unnorm.sum()

        if normaliser < 1e-300:
            # Numerical issue: return prediction
            self.p_filtered = p_pred
        else:
            self.p_filtered = p_unnorm / normaliser

        # Store history
        self.history.append({
            'filtered_probs': self.p_filtered.copy(),
            'observation': observation,
            'normaliser': normaliser,
        })

        return self.p_filtered

    @property
    def current_regime(self) -> int:
        """Most likely current regime (MAP estimate)."""
        return int(np.argmax(self.p_filtered))

    @property
    def regime_certainty(self) -> float:
        """Certainty = max probability. High = confident regime signal."""
        return float(np.max(self.p_filtered))

    @property
    def regime_entropy(self) -> float:
        """Shannon entropy of filtered probabilities. Low = certain."""
        p = np.clip(self.p_filtered, 1e-300, None)
        return float(-np.sum(p * np.log(p)))

    def compute_log_likelihood(self, observations: np.ndarray) -> float:
        """Compute total log-likelihood of observation sequence."""
        log_lik = 0.0
        for obs in observations:
            p_pred = self.A.T @ self.p_filtered
            b = np.array([
                norm.pdf(obs, self.mu[k], self.sigma[k])
                for k in range(self.K)
            ])
            lik = (b * p_pred).sum()
            log_lik += np.log(lik + 1e-300)
            self.p_filtered = (b * p_pred) / (lik + 1e-300)
        return log_lik

# =============================================================
# Bayesian Online Change-Point Detection (BOCPD)
# =============================================================
class BOCPD:
    """
    Bayesian Online Change-Point Detection with Normal-Inverse-Gamma prior.
    Adams & MacKay (2007).

    Emission: Normal with unknown mean and variance.
    Prior: Normal-Inverse-Gamma (conjugate).
    Hazard: Constant (geometric run-lengths).
    """

    def __init__(self, hazard_lambda: float = 1/100,
                 mu0: float = 0.0, kappa0: float = 1.0,
                 alpha0: float = 1.0, beta0: float = 0.01):
        self.lam = hazard_lambda
        self.mu0 = mu0
        self.kappa0 = kappa0
        self.alpha0 = alpha0
        self.beta0 = beta0

        # Run-length distribution: dict {run_length: log_prob}
        self.R = {0: 0.0} # log p(r_0 = 0) = 0 (certain start)
        # Sufficient statistics per run-length
        self.params = {0: (mu0, kappa0, alpha0, beta0)}
        self.changepoint_probs = []

    def _log_student_t(self, x: float, mu: float, sigma_sq: float, nu: float) -> float:
        """Log PDF of Student-t predictive distribution."""
        return (
            gammaln((nu + 1) / 2) - gammaln(nu / 2)
            - 0.5 * np.log(np.pi * nu * sigma_sq)
            - ((nu + 1) / 2) * np.log(1 + (x - mu)**2 / (nu * sigma_sq))
        )

    def _predictive_log_prob(self, x: float, params: Tuple) -> float:
        """Predictive log-likelihood under Normal-Inverse-Gamma."""
        mu_n, kappa_n, alpha_n, beta_n = params
        # Predictive: Student-t with 2*alpha degrees of freedom
        nu = 2 * alpha_n
        sigma_sq_pred = beta_n * (kappa_n + 1) / (kappa_n * alpha_n)
        return self._log_student_t(x, mu_n, sigma_sq_pred, nu)

    def _update_params(self, x: float, params: Tuple) -> Tuple:
        """Bayesian update of Normal-Inverse-Gamma params with new data x."""
        mu_n, kappa_n, alpha_n, beta_n = params
        kappa_np1 = kappa_n + 1
        mu_np1 = (kappa_n * mu_n + x) / kappa_np1
        alpha_np1 = alpha_n + 0.5
        beta_np1 = beta_n + 0.5 * kappa_n / kappa_np1 * (x - mu_n)**2
        return (mu_np1, kappa_np1, alpha_np1, beta_np1)

    def update(self, x: float) -> Tuple[float, dict]:
        """
        Update with new observation x.
        Returns (prob of change-point at t, run-length distribution).
        """
        new_R = {}
        new_params = {}

        # Compute log-predictive probs for each run-length
        log_pred = {
            r: self._predictive_log_prob(x, self.params[r])
            for r in self.R
        }

        # Change-point probability (r_t = 0)
        log_cp_prob = np.log(self.lam) + np.logaddexp.reduce([
            self.R[r] + log_pred[r] for r in self.R
        ])
        new_R[0] = log_cp_prob
        new_params[0] = (self.mu0, self.kappa0, self.alpha0, self.beta0)

        # Run-length growth (r_t = r_{t-1} + 1)
        for r in self.R:
            new_r = r + 1
            new_R[new_r] = (
                self.R[r] + log_pred[r] + np.log(1 - self.lam)
            )
            new_params[new_r] = self._update_params(x, self.params[r])

        # Normalise
        log_total = np.logaddexp.reduce(list(new_R.values()))
        self.R = {r: v - log_total for r, v in new_R.items()}
        self.params = new_params

        cp_prob = np.exp(self.R[0])
        self.changepoint_probs.append(cp_prob)
        return cp_prob, {r: np.exp(v) for r, v in self.R.items()}

# Example: Detect regime changes in synthetic VIX series
vix_changes = np.concatenate([
    np.random.normal(0.0, 0.05, 200),  # calm
    np.random.normal(0.5, 0.20, 50),   # crisis onset
    np.random.normal(0.0, 0.15, 150),  # elevated
    np.random.normal(-0.2, 0.08, 100), # recovery
])

bocpd = BOCPD(hazard_lambda=1/50, mu0=0, kappa0=1, alpha0=2, beta0=0.05)
for v in vix_changes:
    bocpd.update(v)

print(f"Max change-point probability: {max(bocpd.changepoint_probs):.4f}")

