# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

class VolSurfaceSimulator:
    """
    Simulate vol surface paths using PCA factor dynamics.
    Each factor follows a correlated OU process.
    """
    def __init__(self, pca_model, factor_params):
        """
        pca_model : fitted sklearn PCA object
        factor_params : dict with 'kappas', 'etas', 'corr_matrix'
        kappas : mean-reversion speeds (annualised)
        etas : factor volatilities (annualised)
        """
        self.pca = pca_model
        self.kappas = np.array(factor_params['kappas'])
        self.etas = np.array(factor_params['etas'])
        self.rho_mat = np.array(factor_params['corr_matrix'])
        self.d = len(self.kappas)

    def simulate_paths(self, z0, n_paths=1000, n_steps=252, dt=1/252, include_spot=True):
        """
        Simulate n_paths factor paths of n_steps steps.
        z0: initial factor scores (d,)
        Returns:
        z_paths : (n_paths, n_steps +1, d) - factor paths
        surf_paths : (n_paths, n_steps +1, p) - surface paths
        """
        # Cholesky decomposition of factor correlation
        L = np.linalg.cholesky(self.rho_mat[:self.d, :self.d])

        # Exact OU simulation at each step
        exp_kappa = np.exp(-self.kappas * dt) # (d,)
        var_step = self.etas**2 * (1 - exp_kappa**2) / (2 * self.kappas)

        z_paths = np.zeros((n_paths, n_steps + 1, self.d))
        z_paths[:, 0, :] = z0[np.newaxis, :]

        for t in range(1, n_steps + 1):
            # Correlated standard normals
            Z = np.random.randn(n_paths, self.d)  # (n_paths, d)
            Z_corr = Z @ L.T                      # (n_paths, d)

            # OU step
            z_prev = z_paths[:, t - 1, :]
            z_paths[:, t, :] = (exp_kappa * z_prev + np.sqrt(var_step) * Z_corr)

        # Reconstruct surfaces from factors
        mean_surface = self.pca.mean_             # (p,)
        # Slice to only use the first self.d components matching our factor dynamics
        components = self.pca.components_[:self.d] # (d, p)

        # surf = mean + factors @ components
        surf_paths = z_paths @ components + mean_surface[np.newaxis, np.newaxis, :]
        surf_paths = np.maximum(surf_paths, 0.01) # vol > 1%

        return z_paths, surf_paths

    def compute_var_cvar(self, surf_paths, portfolio_vega, alpha=0.01):
        """
        Compute daily VaR and CVaR for a vega-flat portfolio.
        portfolio_vega : (p,) vega sensitivity to each surface point
        alpha : confidence level
        """
        # P&L from surface change
        d_surf = np.diff(surf_paths, axis=1) # (n_paths, n_steps, p)
        pnl = d_surf @ portfolio_vega       # (n_paths, n_steps)

        # 1-day VaR/CVaR
        daily_pnl = pnl[:, 0] # first day P&L
        var = np.percentile(daily_pnl, alpha * 100)
        cvar = daily_pnl[daily_pnl <= var].mean()

        return var, cvar, daily_pnl

    def generate_stress_scenarios(self, z0, scenario_type='crisis'):
        """
        Generate specific stress scenarios.
        """
        scenarios = {
            'crash': np.array([-3.0, -1.5, 0.5] + [0] * (self.d - 3)),
            'vol_spike': np.array([4.0, 0.0, 1.0] + [0] * (self.d - 3)),
            'unwind': np.array([2.0, 1.0, 0.0] + [0] * (self.d - 3)),
            'low_vol': np.array([-2.0, 0.5, -0.5] + [0] * (self.d - 3)),
        }
        shocks = scenarios.get(scenario_type, np.zeros(self.d))
        z_stress = z0 + shocks[:self.d]
        return self.pca.mean_ + z_stress @ self.pca.components_[:self.d]

# Usage
# Use the PCA model fitted earlier
factor_params = {
    'kappas': [5.0, 12.0, 25.0],        # mean-reversion speeds (annualised)
    'etas': [0.8, 0.5, 0.4],            # factor vol (annualised)
    'corr_matrix': np.array([
        [1.00, -0.35, 0.10],
        [-0.35, 1.00, -0.20],
        [0.10, -0.20, 1.00]
    ]),
}

# Define variables locally to avoid dependency issues
pca_model = pca_model
pca_scores = pca_scores

sim = VolSurfaceSimulator(pca_model, factor_params)
z0 = pca_scores[-1, :3] # current factor state

z_paths, surf_paths = sim.simulate_paths(z0, n_paths=5000, n_steps=21, dt=1/252)
print(f"Simulated surface paths: {surf_paths.shape}")

# Portfolio with unit vega at ATM 1-month point
vega_vec = np.zeros(X.shape[1])
vega_vec[X.shape[1] // 2] = 1.0 # simplified

var_1d, cvar_1d, pnl_dist = sim.compute_var_cvar(surf_paths, vega_vec)
print(f"1-day 99% VaR: {var_1d:.4f}")
print(f"1-day 99% CVaR: {cvar_1d:.4f}")

# Stress scenario
crash_surface = sim.generate_stress_scenarios(z0, 'crash')
print(f"Crash scenario ATM vol: {crash_surface[X.shape[1] // 2]:.4f}")

