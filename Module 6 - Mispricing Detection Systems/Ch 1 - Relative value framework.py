# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy import stats

class RelativeValueFramework:
    """
    Relative value framework for implied volatility surfaces.
    Uses PCA to decompose surface dynamics and build RV signals.
    """

    def __init__(self, n_factors=3, lookback_days=60, z_entry=1.5, z_exit=0.5):
        self.n_factors = n_factors
        self.lookback = lookback_days
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.pca = PCA(n_components=n_factors)

    def fit(self, iv_matrix: np.ndarray):
        """
        Fit PCA to IV changes.
        iv_matrix: (T, N) array T time steps, N contracts
        """
        # Compute IV changes
        div_matrix = np.diff(iv_matrix, axis=0)

        # Fit PCA
        self.pca.fit(div_matrix)
        self.factor_loadings_ = self.pca.components_  # (n_factors, N)
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_

        print(f"Variance explained by {self.n_factors} factors:")
        for i, var in enumerate(self.explained_variance_ratio_):
            print(f" PC{i+1}: {var:.1%}")
        print(f" Total: {self.explained_variance_ratio_.sum():.1%}")

        return self

    def compute_residuals(self, iv_vector: np.ndarray, iv_mean: np.ndarray) -> np.ndarray:
        """
        Compute factor-neutral residuals for a given IV snapshot.

        iv_vector: (N,) current IV snapshot
        iv_mean: (N,) mean IV vector (baseline)
        Returns: (N,) residuals
        """
        # Demean
        iv_dev = iv_vector - iv_mean

        # Project onto factor space and compute residual
        factor_scores = self.factor_loadings_ @ iv_dev  # (n_factors,)
        iv_hat = iv_mean + self.factor_loadings_.T @ factor_scores  # (N,)
        residuals = iv_vector - iv_hat

        return residuals

    def rolling_zscore(self, residuals_history: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling z-scores for a panel of residuals.
        residuals_history: DataFrame (T x N) of residuals
        """
        rolling_mean = residuals_history.rolling(self.lookback).mean()
        rolling_std = residuals_history.rolling(self.lookback).std()
        zscores = (residuals_history - rolling_mean) / rolling_std
        return zscores

    def generate_signals(self, zscores: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals from z-scores.
        +1 = buy (cheap vol), -1 = sell (rich vol), 0 = flat
        """
        signals = pd.DataFrame(0, index=zscores.index, columns=zscores.columns)
        signals[zscores > self.z_entry] = -1  # Rich : short
        signals[zscores < -self.z_entry] = 1  # Cheap : long
        return signals

    def compute_spread_pnl(self, signals: pd.DataFrame, iv_changes: pd.DataFrame, vega_matrix: pd.DataFrame) -> pd.Series:
        """
        Approximate P&L from IV change for a vega-neutral portfolio.
        PnL_t = -signals_{t-1} * vega * delta_IV_t (sell high, profit when IV falls)
        """
        pnl = (-signals.shift(1) * vega_matrix * iv_changes).sum(axis=1)
        return pnl

# Example Usage
if __name__ == "__main__":
    np.random.seed(42)

    # Simulate IV surface: T = 252 days, N = 20 contracts (5 strikes x 4 expiries)
    T, N = 252, 20

    # Generate correlated IV changes (3-factor model)
    loadings = np.random.randn(3, N) * 0.5
    loadings[0] = 0.01 + 0.001 * np.random.randn(N)  # PC1: level
    loadings[1] = np.linspace(-0.005, 0.005, N)       # PC2: skew
    loadings[2] = np.abs(np.linspace(-0.003, 0.003, N)) - 0.001  # PC3: curve

    factor_returns = np.random.randn(T, 3) * np.array([2.0, 0.8, 0.3])
    iv_changes = factor_returns @ loadings + 0.001 * np.random.randn(T, N)
    iv_levels = 0.20 + np.cumsum(iv_changes, axis=0)  # Starting at 20% vol

    # Fit RV framework
    rv = RelativeValueFramework(n_factors=3, lookback_days=60)
    rv.fit(iv_levels)

    # Compute residuals over time
    iv_mean = iv_levels[:60].mean(axis=0)  # Use first 60 days as baseline
    residuals = np.array([rv.compute_residuals(iv_levels[t], iv_mean) for t in range(60, T)])

    residuals_df = pd.DataFrame(residuals, columns=[f"Contract_{i}" for i in range(N)])

    # Generate signals
    zscores = rv.rolling_zscore(residuals_df)
    signals = rv.generate_signals(zscores.dropna())

    print("\nSignal statistics:")
    print(f" Long signals : {(signals == 1).sum().sum()}")
    print(f" Short signals: {(signals == -1).sum().sum()}")
    print(f" Avg signal magnitude: {signals.abs().mean().mean():.3f}")

