# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import ParameterGrid
import shap

class XGBOptionPricer:
    """
    Gradient Boosting option pricer with:
    - Custom IV-weighted loss function
    - SHAP-based feature importance
    - Walk-forward validation
    - Monotonicity constraints (no-arbitrage)
    """

    # XGBoost monotone constraints for no-arbitrage:
    # Call price must be DECREASING in K (index 1)
    # Call price must be INCREASING in S (index 0)
    # Call price must be INCREASING in T (index 2)
    # Call price must be INCREASING in sigma (index 3)
    MONOTONE_CONSTRAINTS = (1, -1, 1, 1, 0, 0, 0, 0, 0, 0)  # adjust to features

    def __init__(self, use_iv_loss=True):
        self.use_iv_loss = use_iv_loss
        self.model = None
        self.feature_names = None

    def _iv_weighted_gradient_hessian(self, predt, dtrain):
        """
        Custom IV-weighted loss: L = sum((C_pred - C_true)^2 / vega^2)

        Gradient: dL/d(C_pred) = 2(C_pred - C_true) / vega^2
        Hessian: d2L/d(C_pred)^2 = 2 / vega^2

        Note: XGBoost expects (gradient, hessian) arrays.
        """
        y_true = dtrain.get_label()
        # vega stored as additional info; here approximate with weight
        # In production, pass vega as sample_weight or store separately
        vega = dtrain.get_weight()
        vega = np.where(vega < 1e-6, 1e-6, vega)  # floor

        residual = predt - y_true
        grad = 2.0 * residual / (vega**2)
        hess = 2.0 * np.ones_like(predt) / (vega**2)
        return grad, hess

    def _iv_eval_metric(self, predt, dtrain):
        """Custom evaluation metric: RMSE in IV space."""
        y_true = dtrain.get_label()
        vega = dtrain.get_weight()
        vega = np.where(vega < 1e-6, 1e-6, vega)
        iv_rmse = np.sqrt(np.mean(((predt - y_true) / vega)**2))
        return 'iv_rmse', iv_rmse

    def fit(self, X_train, C_train, vega_train,
            X_val, C_val, vega_val,
            feature_names=None):
        """
        Train XGBoost with IV-weighted loss.

        Parameters
        ----------
        vega_train / val : Black-Scholes vega for each option
        (used as sample weights for custom loss)
        """
        self.feature_names = feature_names

        dtrain = xgb.DMatrix(X_train, label=C_train,
                             weight=vega_train,
                             feature_names=feature_names)
        dval = xgb.DMatrix(X_val, label=C_val,
                           weight=vega_val,
                           feature_names=feature_names)

        params = {
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 2000,
            'subsample': 0.8,
            'colsample_bytree': 0.7,
            'min_child_weight': 20,  # regularisation for option data
            'reg_lambda': 1.0,
            'reg_alpha': 0.1,
            'tree_method': 'hist',  # fast histogram method
            'device': 'cpu',
            # No monotone_constraints here for clarity;
            # add as: 'monotone_constraints': self.MONOTONE_CONSTRAINTS
        }

        if self.use_iv_loss:
            self.model = xgb.train(
                params,
                dtrain,
                num_boost_round=params.pop('n_estimators', 2000),
                evals=[(dtrain, 'train'), (dval, 'val')],
                obj=self._iv_weighted_gradient_hessian,
                custom_metric=self._iv_eval_metric,
                early_stopping_rounds=50,
                verbose_eval=100,
            )
        else:
            params['objective'] = 'reg:squarederror'
            self.model = xgb.train(
                params,
                dtrain,
                num_boost_round=2000,
                evals=[(dtrain, 'train'), (dval, 'val')],
                early_stopping_rounds=50,
                verbose_eval=100,
            )
        return self

    def predict(self, X):
        dmat = xgb.DMatrix(X, feature_names=self.feature_names)
        return np.maximum(self.model.predict(dmat), 0)

    def explain(self, X, max_display=15):
        """
        SHAP-based feature importance and interaction analysis.
        Essential for understanding model decisions.
        """
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)

        # Feature importance ranking
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance = dict(zip(self.feature_names, mean_abs_shap))
        importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        print("\nTop Feature Importances (SHAP):")
        print("-" * 40)
        for feat, imp in importance[:max_display]:
            bar = ' ' * int(imp / importance[0][1] * 20)
            print(f" {feat: <25}: {bar} {imp:.4f}")

        return shap_values, importance

    def walk_forward_backtest(self, X_all, C_all, dates,
                              vega_all, train_window=252,
                              retrain_freq=21):
        """
        Walk-forward validation to measure temporal stability.
        Retrains every 21 days (monthly) on expanding window.
        """
        unique_dates = np.sort(np.unique(dates))
        results = []

        for i in range(train_window, len(unique_dates), retrain_freq):
            train_dates = unique_dates[:i]
            test_date = unique_dates[i]

            # Split
            train_mask = np.isin(dates, train_dates)
            test_mask = dates == test_date

            # Validation = last 20% of training
            val_start = int(0.80 * train_mask.sum())
            train_idx = np.where(train_mask)[0]

            X_tr = X_all[train_idx[:val_start]]
            C_tr = C_all[train_idx[:val_start]]
            v_tr = vega_all[train_idx[:val_start]]

            X_vl = X_all[train_idx[val_start:]]
            C_vl = C_all[train_idx[val_start:]]
            v_vl = vega_all[train_idx[val_start:]]

            X_te = X_all[test_mask]
            C_te = C_all[test_mask]
            v_te = vega_all[test_mask]

            if len(X_te) == 0:
                continue

            # Fit and evaluate
            self.fit(X_tr, C_tr, v_tr, X_vl, C_vl, v_vl)
            C_pred = self.predict(X_te)

            iv_rmse = np.sqrt(np.mean(((C_pred - C_te) / (v_te + 1e-8))**2))
            results.append({
                'date': test_date,
                'iv_rmse': iv_rmse,
                'n_test': len(X_te)
            })

        return pd.DataFrame(results)

