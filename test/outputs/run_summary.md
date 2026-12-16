# Run summary
Generated 2026-12-16 10:08:37, Python 3.12.3

## Phases
- Phase A (phase_a_data.py): OK, 7s
- Phase B (phase_b_indicators.py): OK, 1s
- Phase C (phase_c_models.py): OK, 6s
- Phase D (phase_d_explain.py): OK, 3s
- Phase E (phase_e_nn.py): OK, 52s
- Phase F (phase_f_forecast.py): OK, 89s
- Phase G (phase_g_portfolio.py): OK, 2s
- Phase H (phase_h_recommend.py): OK, 1s

## Consistency checks
- [pass] features: no missing values
- [pass] features: label is binary
- [pass] features: frozen set exists and contains no label columns (10 features)
- [pass] same test start date in phases C, F and G ({'C': '2025-07-01', 'F': '2025-07-01', 'G': '2025-07-01'})
- [pass] forecasts: no missing values in core columns
- [pass] portfolio weights sum to 1 at every rebalance
- [pass] portfolio weights respect the 40% cap (max 0.400)
- [pass] recommendation conservative: weights plus cash equal 100% (1.0000)
- [pass] recommendation balanced: weights plus cash equal 100% (1.0000)
- [pass] recommendation growth: weights plus cash equal 100% (1.0000)
- [pass] phase C: no test ROC-AUC above 0.60 (leakage alarm) (max 0.503)
- [pass] phase E: no test ROC-AUC above 0.60 (leakage alarm) (max 0.506)

## Headline numbers
- Phase C test ROC-AUC: majority_baseline 0.500, logistic_regression 0.490, decision_tree 0.492, random_forest 0.503, xgboost 0.488
- Phase E test ROC-AUC (common rows): majority_baseline 0.500, decision_tree_phaseC 0.496, xgboost_frozen 0.491, mlp_avg 0.499, gru_avg 0.506
- Phase F return forecasts, RMSE vs zero forecast: zero 1.0000, hist_mean 1.0011, arima 1.0012, sarimax 1.0129
- Phase F volatility QLIKE (lower is better): garch 1.698, gjr 1.682, roll20 1.867, expanding 1.773
- Phase G out-of-sample (cumulative return / Sharpe / max drawdown): equal_weight -9.8% / -0.82 / -25.9%; min_variance -19.6% / -1.33 / -32.9%; max_sharpe -10.5% / -0.76 / -23.4%; min_variance_garch -20.3% / -1.39 / -33.8%; nifty50_benchmark +0.7% / -0.35 / -15.6%

Supervisor output for human review. Passing checks do not mean the results are meaningful, and the models showed no reliable out-of-sample predictive power.