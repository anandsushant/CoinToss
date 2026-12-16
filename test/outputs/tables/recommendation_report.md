# Stock recommendation report (model date 2026-12-03)

RESEARCH PROTOTYPE, NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain. The models in this project are purely for research and learning purpose. Users must independently assess suitability.

## Profile: conservative
Investor inputs: horizon 12 months, max acceptable drawdown 15%, universe RELIANCE.NS, TCS.NS, HDFCBANK.NS, ITC.NS, LT.NS
Model date: 2026-12-03  |  UP-probability model: decision_tree (trained on data up to 2025-06-30)
Score weights: {'prob_up': 0.05, 'momentum': 0.1, 'low_vol': 0.4, 'low_dd': 0.3, 'liquidity': 0.15}  |  tilt toward score: 25%  |  max weight per stock: 40%
Exclusion filters: avg traded value >= INR 50 crore/day, <= 2 zero-volume days in 60, no missing values. Flags (weight halved each): forecast vol > 24%, trailing drawdown worse than 15%

 rank      ticker  eligible  n_flags  score  weight  final_weight  prob_up  momentum_60d  forecast_vol  trailing_max_dd  avg_traded_value_cr
  1.0       LT.NS      True        1  0.775   0.365         0.241    0.495         0.039         0.226           -0.243              849.418
  2.0 HDFCBANK.NS      True        2  0.612   0.171         0.113    0.495         0.220         0.264           -0.315             3616.645
  3.0      ITC.NS      True        2  0.494   0.163         0.108    0.548         0.137         0.242           -0.343              671.265
  4.0 RELIANCE.NS      True        2  0.481   0.162         0.107    0.548         0.025         0.273           -0.269             2284.932
  5.0      TCS.NS      True        2  0.138   0.139         0.092    0.495         0.083         0.313           -0.385              923.823

Reasons:
  LT.NS: Included, score 0.78, weight 36.5% of the invested part. Strengths: lower forecast volatility (22.6% annualised); shallower trailing 1-year drawdown (-24.3%). Weaknesses: lower model UP probability (49.5%); weaker 60-day momentum (+3.9%); lower liquidity (INR 849 crore/day). FLAGGED (weight halved per flag): trailing 1-year drawdown -24.3% is worse than the 15% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  HDFCBANK.NS: Included, score 0.61, weight 17.1% of the invested part. Strengths: stronger 60-day momentum (+22.0%); higher liquidity (INR 3,617 crore/day). Weaknesses: lower model UP probability (49.5%). FLAGGED (weight halved per flag): forecast volatility 26.4% above the 24% limit for the conservative profile; trailing 1-year drawdown -31.5% is worse than the 15% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  ITC.NS: Included, score 0.49, weight 16.3% of the invested part. Strengths: higher model UP probability (54.8%); stronger 60-day momentum (+13.7%); lower forecast volatility (24.2% annualised). Weaknesses: deeper trailing 1-year drawdown (-34.3%); lower liquidity (INR 671 crore/day). FLAGGED (weight halved per flag): forecast volatility 24.2% above the 24% limit for the conservative profile; trailing 1-year drawdown -34.3% is worse than the 15% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  RELIANCE.NS: Included, score 0.48, weight 16.2% of the invested part. Strengths: higher model UP probability (54.8%); shallower trailing 1-year drawdown (-26.9%); higher liquidity (INR 2,285 crore/day). Weaknesses: weaker 60-day momentum (+2.5%); higher forecast volatility (27.3% annualised). FLAGGED (weight halved per flag): forecast volatility 27.3% above the 24% limit for the conservative profile; trailing 1-year drawdown -26.9% is worse than the 15% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  TCS.NS: Included, score 0.14, weight 13.9% of the invested part. Weaknesses: lower model UP probability (49.5%); higher forecast volatility (31.3% annualised); deeper trailing 1-year drawdown (-38.5%). FLAGGED (weight halved per flag): forecast volatility 31.3% above the 24% limit for the conservative profile; trailing 1-year drawdown -38.5% is worse than the 15% tolerance. Model signal is weak (UP probability within 5 points of 50%).

Key indicators (top Phase D indicators, latest values):
             close_sma10_ratio  ret_lag20  bb_upper_dist
ticker                                                  
LT.NS                  -0.0046     0.0460         0.0310
HDFCBANK.NS             0.0125     0.1881         0.0376
ITC.NS                 -0.0175     0.0916         0.0581
RELIANCE.NS            -0.0246     0.0213         0.0494
TCS.NS                 -0.0062     0.0004         0.0569

Risk summary for the suggested portfolio:
  invested 66%, cash 34% (cash is added only if the trailing drawdown of the fully invested mix exceeds your tolerance)
  fully invested: forecast volatility 16.7%, trailing 1-year max drawdown -22.7%
  after cash scaling: forecast volatility 11.0%, trailing 1-year max drawdown -15.4% (within the 15% tolerance)
  one-sigma range over 12 months: +/- 11.0%
  Drawdown scaling assumes the next year resembles the past year, which is not guaranteed.

RESEARCH PROTOTYPE, NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain. The models in this project are purely for research and learning purpose. Users must independently assess suitability.

## Profile: balanced
Investor inputs: horizon 12 months, max acceptable drawdown 25%, universe RELIANCE.NS, TCS.NS, HDFCBANK.NS, ITC.NS, LT.NS
Model date: 2026-12-03  |  UP-probability model: decision_tree (trained on data up to 2025-06-30)
Score weights: {'prob_up': 0.15, 'momentum': 0.2, 'low_vol': 0.3, 'low_dd': 0.2, 'liquidity': 0.15}  |  tilt toward score: 50%  |  max weight per stock: 40%
Exclusion filters: avg traded value >= INR 50 crore/day, <= 2 zero-volume days in 60, no missing values. Flags (weight halved each): forecast vol > 30%, trailing drawdown worse than 25%

 rank      ticker  eligible  n_flags  score  weight  final_weight  prob_up  momentum_60d  forecast_vol  trailing_max_dd  avg_traded_value_cr
  1.0 HDFCBANK.NS      True        1  0.638   0.195         0.195    0.495         0.220         0.264           -0.315             3616.645
  2.0       LT.NS      True        0  0.625   0.386         0.386    0.495         0.039         0.226           -0.243              849.418
  3.0      ITC.NS      True        1  0.556   0.183         0.183    0.548         0.137         0.242           -0.343              671.265
  4.0 RELIANCE.NS      True        1  0.469   0.170         0.170    0.548         0.025         0.273           -0.269             2284.932
  5.0      TCS.NS      True        2  0.213   0.066         0.066    0.495         0.083         0.313           -0.385              923.823

Reasons:
  HDFCBANK.NS: Included, score 0.64, weight 19.5% of the invested part. Strengths: stronger 60-day momentum (+22.0%); higher liquidity (INR 3,617 crore/day). Weaknesses: lower model UP probability (49.5%). FLAGGED (weight halved per flag): trailing 1-year drawdown -31.5% is worse than the 25% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  LT.NS: Included, score 0.62, weight 38.6% of the invested part. Strengths: lower forecast volatility (22.6% annualised); shallower trailing 1-year drawdown (-24.3%). Weaknesses: lower model UP probability (49.5%); weaker 60-day momentum (+3.9%); lower liquidity (INR 849 crore/day). Model signal is weak (UP probability within 5 points of 50%).
  ITC.NS: Included, score 0.56, weight 18.3% of the invested part. Strengths: higher model UP probability (54.8%); stronger 60-day momentum (+13.7%); lower forecast volatility (24.2% annualised). Weaknesses: deeper trailing 1-year drawdown (-34.3%); lower liquidity (INR 671 crore/day). FLAGGED (weight halved per flag): trailing 1-year drawdown -34.3% is worse than the 25% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  RELIANCE.NS: Included, score 0.47, weight 17.0% of the invested part. Strengths: higher model UP probability (54.8%); shallower trailing 1-year drawdown (-26.9%); higher liquidity (INR 2,285 crore/day). Weaknesses: weaker 60-day momentum (+2.5%); higher forecast volatility (27.3% annualised). FLAGGED (weight halved per flag): trailing 1-year drawdown -26.9% is worse than the 25% tolerance. Model signal is weak (UP probability within 5 points of 50%).
  TCS.NS: Included, score 0.21, weight 6.6% of the invested part. Weaknesses: lower model UP probability (49.5%); higher forecast volatility (31.3% annualised); deeper trailing 1-year drawdown (-38.5%). FLAGGED (weight halved per flag): forecast volatility 31.3% above the 30% limit for the balanced profile; trailing 1-year drawdown -38.5% is worse than the 25% tolerance. Model signal is weak (UP probability within 5 points of 50%).

Key indicators (top Phase D indicators, latest values):
             close_sma10_ratio  ret_lag20  bb_upper_dist
ticker                                                  
HDFCBANK.NS             0.0125     0.1881         0.0376
LT.NS                  -0.0046     0.0460         0.0310
ITC.NS                 -0.0175     0.0916         0.0581
RELIANCE.NS            -0.0246     0.0213         0.0494
TCS.NS                 -0.0062     0.0004         0.0569

Risk summary for the suggested portfolio:
  invested 100%, cash 0% (cash is added only if the trailing drawdown of the fully invested mix exceeds your tolerance)
  fully invested: forecast volatility 17.0%, trailing 1-year max drawdown -22.0%
  after cash scaling: forecast volatility 17.0%, trailing 1-year max drawdown -22.0% (within the 25% tolerance)
  one-sigma range over 12 months: +/- 17.0%
  Drawdown scaling assumes the next year resembles the past year, which is not guaranteed.

RESEARCH PROTOTYPE, NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain. The models in this project are purely for research and learning purpose. Users must independently assess suitability.

## Profile: growth
Investor inputs: horizon 12 months, max acceptable drawdown 35%, universe RELIANCE.NS, TCS.NS, HDFCBANK.NS, ITC.NS, LT.NS
Model date: 2026-12-03  |  UP-probability model: decision_tree (trained on data up to 2025-06-30)
Score weights: {'prob_up': 0.25, 'momentum': 0.35, 'low_vol': 0.1, 'low_dd': 0.1, 'liquidity': 0.2}  |  tilt toward score: 75%  |  max weight per stock: 40%
Exclusion filters: avg traded value >= INR 50 crore/day, <= 2 zero-volume days in 60, no missing values. Flags (weight halved each): forecast vol > 40%, trailing drawdown worse than 35%

 rank      ticker  eligible  n_flags  score  weight  final_weight  prob_up  momentum_60d  forecast_vol  trailing_max_dd  avg_traded_value_cr
  1.0 HDFCBANK.NS      True        0  0.712   0.275         0.275    0.495         0.220         0.264           -0.315             3616.645
  2.0      ITC.NS      True        0  0.581   0.239         0.239    0.548         0.137         0.242           -0.343              671.265
  3.0 RELIANCE.NS      True        0  0.469   0.209         0.209    0.548         0.025         0.273           -0.269             2284.932
  4.0       LT.NS      True        0  0.400   0.190         0.190    0.495         0.039         0.226           -0.243              849.418
  5.0      TCS.NS      True        1  0.338   0.087         0.087    0.495         0.083         0.313           -0.385              923.823

Reasons:
  HDFCBANK.NS: Included, score 0.71, weight 27.5% of the invested part. Strengths: stronger 60-day momentum (+22.0%); higher liquidity (INR 3,617 crore/day). Weaknesses: lower model UP probability (49.5%). Model signal is weak (UP probability within 5 points of 50%).
  ITC.NS: Included, score 0.58, weight 23.9% of the invested part. Strengths: higher model UP probability (54.8%); stronger 60-day momentum (+13.7%); lower forecast volatility (24.2% annualised). Weaknesses: deeper trailing 1-year drawdown (-34.3%); lower liquidity (INR 671 crore/day). Model signal is weak (UP probability within 5 points of 50%).
  RELIANCE.NS: Included, score 0.47, weight 20.9% of the invested part. Strengths: higher model UP probability (54.8%); shallower trailing 1-year drawdown (-26.9%); higher liquidity (INR 2,285 crore/day). Weaknesses: weaker 60-day momentum (+2.5%); higher forecast volatility (27.3% annualised). Model signal is weak (UP probability within 5 points of 50%).
  LT.NS: Included, score 0.40, weight 19.0% of the invested part. Strengths: lower forecast volatility (22.6% annualised); shallower trailing 1-year drawdown (-24.3%). Weaknesses: lower model UP probability (49.5%); weaker 60-day momentum (+3.9%); lower liquidity (INR 849 crore/day). Model signal is weak (UP probability within 5 points of 50%).
  TCS.NS: Included, score 0.34, weight 8.7% of the invested part. Weaknesses: lower model UP probability (49.5%); higher forecast volatility (31.3% annualised); deeper trailing 1-year drawdown (-38.5%). FLAGGED (weight halved per flag): trailing 1-year drawdown -38.5% is worse than the 35% tolerance. Model signal is weak (UP probability within 5 points of 50%).

Key indicators (top Phase D indicators, latest values):
             close_sma10_ratio  ret_lag20  bb_upper_dist
ticker                                                  
HDFCBANK.NS             0.0125     0.1881         0.0376
ITC.NS                 -0.0175     0.0916         0.0581
RELIANCE.NS            -0.0246     0.0213         0.0494
LT.NS                  -0.0046     0.0460         0.0310
TCS.NS                 -0.0062     0.0004         0.0569

Risk summary for the suggested portfolio:
  invested 100%, cash 0% (cash is added only if the trailing drawdown of the fully invested mix exceeds your tolerance)
  fully invested: forecast volatility 16.9%, trailing 1-year max drawdown -25.8%
  after cash scaling: forecast volatility 16.9%, trailing 1-year max drawdown -25.8% (within the 35% tolerance)
  one-sigma range over 12 months: +/- 16.9%
  Drawdown scaling assumes the next year resembles the past year, which is not guaranteed.

RESEARCH PROTOTYPE, NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain. The models in this project are purely for research and learning purpose. Users must independently assess suitability.
