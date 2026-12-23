# NiftyRisk-AI: Volatility Forecasting & Regime Detection for the Nifty 50

**A leakage-free benchmark of a GARCH-residual BiGRU + temporal-attention model for next-day volatility, with a baseline ladder, ablation study, statistical testing and a volatility-targeting backtest.**

🔗 **[Live dashboard](https://niftyrisk-ai.streamlit.app/)** · Python · PyTorch · Streamlit

<!-- Add a dashboard screenshot or GIF here:
![Dashboard demo](docs/screenshots/dashboard_demo.gif) -->

---

## Highlights

- Forecasts **next-day Nifty 50 volatility** and classifies each day as **Calm / Normal / Stressed**, using realized, range-based, implied (India VIX), volume and cross-sectional features built from the index and 45 constituent stocks.
- Evaluated on a **strictly chronological out-of-sample test set (2024-01-01 to 2026-12-17, 731 trading days)**. Scalers and regime thresholds are fitted on training data only.
- Benchmarked on a **baseline ladder**: rolling GARCH(1,1) → EGARCH(1,1) → HAR-RV → full-feature linear regression → BiGRU. Each rung adds information or complexity, so the source of any gain can be isolated.
- Validated with **5 random seeds and Diebold-Mariano significance tests**.
- **Reports losses as well as wins** (next section).

## Wins and losses at a glance

| Question | Answer |
|---|---|
| Beats GARCH(1,1) and EGARCH(1,1)? | **Yes.** About 27 to 28% lower RMSE; Diebold-Mariano p < 1e-5 on squared error and QLIKE against both. |
| Beats HAR-RV? | **Yes, modestly.** 5.0% lower RMSE (p = 0.037) and 6.9% lower MAE (p = 0.0018); all 5 seeds beat it on RMSE and MAE. |
| Beats a full-feature linear model? | **Mixed.** Tied on squared error (p = 0.98); **significantly better on QLIKE** (p = 0.0017), although the BiGRU is trained on QLIKE and OLS on squared error. |
| Better on stressed days? | **No improvement.** Tied with HAR-RV (+0.1% RMSE). Gains come from calm (-9.2%) and normal (-27.3%) days. |
| Detects stressed days? | Ranks them well (ROC-AUC 0.748) but misses most at the default cutoff (recall 0.23, precision 0.60). |
| Vol-targeting vs. GARCH/EGARCH targeting? | **Better return and Sharpe than both.** Drawdown is better than GARCH, marginally worse than EGARCH. |
| Vol-targeting vs. buy & hold? | **Worse** on return, Sharpe and max drawdown in the 2024 to 2026 window. |

---

## Problem

Volatility, not price, drives position sizing, risk limits and option pricing. Prices are close to unpredictable, but volatility **clusters** (calm follows calm, turbulence follows turbulence), so it can be forecast.

**Task:** given the last 20 trading days of market data, predict the next day's volatility and classify the regime, then test whether the forecast improves a practical risk decision.

**Hypotheses**
1. A deep sequence model forecasts volatility more accurately than GARCH-family models.
2. Range-based, implied (VIX), volume and cross-sectional features add information beyond daily returns.
3. Better forecasts improve a volatility-targeting strategy after transaction costs.

## Data

- **Period:** 2017-02-28 to 2026-12-17 (2,417 trading days)
- **Universe:** Nifty 50 index, 45 constituent stocks (daily OHLCV), and India VIX
- **Target:** next-day Garman-Klass volatility (annualized), `target_vol_next = vol_gk.shift(-1)`
- **Regime labels:** `0 = Calm`, `1 = Normal`, `2 = Stressed`, from the 33rd and 67th percentiles of the target, **computed on the training set only** (Calm ≤ 7.69%, Normal 7.69% to 11.34%, Stressed > 11.34% annualized)

### Features (20)

| Group | Features | What it captures |
|---|---|---|
| Returns & realized volatility | `log_ret`, `ret_sq`, `rv_5d`, `rv_10d`, `rv_21d` | Short- and long-memory volatility |
| Range-based estimators | `vol_parkinson`, `vol_gk`, `vol_yz_21d` | Intraday swings and overnight gaps that closing prices hide |
| Implied volatility | `vix_close`, `vix_chg`, `vix_rv_spread` | Forward-looking market expectation and the volatility risk premium |
| Volume shocks | `vol_ratio_20d`, `vol_zscore_20d` | Conviction behind a move |
| Cross-sectional stress | `cs_dispersion`, `cs_avg_corr_21d`, `cs_corr_chg_5d` | Hidden turbulence and diversification breakdown |
| GARCH inputs | Rolling GARCH / EGARCH conditional-volatility forecasts | Econometric prior used as the model's base |

Every feature at day *t* uses data up to day *t* only.

## Model

**`HybridMultiTaskBiGRU` with `TemporalAttention`** (trained on CPU; no GPU required)

- **Input:** 20-day window of 20 features
- **Encoder:** 2-layer bidirectional GRU (hidden size 64 per direction, 128 after `LayerNorm`), dropout 0.25
- **Attention:** temporal attention over the 20 time steps
- **Volatility head (residual over GARCH):** `softplus(garch_base + delta_vol) + 1e-5`, so the network learns a correction on top of the GARCH forecast
- **Regime head:** 3-class classifier (Calm / Normal / Stressed), dropout 0.125
- **Loss:** `QLIKE + 0.5 × FocalLoss(γ = 1.5, class-weighted)`
- **Optimization:** AdamW (lr 1e-3, weight decay 1e-4), `ReduceLROnPlateau`, gradient clipping at 1.0, batch size 32, up to 60 epochs with early stopping (patience 10)

## Evaluation protocol

| Split | Period | Size | Use |
|---|---|---|---|
| Train | through 2021-12-31 | 1,174 sequences | Fit; scalers and regime thresholds frozen here |
| Validation | 2022-01-01 to 2023-12-31 | 493 sequences | Early stopping |
| Test | 2024-01-01 to 2026-12-17 | 731 days | Never used for tuning |

- **Metrics:** RMSE, MAE and QLIKE (the standard loss for volatility forecasts; lower is better)
- **Baseline ladder:**
  1. rolling **GARCH(1,1)** and **EGARCH(1,1)** (500-day window, refit daily, one-step-ahead)
  2. **HAR-RV**, a linear model on 4 realized-volatility features
  3. **Full-feature linear OLS**, the same 20 inputs as the deep model
- **Statistics:** Diebold-Mariano tests; 5 random seeds for the BiGRU (mean ± std)

---

## Results (out-of-sample test set, 2024 to 2026)

### 1. Volatility forecasting accuracy

| Model | RMSE ↓ | MAE ↓ | QLIKE ↓ | RMSE vs. GARCH(1,1) |
|---|---|---|---|---|
| GARCH(1,1) | 0.06281 | 0.04644 | -3.44390 | n/a |
| EGARCH(1,1) | 0.06184 | 0.04609 | -3.46559 | -1.5% |
| HAR-RV (linear, 4 features) | 0.04740 | 0.03209 | -3.57594 | -24.5% |
| Linear OLS (full, 20 features) | 0.04492 | 0.02898 | -3.53064 | -28.5% |
| **BiGRU + Attention** (5-seed mean ± std) | **0.04502 ± 0.00062** | **0.02989 ± 0.00071** | **-3.58195 ± 0.00983** | **-28.3%** |

Seed-by-seed RMSE: 0.04494, 0.04435, 0.04479, 0.04484, 0.04619, all below HAR-RV (0.04740).

### 2. Statistical significance (Diebold-Mariano; negative = BiGRU has lower loss)

| Comparison | Squared error | QLIKE / MAE |
|---|---|---|
| BiGRU vs. GARCH(1,1) | p < 1e-5 | p < 1e-5 (QLIKE) |
| BiGRU vs. EGARCH(1,1) | p < 1e-5 | p < 1e-5 (QLIKE) |
| BiGRU (5-seed mean) vs. HAR-RV | DM = -2.084, **p = 0.037** | MAE: DM = -3.123, **p = 0.0018** |
| BiGRU vs. full-feature OLS | DM = +0.024, p = 0.98 (tied) | QLIKE: DM = -3.142, **p = 0.0017** |

*Single-model comparisons use the saved seed-42 forecasts; the HAR-RV test uses the 5-seed mean.*

**Reading the OLS result:** on squared error the deep model and a linear model with the same inputs are indistinguishable. On QLIKE, which penalizes under-forecasting volatility more heavily, the deep model is significantly better. Note that the BiGRU is trained directly on QLIKE while OLS minimizes squared error, so part of this gap reflects the training objective and not only model capacity.

### 3. What drives accuracy: cumulative feature ablation

| Stage | Features added | OLS RMSE | BiGRU RMSE | OLS QLIKE | BiGRU QLIKE |
|---|---|---|---|---|---|
| 1 | Returns + realized volatility + GARCH | 0.04696 | 0.04542 | -3.529 | -3.490 |
| 2 | + Range volatility | 0.04666 | 0.04544 | -3.498 | -3.521 |
| 3 | + India VIX | 0.04494 | 0.04542 | -3.526 | -3.561 |
| 4 | + Volume shocks | 0.04506 | 0.04472 | -3.541 | -3.585 |
| 5 | + Cross-sectional (full) | 0.04492 | 0.04425 | -3.531 | -3.582 |

*Single run per stage. RMSE differences below about 0.001 are within the seed-to-seed spread (± 0.0006).*

- **India VIX is the most valuable single signal for the linear model** (RMSE 0.04666 → 0.04494, about 3.7% lower). Range-based features add under 1%.
- **The deep model benefits more from the later feature groups.** Adding volume and cross-sectional features lowers its RMSE from 0.04542 to 0.04425 (about 2.6%), while the linear model gains almost nothing from them (0.04494 → 0.04492).
- **QLIKE improves steadily for the BiGRU as features are added** (-3.49 → -3.58) but not for the linear model (about -3.53 throughout), which is the source of the QLIKE edge in Section 2.
- Most of the gain over GARCH comes from the information, not the architecture: HAR-RV with 4 features already captures 24.5%, and the 20-feature linear model 28.5%.

### 4. Error by actual market regime (seed-42 model)

| Regime | Days | GARCH RMSE | HAR-RV RMSE | BiGRU RMSE | BiGRU vs. HAR-RV | QLIKE (HAR-RV → BiGRU) |
|---|---|---|---|---|---|---|
| Calm | 309 | 0.06506 | 0.04001 | 0.03634 | **-9.2%** | -4.400 → -4.399 |
| Normal | 236 | 0.04348 | 0.02705 | 0.01968 | **-27.3%** | -3.639 → -3.680 |
| Stressed | 186 | 0.07792 | 0.07240 | 0.07248 | +0.1% (tie) | -2.127 → -2.132 |

The deep model's edge comes from calm and normal days, and it **does not improve on HAR-RV during stress**. Stressed days account for about two-thirds of the BiGRU's total squared error, which is why improving them is the main roadmap item. GARCH over-forecasts heavily on calm days. *Regimes are defined from realized volatility, so compare models within a row and not absolute errors across rows.*

### 5. Regime classification (seed-42 model)

| Class | Precision | Recall | F1 | Days |
|---|---|---|---|---|
| Calm | 0.57 | 0.75 | 0.65 | 309 |
| Normal | 0.40 | 0.43 | 0.41 | 236 |
| Stressed | 0.60 | 0.23 | 0.33 | 186 |

Macro F1: **0.464** · Accuracy: **51%** · Stressed ROC-AUC: **0.748**

The classifier ranks stressed days well (AUC 0.75): when it flags a day as Stressed it is right 60% of the time, but at the default cutoff it catches only 23% of stressed days. Tuning the decision threshold is on the roadmap.

### 6. Economic backtest: volatility targeting (2024 to 2026)

Weights at the close of day *t*: `w_t = min(σ_target / σ̂_(t+1), 1.0)`, with σ_target = 12%, long-only (no leverage), 0% yield on idle cash, and 5 bps per side for STT, brokerage and slippage.

| Strategy | Total Return | CAGR | Ann. Vol | Sharpe | Sortino | Max Drawdown |
|---|---|---|---|---|---|---|
| Buy & Hold Nifty 50 | **18.08%** | **5.90%** | 13.69% | **0.487** | **0.684** | **-15.77%** |
| GARCH(1,1) Vol-Target | 6.81% | 2.30% | 12.49% | 0.244 | 0.337 | -18.46% |
| EGARCH(1,1) Vol-Target | 9.66% | 3.23% | 12.37% | 0.319 | 0.445 | -17.52% |
| BiGRU + Attn Vol-Target | 10.70% | 3.57% | 12.93% | 0.336 | 0.470 | -17.69% |

- **Against model-based vol-targeting:** the BiGRU strategy has the highest return and Sharpe of the three (1.57× GARCH's return; Sharpe 0.336 vs. 0.244 and 0.319). Its drawdown is shallower than GARCH's but 0.2 points deeper than EGARCH's.
- **Against buy and hold:** it did not add value in this window, with lower return and Sharpe and a deeper maximum drawdown (-17.7% vs. -15.8%). 2024 to 2026 was largely a rising market with V-shaped recoveries, so cutting exposure after volatility spikes cost return, and single-day shocks cannot be anticipated by a next-day forecast.
- **Statistical caution:** over a roughly three-year window the standard error of an annualized Sharpe ratio is about 0.6, so the Sharpe differences among the vol-target strategies are within sampling noise. The backtest is illustrative, not proof of profitability.
- Idle cash earns 0% in these numbers. Liquid funds or T-bills would add roughly 6.5% p.a. on the cash portion; this is **not** simulated here.

*Example output of `run_backtest.py` for the last data date (2026-12-17): forecast volatility 10.30% annualized, predicted regime Normal (Stressed probability 22.7%), suggested exposure 100% equity.*

### 7. Interpretability: temporal attention

![Attention weights](outputs/figures/03_attention_weights.png)

The model puts most of its attention on the most recent trading days, with weight decaying as the lag grows. On the 20 most stressed days of the test set, weight shifts away from the latest day toward days -2 through -6, compared with the all-days average, which suggests the model looks further back when markets are stressed. Attention weights are descriptive, not causal.

---

## Figures

| | |
|---|---|
| ![Forecast vs actual](outputs/figures/01_volatility_comparison.png) | ![Regime timeline](outputs/figures/02_regime_timeline.png) |
| *Next-day volatility: actual vs. rolling GARCH(1,1) vs. BiGRU + Attention* | *Nifty 50 with days predicted Stressed marked, and P(Stressed) below* |
| ![Equity curve and drawdown](outputs/figures/04_backtest_equity_drawdown.png) | ![Attention weights](outputs/figures/03_attention_weights.png) |
| *Volatility-targeting equity curve and drawdowns* | *Temporal attention: all days vs. the 20 most stressed days* |

## Live dashboard

An interactive Streamlit dashboard for exploring the forecasts, regimes and volatility-targeting backtest is deployed at **https://niftyrisk-ai.streamlit.app/** (source: `app/dashboard.py`).

<!-- Add screenshots to docs/screenshots/ using these file names -->
![Dashboard: overview](docs/screenshots/dashboard_overview.png)
*Overview and latest signal*

![Dashboard: forecast and regime view](docs/screenshots/dashboard_forecast_regime.png)
*Volatility forecast and regime probabilities*

![Dashboard: backtest view](docs/screenshots/dashboard_backtest.png)
*Backtest and strategy comparison*

Run locally: `streamlit run app/dashboard.py`

---

## Project structure

```
app/                  Streamlit dashboard
data/raw/             Index, India VIX, constituent prices
data/processed/       Master features, GARCH forecasts, test predictions
outputs/figures/      Result plots
src/data/             download_data.py
src/features/         build_features.py
src/econometrics/     run_garch.py, run_har_rv.py
src/models/           train_hybrid_bigru.py, validate_significance.py,
                      run_ablation_and_regime.py, dm_test_full_linear.py
src/backtest/         run_backtest.py
src/explain/          generate_plots.py
docs/screenshots/     Dashboard screenshots
```

## How to reproduce

```bash
pip install -r requirements.txt
python src/data/download_data.py
python src/features/build_features.py
python src/econometrics/run_garch.py
python src/models/train_hybrid_bigru.py
python src/models/validate_significance.py
python src/econometrics/run_har_rv.py
python src/models/run_ablation_and_regime.py
python src/models/dm_test_full_linear.py
python src/backtest/run_backtest.py
python src/explain/generate_plots.py
streamlit run app/dashboard.py
```

---

## Limitations

- **No accuracy gain over a linear model on squared error.** The deep model is tied with full-feature OLS on RMSE. Its QLIKE advantage is real in these tests, but part of it reflects that the BiGRU is trained on QLIKE and OLS is not.
- **No improvement on stressed days.** The model matches HAR-RV there (+0.1%), and the regime classifier catches only 23% of stressed days at the default cutoff.
- **The model is "GARCH plus a learned correction."** Its volatility head is a residual over the rolling GARCH forecast, so it is not independent of that baseline.
- **Extreme single-day shocks are missed** by every model (for example, June 2024), and such days drive a large share of squared error.
- **The strategy did not beat buy and hold** in a mostly rising test window, and the Sharpe differences among strategies are within sampling error.
- **The test period contains no crash on the scale of 2020.** Performance in a severe, prolonged sell-off is untested.
- **Baselines use close-to-close returns** while the target is range-based, so some of the gap versus GARCH reflects information GARCH does not receive. HAR-RV and OLS are the like-for-like comparisons.
- **Small training set** (1,174 sequences), and the ablation and regime analyses use a single run. Cross-sectional features use today's Nifty 50 constituents, which introduces survivorship bias.

## Roadmap

- **Stressed-regime performance:** asymmetric or quantile loss that penalizes under-forecasting more, decision-threshold tuning on the validation set, and calibrated regime probabilities.
- **Fairer linear baselines:** fit OLS on log-volatility or with a QLIKE objective, and add GARCH-X with India VIX, so the comparison is like-for-like on the loss function.
- **Ensembling:** blend the linear and deep forecasts.
- **Strategy design:** include cash yield, add a no-trade band to cut turnover, scale exposure with the regime probability, and test other volatility targets.
- **Robust evaluation:** expanding-window (walk-forward) retraining, multi-seed regime and backtest results, bootstrap confidence intervals on Sharpe, and a test excluding extreme-event days.
- **Richer targets:** realized volatility from intraday data and multi-day horizons.

## Tech stack

Python · PyTorch · pandas · NumPy · `arch` · scikit-learn · statsmodels · Matplotlib · Streamlit

## Author

**Sarathi**
B.Tech CSE (AI/ML), S.R.M Institute of Science and Technology, Chennai
GitHub: [@SarathiStacks](https://github.com/SarathiStacks)

*Disclaimer: academic research project, not financial advice.*