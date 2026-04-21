# Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern Assignment

---

## Quick Start

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Place both CSVs in `data/`:
```
data/
  fear_greed_index.csv
  historical_data.csv
```

```bash
jupyter notebook analysis.ipynb
# or run headless:
jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis_executed.ipynb
```

---

## Dataset Overview

| Dataset | Rows | Columns | Date Range |
|---------|------|---------|------------|
| Fear/Greed Index | 2,644 | 4 | 2018-02-01 → 2025-05-02 |
| Hyperliquid Trades | 211,224 | 16 | 2023-03-28 → 2025-06-15 |
| **Matched (overlap)** | **184,263** | — | **2023-03-28 → 2025-05-02** |

- **32 unique trader accounts**, 246 unique coins
- Top coins by trade count: HYPE (68k), @107 (30k), BTC (26k), ETH (11k), SOL (10k)
- Timestamp in trades is Unix milliseconds; aligned to daily UTC dates
- No missing values in either dataset after parsing

---

## Methodology

### Part A — Data Preparation
- Parsed Unix-ms timestamps in trades → UTC date
- Joined sentiment onto trades by date (left join)
- Classified directions: `Buy/Open Long → Long`, `Sell/Close Long/Short → Short`
- Built daily per-trader metrics: PnL sum, trade count, win rate, avg size, long/short ratio
- Built account-level aggregates: total PnL, win rate, trades/day, PnL volatility (std), consistency (CV)
- Three segmentation axes: Trade Frequency (tercile), Net PnL (loser/winner), Win-Rate Consistency (<40% / 40–60% / >60%)

### Part B — Analysis
Five-class sentiment (Extreme Fear → Extreme Greed) for granular analysis; binary (Fear/Neutral/Greed) for segment cross-tabs.

### Bonus — Clustering & Prediction
- K-Means (k=4) on (trades/day, win rate, PnL std, avg size, PnL CV) → 4 archetypes
- Gradient Boosting classifier predicting next-day profitability using lagged features + sentiment encoding. Cross-validated AUC = **0.750**

---

## Key Findings

### Finding 1 — Fear Days Drive Hyper-Activity, Not Panic
Fear days average **4,183 trades/day** (vs 1,134 on Greed days) — a **3.7× spike**. Median daily PnL on Fear days is **$81,389**, the highest of any regime. The Long/Short ratio hits **254×** on Fear days: traders are aggressively accumulating long positions during dips. This is contrarian accumulation behavior, not panic selling.

### Finding 2 — Neutral Sentiment is the Real Danger Zone
Neutral days produce the **lowest win rate (26%)** and a **negative median PnL (–$0.42)**. Choppy, directionless markets punish all trader types. Inconsistent traders suffer most, with mean losses exceeding their Greed-day gains.

### Finding 3 — Consistent Winners Are Regime-Agnostic
Traders with avg win rate >60% maintain positive PnL across all sentiment regimes. Their edge is discipline and position sizing, not sentiment timing. The Inconsistent segment shows wild variance between Fear and Greed outcomes — a hallmark of emotional, reactive trading.

### Finding 4 — Model: Prior Win Rate is the Best Predictor
Feature importance from the profitability predictor: `winrate_lag1` (prior-day win rate) is the dominant signal (importance ~0.45), followed by `fg_val_lag1` (Fear/Greed index value). Raw sentiment encoding contributes less than the quantitative F/G score — confirming that magnitude matters, not just direction.

---

## Strategy Recommendations

### Strategy 1 — "Fear-Dip Accumulation with Position Caps"
**During Fear/Extreme Fear days:** Traders with a documented win rate above 50% should increase long exposure (up to 1.5× normal position size). The data confirms Fear days generate both the highest median PnL and highest win rates. Hard rule: cap maximum drawdown at 15% of daily capital — the fat left tail on Fear days shows catastrophic losses are possible for undisciplined accounts. This strategy is specifically suited to the **Selective Winner** and **Consistent** segments; High-Risk Swingers should keep normal sizing.

### Strategy 2 — "Neutral Day Defensive Mode"
**During Neutral sentiment days:** Reduce trade frequency to <50% of baseline and avoid new position opens without a strong directional catalyst. Neutral days produce the worst win rate (26%) and negative median PnL across all segments. **For Inconsistent traders:** halt new position opens entirely on Neutral days. The data shows this segment's mean loss on Neutral days exceeds their mean gain on Greed days — net-negative expected value.

| Sentiment | Action | Segment |
|-----------|--------|---------|
| Extreme Fear | Aggressive long accumulation, hard stop at –15% daily | Consistent Winners |
| Fear | Increase long frequency 1.5×, trail stops tightly | Selective Winners |
| Neutral | Reduce frequency 50%, no new positions | All segments |
| Greed | Normal sizing, harvest open profits | All |
| Extreme Greed | Reduce size, consider short hedges | High-Risk Swingers |

---

## Output Charts

| File | Insight |
|------|---------|
| `chart1_performance.png` | Median PnL, win rate, distribution by sentiment regime |
| `chart2_behavior.png` | Trade frequency, size, L/S ratio, % winning days by regime |
| `chart3_segments.png` | Median PnL across frequency / PnL / consistency segments × sentiment |
| `chart4_cumulative_pnl.png` | Market-level cumulative PnL timeline coloured by sentiment |
| `chart5_heatmap.png` | Median PnL heatmap: consistency segment × sentiment |
| `chart6_long_short.png` | Long vs Short trade mix % by sentiment |
| `bonus_elbow.png` | K-Means elbow curve |
| `bonus_radar.png` | 4-archetype radar chart |
| `bonus_feature_importance.png` | Profitability model feature importance (AUC=0.750) |

---

*Submission — April 2026*
