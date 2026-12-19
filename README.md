<div align="center">

# PawThon — QSR Demand Forecasting Engine
**🏆 1st Place Winner | 2026 HAVI – NIU Hackathon**

![Result](https://img.shields.io/badge/Result-1st%20Place%20Winner-gold?style=for-the-badge)
![Metric](https://img.shields.io/badge/Final%20wMAPE-0.1308%20(13.08%25)-brightgreen?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/Model-CatBoost%201.2-FFCC00?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Data-1.37M%20Records-blue?style=for-the-badge)

[**View Official Kaggle Writeup**](https://www.kaggle.com/competitions/2026-havi-niu-hackathon/writeups/new-writeup-1774573643951) · [**Methodology Write-Up (`project_writeup.docx`)**](./project_writeup.docx)

</div>

---

## Executive Summary

Built for the **2026 HAVI – Northern Illinois University Hackathon**, this project delivers an end-to-end machine learning forecasting pipeline predicting daily item-level demand for **50 menu items across 15 Midwest quick-service restaurants (QSRs)** over a **92-day horizon (Q4 2025)**.

Trained on **~1.37 million historical observations (Jan 2021 – Dec 2025)** enriched with weather, federal holidays, local events, and promotions, our final **iterative CatBoost architecture** achieved a **0.1308 wMAPE (13.08%)**—securing **1st Place Overall** while prioritizing interpretability, scalability, and real-world operational readiness.

---

## Business Problem & Operational Impact

In QSR supply chain management, inaccurate demand forecasting directly drives either **food waste (over-ordering)** or **stockouts and lost revenue (under-ordering)**. 

* **Forecast Scope:** 15 restaurant locations × 50 menu items × 92 consecutive days.
* **Key Metric — Weighted MAPE (wMAPE):** Unlike standard MAPE, wMAPE weights errors by sales volume, ensuring model improvements translate directly into high-impact inventory and staffing decisions.
* **Core Technical Constraint:** Standard time-series models rely on short-term lag features (e.g., yesterday's sales) that **do not exist** over a 92-day multi-step test horizon. Solving this data-leakage / availability gap became the foundation of our winning architecture.

---

## Key Results

### Model Iteration Progression
| Iteration | Approach | wMAPE | Key Takeaway |
| :--- | :--- | :---: | :--- |
| **v1** | Initial Baseline Design | `0.1582` | Strong initial benchmark using standard tabular features |
| **v2** | Iterative Pipeline (Bug) | `0.5138` | Identified critical multi-step error propagation issue |
| **v3 (Final)** | **Iterative CatBoost + 100+ Engineered Features** | **`0.1308`** | **1st Place Winning Submission (17.3% error reduction vs. v1)** |

### Error Distribution & Generalization
* **Menu Categories (8 Total):** Highly consistent across all product lines, ranging from **`0.1288` (Desserts)** to **`0.1345` (Combos)** with zero outlier categories.
* **Store Locations (15 Total):** Strong geographic generalization, ranging from **`0.1253` (Indianapolis Crossroads Eats)** to **`0.1383` (Cincinnati Riverfront Bites)**.

### Top Predictive Drivers (LightGBM Feature Importance)
| Rank | Feature | Importance | Operational Signal |
| :---: | :--- | :---: | :--- |
| 1 | `lag_364` | 4,219 | Same day last year (strongest single predictor) |
| 2 | `avg_temp_f` | 3,664 | Daily temperature sensitivity affecting foot traffic |
| 3 | `smonth_avg` | 3,528 | Historical same-month seasonal baseline |
| 4 | `is_holiday` | 2,697 | Federal holiday demand surges / closures |
| 5 | `lag_371` | 2,660 | Same weekday in the same week last year |
| 6 | `rd_enc` / `rm_enc` | 2,651 / 2,544 | Restaurant–Day-of-Week & Restaurant–Month target encodings |
| 7 | `precip_inches` | 2,636 | Rainfall impact on drive-thru & walk-in volume |

---

## Technical Architecture & Methodology

### 1. Data Preparation
* Sorted records hierarchically by `(restaurant, item, date)` to eliminate lag calculation leakage.
* Imputed ~5% missing values using **day-of-week median imputation**, preserving weekly demand cycles.
* Held out **Q4 2025** as the test set, with **Q4 2024** (primary, seasonally aligned) and **Q3 2025** (secondary stability check) for validation.

### 2. Feature Engineering (100+ Features)
* **Year-over-Year Lags:** `lag_364` and `lag_371` aligned weekday patterns across years.
* **Rolling & Volatility Metrics:** Multi-window rolling means, standard deviations, and min/max extremes.
* **Seasonal & Trend Signals:** Monthly/quarterly baselines, YoY growth rates, and cyclical **sine/cosine calendar encodings**.
* **External Regressors:** Daily temperature, precipitation, and weather interaction terms.
* **Continuous Holiday Proximity:** Replaced static binary holiday flags with smooth proximity signals to capture pre- and post-holiday ramp-ups.
* **Target Encoding:** Aggregated historical demand priors across item, store, category, and calendar groupings.

### 3. Modeling & Selection
* Evaluated **LightGBM 4.x**, **XGBoost 2.x**, and **CatBoost 1.2** trained with **Mean Absolute Error (MAE)** loss (aligned with wMAPE) and item-volume sample weighting.
* **Model Selection:** Single-model **CatBoost** outperformed all tested multi-model ensembles on validation—prioritizing production simplicity and generalization over forced complexity.

### 4. Iterative Multi-Step Forecasting Pipeline
To preserve lag-feature power over a 92-day horizon without data leakage:
1. Generate predictions for day $t$.
2. Feed predicted values forward into lag/rolling feature buffers for day $t + 1$.
3. Anchor predictions with stable long-term seasonal signals (`lag_364`, `smonth_avg`) to suppress compounding error across all 92 steps.

---

## Tech Stack
* **Language:** Python 3.11
* **Gradient Boosting Frameworks:** CatBoost 1.2, LightGBM 4.x, XGBoost 2.x
* **Data Processing:** Pandas, NumPy

---

## Repository Contents
```text
├── README.md                  # Project overview, methodology, and results
├── project_writeup.docx       # Full competition technical write-up
└── [add your notebooks/code]  # Training, feature engineering & inference scripts
