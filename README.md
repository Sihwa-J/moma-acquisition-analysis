# MoMA Artwork Acquisition Pattern Analysis
**[Read the Full Technical Report (PDF)](moma-acquisition-lag-report.pdf)**

This project analyzes single-author artworks from the MoMA collection to predict:
* **Acquisition lag** (`Acquisition_Lag`): Years between creation and acquisition.
* **Rapid acquisition** (`Rapid01`): Whether a work is acquired within 5 years.

## Pipeline Summary

1. **Data Cleaning & Filtering (`R` / `data.table`)**
   * Filter single-author works with valid dates and dimensions ($n = 115,689$).
   * Engineer targets: `Acquisition_Lag` (`log1p`) and `Rapid01` ($\le 5$ yrs).

2. **Train / Test Split (80% / 20%, `seed = 7406`)**
   * Extract Top 30 `Medium` categories from the training set only to prevent data leakage.
   * Build two feature sets: Baseline (9 features) and Expanded (39 features).

3. **Modeling & Comparison**
   * **RQ1 (Regression):** Mean Benchmark vs. Baseline OLS vs. Expanded OLS.
   * **RQ2 (Classification):** Baseline Logistic Regression vs. k-NN (k = 25) vs. Random Forest (300 trees).

4. **Visualization & Portfolio Delivery (`Tableau Public`)**
   * Recombine train and test splits with `Medium_Top`, then export via `fwrite("moma_main_for_tableau.csv")`.
   * Build a 3-chart interactive dashboard and publish it in this GitHub README.

## 1. Project Overview & Data
- **Dataset:** MoMA Collection (`Artworks.csv`), filtered to single-author works. All records include valid creation dates, acquisition dates, and physical dimensions.
- **Train / Test Split:** 80% Training ($n = 92,551$) and 20% Test ($n = 23,138$), using a fixed seed (`set.seed(7406)`).
- **Target Variables:**
  - `Acquisition_Lag` (RQ1 Regression): Computed as `AccessionYear - ArtworkYear`. Values are log-transformed with `log1p()` to handle right skewness and preserve 0-year lags.
  - `Rapid01` (RQ2 Classification): Set to 1 if acquired within 5 years ($\le 5$ yrs), and 0 otherwise ($> 5$ yrs).
- **Feature Sets:**
  - **Baseline (9 features):** `Department`, `Height`, `Width`, and `ArtworkYear`.
  - **Expanded (39 features):** Adds the top 30 `Medium` categories from the training set to prevent data leakage. Remaining categories are grouped as `other_medium`.

## 2. Modeling Approach & Key Results

### RQ1: Predicting Continuous Acquisition Lag (OLS Regression)
I compare a mean-only benchmark against Baseline OLS (9 features) and Expanded OLS (39 features). Evaluation uses Test RMSE on the log scale.
- Adding the top 30 `Medium` categories reduces prediction error beyond the baseline model (**Expanded OLS Test RMSE = 1.0262**).

### RQ2: Classifying Rapid Acquisitions (`Rapid01`, $\le 5$ Years)
I evaluate linear baselines (**Logistic Regression**) against two non-linear models: **k-Nearest Neighbors (`k-NN`, k = 25)** and **Random Forest (300 trees)**. All models are tested on the 39-feature expanded dataset (except the 9-feature baseline) across 100 random 80:20 splits.

| Model | Features | Accuracy | ROC-AUC | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Logistic Regression** | 9 | 74.76% | 0.8036 | 0.6276 | 0.4516 | 0.5253 |
| **Expanded Logistic Regression** | 39 | 75.97% | 0.8136 | 0.6513 | 0.4793 | 0.5522 |
| **k-NN (k = 25)** *(Best Overall)* | 39 | **83.90%** | **0.9177** | 0.7639 | **0.6935** | **0.7270** |
| **Random Forest (300 trees)** | 39 | 81.25% | 0.8945 | **0.7715** | 0.5593 | 0.6485 |

#### Baseline Logistic Regression Odds Ratios (Reference: Architecture & Design)
| Feature | Odds Ratio (OR) | 95% CI | p-value |
| :--- | :---: | :---: | :---: |
| Dept: Drawings & Prints | 1.666 | [1.575, 1.762] | < 0.001 |
| Dept: Film | 0.066 | [0.024, 0.182] | < 0.001 |
| Dept: Fluxus collection | 0.044 | [0.022, 0.089] | < 0.001 |
| Dept: Media & Performance | 0.330 | [0.263, 0.415] | < 0.001 |
| Dept: Painting & Sculpture | 1.076 | [0.966, 1.198] | 0.183 |
| Dept: Photography | 0.731 | [0.685, 0.781] | < 0.001 |
| `ArtworkYear` | 1.041 | [1.041, 1.042] | < 0.001 |

#### Baseline Logistic Confusion Matrix ($N_{\text{test}} = 23,138$, Threshold = 0.50)
| Actual \ Predicted | Archiving (0, > 5 yrs) | Rapid (1, $\le 5$ yrs) | Recall / Specificity |
| :--- | :---: | :---: | :---: |
| **Archiving (0)** | 14,067 (TN) | 1,917 (FP) | 88.01% (Specificity) |
| **Rapid (1)** | 3,923 (FN) | 3,231 (TP) | 45.16% (Recall) |

- **Baseline Logistic Performance:** Accuracy = 74.76%, ROC-AUC = 0.8036, Precision = 0.6276, Recall = 0.4516, F1 = 0.5253.
- Due to a roughly **7:3 class imbalance**, the linear model misses **54.84%** (3,923 of 7,154) of actual rapid acquisitions. This motivates the **Random Forest (300 trees)** model to capture non-linear combinations of department, medium, size, and year.

## 3. Key Takeaways
1. **Department Differences:** *Drawings & Prints* has 1.666× higher odds of rapid acquisition than *Architecture & Design*. In contrast, *Fluxus*, *Film*, and *Media & Performance* show much lower odds, reflecting longer-term collecting patterns.
2. **Shift Toward Contemporary Works:** Each additional creation year (`ArtworkYear`) increases the odds of rapid acquisition by **4.1%**.
3. **Why Move Beyond Linear Models:** Overall accuracy alone masks poor minority-class recall under class imbalance (45.16% for baseline logistic regression). Non-linear models fix this—**k-NN (`k = 25`)** ranks first overall (83.90% accuracy, 0.9177 ROC-AUC, 69.35% recall), while **Random Forest** achieves the highest precision (77.15%).

## 4. Interactive Dashboard (Tableau Public)

[![MoMA Acquisition Dashboard](moma_acquisition_dashboard.png)](https://public.tableau.com/views/MoMAArtworkAcquisitionAnalysis/Dashboard1?:language=en-US&:sid=&:redirect=auth&:display_count=n&:origin=viz_share_link)

*Click the image above to explore the interactive dashboard on Tableau Public.*

### Key Visual Insights

* **Rapid Acquisition Rate by Department**
  * Rapid acquisition rates differ substantially across departments.
  * *Painting & Sculpture* (~37%) and *Drawings & Prints* (~36%) lead, followed by *Media and Performance* (~30%) and *Architecture & Design* (~26%).
  * In contrast, *Film* and *Fluxus Collection* remain below 5%.

* **Median Acquisition Lag Over Time (1929+)**
  * After MoMA's founding in 1929, median acquisition lag shows a clear downward trend.
  * It drops from about 45 years in 1929 to typically 1–3 years for works made in the 2010s–2020s.
  * Spikes around 1938 (~57 years), 1954 (~43–44 years), and 1971 (~34 years) likely reflect delayed bulk acquisitions or archive donations.
  * The flat segment from 1942 to 1953 indicates sparse data during the wartime and post-war period.

* **Median Acquisition Lag by Top Medium**
  * Acquisition speed varies widely by medium.
  * Historical photo and print techniques such as *collotype* (~107 years), *albumen silver print* (~105 years), and *letterpress* (~70 years) show the longest lags.
  * Contemporary media like *inkjet print* (~3 years) and *screenprint* (~3 years) are acquired much faster.
  * This strong contrast explains why adding `Medium_Top` features improves predictive performance over the baseline model.

## 5. How to Run
1. Download `Artworks.csv` from the official MoMA Collection dataset on GitHub and place it in the same directory as `moma_analysis_clean.R`.
2. Install required R packages (`data.table`, `moments`, `pROC`, `ranger`, `FNN`).
3. Run `moma_analysis_clean.R` to reproduce the OLS, Logistic Regression, k-NN (`k = 25`), and Random Forest results.
4. The script automatically exports the preprocessed dataset as `moma_main_for_tableau.csv` for Tableau Public visualization. 
