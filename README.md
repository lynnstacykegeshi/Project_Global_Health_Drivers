# Global health drivers

What predicts life expectancy and child mortality across countries, and how far can the uncertainty of those predictions be trusted?

I built this project on two public sources, the World Bank World Development Indicators (WDI) and the OECD regional health statistics. It covers cleaning and exploring the data, baseline machine learning models, a Bayesian regression and a Gaussian process that return full predictive distributions, an evaluation on countries that no earlier step touched, and a spatial analysis of where and why the models miss.

## Main results

- On 41 held-out countries, the best model for life expectancy is a lasso regression on all indicators, with an RMSE of 2.54 years (R² 0.92). Gradient boosting (LightGBM) on all indicators reaches 2.89 years, and the two cannot be told apart statistically.
- A Bayesian regression on twelve interpretable drivers reaches 3.70 years (R² 0.83). It matches ridge regression and LightGBM on the same drivers, and it gives coefficients and predictive intervals.
- The intervals are too narrow. The 90% intervals of the Bayesian regression contain 81% of the test values, and the Gaussian process intervals contain 78% (life expectancy) and 71% (under-5 mortality).
- Geography is strong in the outcomes (Moran's I of 0.70 for life expectancy) and weak in the model errors (0.06 to 0.10 for life expectancy), since the indicators already carry it. The real geographic limit is transfer: when a whole world region is held out, the error of the lasso and LightGBM rises by 0.7 and 1.4 years, and Sub-Saharan Africa is the hardest region to predict.

## Data

| Source | What I used | Size after cleaning |
|---|---|---|
| World Bank WDI, bulk CSV | 1,447 indicators for 217 countries, 1990 to 2023 | Panel of 4,287 country-years, 201 countries, 750 indicators |
| OECD regional health status | Mortality and life expectancy at country, large-region (TL2) and small-region (TL3) level | About 250,000 rows, 1995 to 2020 |
| OECD regional life expectancy | Life expectancy by region | About 44,000 rows, 1990 to 2020 |
| Natural Earth | Country boundaries, 1:50 million | Used for maps and spatial neighbours |

The WDI panel is restricted to 2000 to 2021, to indicators missing in under 40% of country-years in that window, and to rows with at least half of the predictors observed. Two Central African Republic country-years are removed because each stands alone between years near 50 years of life expectancy, with values of 14.7 (2009) and 31.5 (2019). Rows with life expectancy outside 30 to 100 years are removed from the OECD files, which affected one Latvian region. The OECD files end at 2020, the last year before the number of reporting regions drops.

Notebook 01 downloads the WDI archive and the OECD tables itself. Both can be saved by hand in `data/raw` if a download fails.

## Approach

| Notebook | What it does | Runs on |
|---|---|---|
| `01_data_loading_and_cleaning` | Downloads and cleans the data, checks coverage and chooses the years and indicators | Local |
| `02_exploration` | Distributions, trends, the pandemic years, candidate drivers, regional gaps inside countries | Local |
| `03_baseline_models` | Median reference, ridge, lasso and LightGBM with country-grouped cross-validation; sets the train and test countries | Local |
| `04_bayesian_regression` | Bayesian regression in PyMC and a Gaussian process with predictive intervals; calibration check | Google Colab |
| `05_evaluation` | All seven models on the test countries, with bootstrap intervals and paired comparisons | Local |
| `06_spatial_analysis` | Maps, Moran's I, leave-one-region-out validation and coordinates as features | Google Colab |

A few decisions shaped the design:

- **Country-grouped splits.** The rows of one country are strongly correlated, so every cross-validation fold keeps a country's rows together, and 20% of the countries (41, stratified by income group) are set aside until `05_evaluation`.
- **Two feature sets.** The drivers set holds ten candidate indicators plus year and a 2020 to 2021 indicator. The all-predictors set holds every indicator whose name does not describe mortality, life expectancy, survival or death, which would restate the outcome.
- **Bayesian model.** A Student-t likelihood limits the pull of extreme country-years. Region intercepts and region-specific noise scales are partially pooled, and the coefficients share a shrinkage scale. Predictions for a new country come from posterior predictive draws.
- **Outcomes.** Life expectancy is modelled in years and under-5 mortality as its logarithm.

## Results

### The data

![Outcome trends by income group and region](../outputs/02_exploration/figures/outcome_trends.png)

Life expectancy rose in every income group from 2000 to 2019, by about 11 years in low income countries and about 5 in high income countries. Every group dips in 2020 and 2021, and the largest median declines are in upper middle income countries and in Latin America, at about two years.

![Candidate drivers against life expectancy, 2019](../outputs/02_exploration/figures/candidate_drivers_2019.png)

Inside countries, life expectancy differs between regions by a median of 2.5 to 3 years at the large-region level. The gap in 2019 is widest in Colombia (16.0 years), Russia (15.8), Canada (12.3), France (8.3) and the United States (6.5). The Canadian gap includes Nunavut and the French gap includes the overseas regions. For the same set of regions in the first and last year, 21 of 27 countries changed by less than a year.

### Test accuracy

Test results on the 41 held-out countries. The interval is a 95% bootstrap interval from resampling countries.

| Model | Life expectancy RMSE (years) | 95% interval | R² | Under-5 mortality RMSE (log) | R² |
|---|---|---|---|---|---|
| Lasso, all predictors | **2.54** | 2.00 to 3.12 | 0.92 | **0.302** | 0.93 |
| LightGBM, all predictors | 2.89 | 2.19 to 3.64 | 0.90 | 0.340 | 0.91 |
| Gaussian process, drivers | 3.34 | 2.67 to 4.05 | 0.86 | 0.423 | 0.86 |
| LightGBM, drivers | 3.69 | 2.89 to 4.49 | 0.83 | 0.409 | 0.87 |
| Ridge, drivers | 3.70 | 2.74 to 4.64 | 0.83 | 0.480 | 0.82 |
| Bayesian regression, drivers | 3.70 | 2.88 to 4.53 | 0.83 | 0.391 | 0.88 |
| Median by income group and year | 5.24 | 3.93 to 6.53 | 0.66 | 0.695 | 0.62 |

![Test RMSE with 95% intervals](../outputs/05_evaluation/figures/test_rmse_with_intervals.png)

With 41 countries the intervals are about a year wide, so I compared models on the same bootstrap samples. The lasso has a lower life expectancy error than the Bayesian regression by 1.16 years (interval 0.62 to 1.68), and a lower under-5 error by 0.09 (0.04 to 0.13). The lasso and LightGBM on all indicators cannot be told apart. On the same twelve drivers, the Bayesian regression, ridge and LightGBM have the same life expectancy error. The Gaussian process sits 0.36 years below the Bayesian regression (interval −0.68 to −0.01) for life expectancy, and the two are equal for under-5 mortality.

In cross-validation on the training countries, the Bayesian regression reached 3.25 years, which the test countries did not reproduce. The test set is small, and I take the paired comparisons as the reliable part.

### How far to trust the intervals

![Calibration on the test countries](../outputs/05_evaluation/figures/test_calibration.png)

A calibrated 90% interval contains the observed value in 90% of cases. On the test countries the Bayesian regression contains 81% for both outcomes, and the Gaussian process 78% for life expectancy and 71% for under-5 mortality. Coverage is lowest in high income countries (71% and 69% for the Bayesian regression), a group that rests on a small number of countries. Cross-validation gave 85% for the Bayesian regression.

I think the cause is that the models cannot know a new country's persistent offset. In the plot of predictions over time, Uganda sits above its predicted line for most years and Slovakia below it, and the model has to cover that offset with a wider interval. A country-level random intercept is the next change I would test.

### Which indicators matter

![Posterior coefficients of the Bayesian regression](../outputs/04_bayesian_regression/figures/coefficients_life_expectancy.png)

Per standard deviation of each indicator, GDP per capita (+1.66 years), health spending (+1.18), the UHC infectious disease index (+1.02) and electricity access (+0.89) carry the largest positive coefficients. HIV incidence (−2.05), tuberculosis incidence (−1.80) and child anemia (−1.39) carry the largest negative ones, and 2020 to 2021 adds −0.37 years on top of the year trend. The sampler is healthy, with a largest R-hat of 1.01, an effective sample size of at least 957 and no divergent transitions in any of the cross-validation fits.

These are conditional associations. Basic sanitation has a negative coefficient (−0.46), because it moves together with electricity access, income and drinking water.

### Geography

![Maps of the outcomes, 2019, and the change to 2021](../outputs/06_spatial_analysis/figures/outcome_maps.png)

Life expectancy and under-5 mortality are strongly clustered in space (Moran's I of 0.70 and 0.74 in 2019, p = 0.001). The country errors of the lasso and LightGBM are only weakly clustered (Moran's I of 0.06 to 0.10 for life expectancy), and adding country coordinates as features does not change their accuracy. The indicators already carry the geography.

![Life expectancy RMSE with country folds and with a whole region held out](../outputs/06_spatial_analysis/figures/country_folds_vs_region_holdout.png)

Holding out one world region at a time shows the real limit. The lasso moves from 2.71 to 3.42 years, LightGBM from 2.85 to 4.29 and ridge on the drivers from 4.07 to 4.45. Sub-Saharan Africa is the hardest region to predict from the others, with an RMSE of 4.97 for the lasso and 7.15 for LightGBM, since the training regions contain no comparable countries.

For a Gaussian process on the drivers alone, a coordinate kernel lowers the life expectancy error from 5.38 to 4.90 years and removes the clustering of its errors, and it raises the error when a region is held out. The coordinates stand in for drivers that the model does not have.

## Limitations

- The 90% intervals are too narrow on unseen countries, and I have not yet added a country-level random intercept.
- The Bayesian regression uses twelve indicators. The all-indicator models give lower errors, and the price of the interpretable model is about 1.2 years.
- WDI life expectancy and child mortality are modelled estimates, so the models learn the structure of those estimates. Crisis years such as Somalia 2011 and South Sudan 2015 to 2017 sit far from the predictions.
- 2020 and 2021 have higher errors on the test countries, and a single pandemic term does not capture how much the impact differed between countries.
- With 41 test countries the intervals on accuracy are wide, and the income group results rest on a few countries each.
- The coefficients are associations, and correlated indicators change each other's signs.
- Region hold-out validation covers the baseline models only. The Bayesian regression is not refitted there.
- The Gaussian process in `06_spatial_analysis` uses the ten candidate drivers of notebook 03, and its errors are not comparable with the Gaussian process of notebook 04, which uses the twelve shortlisted indicators.
- The OECD regional data is explored and not modelled. The regional boundaries are not mapped, since I did not find a boundary file for the OECD regions.

## How to run

The project folder is expected to be called `Project_Global_Health_Drivers`, and the notebooks find it by name.

**Local (notebooks 01, 02, 03, 05).** Python 3.12 with pandas, numpy, scipy, scikit-learn, matplotlib and LightGBM. Run the notebooks in order. Notebook 01 downloads the data into `data/raw` and writes the cleaned files to `data/cleaned`.

**Google Colab (notebooks 04 and 06).** Both notebooks mount Google Drive and read from the same project folder, so copy `data/cleaned` and `outputs/03_baseline_models` to `My Drive/Project_Global_Health_Drivers`. Notebook 04 installs PyMC, notebook 06 uses the geopandas that Colab provides, and the downloaded outputs of 04 go into `outputs/04_bayesian_regression` before running `05_evaluation`. A CPU runtime is enough for both. Notebook 04 takes the longest, and the `QUICK` switch in its first step shortens the chains for a first run.

## Repository layout

```
Project_Global_Health_Drivers/
├── data/
│   ├── raw/         downloaded files, left unchanged
│   └── cleaned/     written once by notebook 01
├── documents/       this README
├── notebooks/       01 to 06
└── outputs/         one folder per notebook, with figures, tables and logs
```

## Tools

pandas, numpy, scikit-learn (ridge, lasso, Gaussian processes), LightGBM, PyMC and ArviZ, geopandas, matplotlib and scipy.
