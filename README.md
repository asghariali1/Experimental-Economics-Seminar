# Forecasting German GDP with Elastic Net, Macroeconomic Random Forest and Bayesian VAR

Seminar project from my Master's studies. It compares a penalised regression, a machine-learning model and a Bayesian time-series model for predicting quarterly German GDP from 44 monthly indicators, over 2023 Q1 to 2025 Q3. A separate exercise looks at the 2020 COVID-19 shock.

![Actual GDP and model forecasts, 2023 Q1 to 2025 Q3](results/plots/gdp_forecasts_comparison.png)

## Results

Test period: 2023 Q1 to 2025 Q3 (11 quarters). GDP is in millions of euros, not seasonally adjusted.

Forecasts differ in the GDP data they can use, so they are compared in two groups.

**Updated every quarter** (GDP known up to the previous quarter)

| Forecast | RMSE | Mean abs. % error | R² |
|---|---:|---:|---:|
| *Benchmark: same quarter last year × latest yearly growth* | **9,246** | **0.66** | **0.88** |
| Macroeconomic Random Forest (MRF) | 10,110 | 0.77 | 0.85 |
| *Benchmark: last quarter* | 19,281 | 1.57 | 0.47 |
| Elastic Net | 20,491 | 1.67 | 0.40 |
| *Benchmark: same quarter last year* | 42,105 | 3.68 | -1.54 |

**GDP level built up from 2022 Q4** (no later GDP levels used)

| Forecast | RMSE | Mean abs. % error | R² |
|---|---:|---:|---:|
| MRF, accumulated growth | **34,192** | **2.64** | **-0.67** |
| Bayesian VAR | 44,727 | 3.55 | -1.87 |
| *Benchmark: same quarter last year × latest yearly growth* | 73,970 | 5.67 | -6.84 |

- The MRF is the strongest model. It halves the error of the Elastic Net but does not beat a simple benchmark that combines the seasonal pattern with the latest yearly growth.
- The Elastic Net does slightly worse than repeating last quarter's GDP.
- The BVAR beats the benchmark that uses the same information. The accumulated MRF does too, but it also uses indicators and GDP growth lags observed during the test period.

The figure above shows the accumulated MRF path. The average of the Elastic Net and that path has an RMSE of 18,047.

### COVID-19 exercise (2020)

| Forecast | RMSE | Mean abs. % error |
|---|---:|---:|
| Elastic Net | 80,322 | 7.42 |
| MRF, updated every quarter | 55,239 | 5.66 |
| MRF, accumulated growth | 63,309 | 6.41 |
| Bayesian VAR | 42,083 | 3.52 |
| *Benchmark: same quarter last year* | **37,303** | **3.11** |

No model anticipates the collapse in 2020 Q2, and none beats using the 2019 values. All benchmarks are in `results/benchmark_comparison_COVID.csv`.

## Data

The common sample runs from 2005 Q1 to 2025 Q3 (83 quarters).

| Group | Variables |
|---|---|
| Target | Quarterly German GDP |
| Business surveys | Climate, situation and expectations for industry and trade, manufacturing, services, trade, wholesaling, retailing and construction |
| Real activity | Production indices by type of goods, construction, new orders, overnight stays, tourism employment |
| Prices and money | Consumer prices (overall and food), M2, M3 |
| Other | US interest rate, exchange rate, unemployment rate (ages 15 to 64) |

The first rows of `data/raw_data/final_merged.csv` give the description and short name of most series.

## Methods

**Mixed frequencies.** For the Elastic Net and MRF, each quarter is matched with the indicator values of its first month and the three months before it, plus four quarterly lags of GDP (180 predictors). The BVAR uses three-month averages ending in the first month of the quarter.

**Elastic Net** (`02`). Predicts the level of GDP. The penalty is chosen by five-fold time-series cross-validation on the training sample (2006 Q1 to 2022 Q4), which selects a pure Lasso penalty.

**Macroeconomic Random Forest** (`03`). Predicts GDP log growth using the 15 predictors with the largest Elastic Net coefficients. MRF (Goulet Coulombe) lets the coefficients of a linear equation vary through a random forest. Here the fourth lag of GDP growth, with a slightly noisy copy, drives that variation, and the other 14 predictors enter the linear equation. Hyperparameters are chosen on the last eight training quarters, and the model is then refitted on the full training sample.

**Bayesian VAR** (`04`). Four lags, with Minnesota, sum-of-coefficients and single-unit-root priors and hierarchical selection of prior tightness. Non-stationary indicators are differenced, and one of each pair of indicators with a correlation above 0.95 is dropped.

**Benchmarks** (`11`). Simple rules based only on past GDP, evaluated on the same quarters as the models.

**COVID-19 exercise** (`07` to `10`). The Elastic Net and MRF are re-estimated without 2020 and used to predict its four quarters. Later data stay in their training sample, so for these two models it tests robustness to an extreme event and is not a real-time forecast. The BVAR is trained up to 2019 Q4 and forecasts 2020.

## Limitations

- **Different information sets.** The Elastic Net and MRF use observed indicators and GDP lags throughout the test period. The BVAR forecasts all 11 quarters from 2022 Q4 without updating, which is a harder task.
- **Small samples.** There are 68 training quarters for 180 predictors, and only 11 test quarters. The Elastic Net keeps 178 predictors and fits the training data almost perfectly, which points to overfitting.
- **Revised data.** The data are not real-time vintages, and publication delays are ignored. Indicators are standardised with the full sample in the MRF and in the main BVAR.
- **BVAR sampling.** In the main model, the sampler for the prior hyperparameters accepts only about 3% of its draws, against a target of 25 to 45%, so convergence should be checked.
- **BVAR intervals.** The plotted bands accumulate quarterly quantiles, which overstates uncertainty about the level of GDP.

## Repository structure

```
├── run_all.py               Runs the full pipeline in order
├── requirements.txt         Python packages
├── install_packages.R       R packages
├── code/
│   ├── 00_plot_variables.py             Indicator plots with ADF tests (optional)
│   ├── 01_variables_creator.py          Quarterly dataset with monthly lags
│   ├── 01_variables_creator_for_last_obs.py   Predictors for 2025 Q4 (optional)
│   ├── 02_Elastic_net.py
│   ├── 03_MRF.r
│   ├── 04_0create_variablesforBVAR.py   Quarterly averages for the BVAR
│   ├── 04_1_create_differenced_data.py
│   ├── 04_BVAR.r
│   ├── 05_visualize.py
│   ├── 06_metrics_calculator.py
│   ├── 07 to 10                         COVID-19 versions of the models and plots
│   └── 11_benchmarks.py                 Comparison with simple benchmarks
├── data/
│   ├── raw_data/            Input series
│   ├── intermediate_data/   Cleaned and merged monthly data
│   └── *.csv                Model-ready datasets
└── results/                 Forecasts, metrics, coefficients and plots
```

## Running the code

Requires Python 3 and R.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
Rscript install_packages.R
python run_all.py
```

Scripts can also be run one at a time, in numerical order. Running the pipeline overwrites the files in `results/`.

## References

- Goulet Coulombe, P. *The Macroeconomy as a Random Forest*. R package: [philgoucou/macrorf](https://github.com/philgoucou/macrorf)
- Kuschnig, N. and Vashold, L. *BVAR: Bayesian Vector Autoregressions with Hierarchical Prior Selection in R*. [CRAN package](https://cran.r-project.org/package=BVAR)
- Zou, H. and Hastie, T. (2005). Regularization and Variable Selection via the Elastic Net. *Journal of the Royal Statistical Society: Series B*, 67(2), 301–320.
