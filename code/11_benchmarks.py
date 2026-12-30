# This script compares the model forecasts with simple benchmark forecasts of GDP,
# for the main test period (2023 Q1 - 2025 Q3) and the COVID test period (2020).
import os
import numpy as np
import pandas as pd

script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

gdp_df = pd.read_csv(os.path.join(script_dir, 'data', 'gdp_quarterly_raw.csv'))
gdp = gdp_df['GDP'].values


def benchmark_forecasts(start, horizon):
    """Benchmarks for quarters start, ..., start + horizon - 1 (row numbers in gdp)."""
    t = np.arange(start, start + horizon)

    # Updated every quarter: GDP is observed up to the previous quarter
    forecasts = {
        'Last quarter (updated)': gdp[t - 1],
        'Same quarter last year (updated)': gdp[t - 4],
        'Same quarter last year x latest yearly growth (updated)': gdp[t - 4] * gdp[t - 1] / gdp[t - 5],
    }

    # Fixed origin: GDP is observed only up to the quarter before the test period
    path = list(gdp[:start])
    growth = gdp[start - 1] / gdp[start - 5]
    for _ in range(horizon):
        path.append(path[-4] * growth)
    forecasts['Same quarter last year x latest yearly growth (fixed origin)'] = np.array(path[start:])
    return forecasts


def evaluate(y, f):
    error = y - f
    return {
        'RMSE': np.sqrt(np.mean(error ** 2)),
        'AAPE (%)': np.mean(np.abs(error / y)) * 100,
        'R-squared': 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2),
    }


def compare(predictions_file, logdiff_file, mrf_column, start_year, output_file):
    predictions = pd.read_csv(os.path.join(script_dir, 'results', predictions_file))
    y = predictions['y_true'].values
    start = gdp_df.index[(gdp_df['Year'] == start_year) & (gdp_df['Month'] == 1)][0]
    # the forecasts must refer to the same quarters as the benchmarks
    assert np.allclose(y, gdp[start:start + len(y)])

    models = {
        'Elastic Net': predictions['y_pred_elastic_net'].values,
        'MRF': predictions['MRF_Predicted_GDP'].values,
        'BVAR': predictions['BVAR_GDP_Forecast'].values,
    }
    # The MRF levels above accumulate the predicted growth rates from the last training
    # quarter. The Elastic Net and the updated benchmarks observe GDP up to the previous
    # quarter, so the like-for-like MRF forecast applies its growth rate to that value.
    mrf_growth = pd.read_csv(os.path.join(script_dir, 'results', logdiff_file))[mrf_column].values
    models['MRF (updated)'] = gdp[start - 1:start - 1 + len(y)] * np.exp(mrf_growth / 100)
    models['Ensemble (MRF + Elastic Net)'] = (models['MRF'] + models['Elastic Net']) / 2

    rows = [{'Type': 'Model', 'Forecast': k, **evaluate(y, v)} for k, v in models.items()]
    rows += [{'Type': 'Benchmark', 'Forecast': k, **evaluate(y, v)}
             for k, v in benchmark_forecasts(start, len(y)).items()]
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(script_dir, 'results', output_file), index=False)
    print(f'\n{output_file}')
    print(table.round(2).to_string(index=False))


compare('predictions_unadjusted.csv', 'logdiff_predictions.csv', 'Predicted', 2023, 'benchmark_comparison.csv')
compare('predictions_unadjusted_COVID.csv', 'logdiff_predictions_COVID.csv', 'MRF_Predicted', 2020, 'benchmark_comparison_COVID.csv')
