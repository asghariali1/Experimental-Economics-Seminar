import os 
#get the current script directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

import pandas as pd
import numpy as np

#import the predictiones from the results folder
predictions_path = os.path.join(script_dir, 'results', 'predictions_unadjusted.csv')
predictions_df = pd.read_csv(predictions_path)

MRF_predictions = predictions_df['MRF_Predicted_GDP'].values
BVAR_predictions = predictions_df['BVAR_GDP_Forecast'].values
actual_values = predictions_df['y_true'].values
elastic_net_predictions = predictions_df['y_pred_elastic_net'].values

# Calculate average of MRF and Elastic Net predictions
ensemble_predictions = (MRF_predictions + elastic_net_predictions) / 2

#caclulate RMSE
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

# Calculate RMSE for each model
rmse_results = {
    'Elastic Net': rmse(actual_values, elastic_net_predictions),
    'MRF': rmse(actual_values, MRF_predictions),
    'BVAR': rmse(actual_values, BVAR_predictions),
    'Ensemble (MRF + Elastic Net)': rmse(actual_values, ensemble_predictions)
}
# Print RMSE results
for model, error in rmse_results.items():
    print(f'RMSE for {model}: {error:.4f}')

#calcualte average absolute error percentage
def aape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# Calculate AAPE for each model
aape_results = {
    'Elastic Net': aape(actual_values, elastic_net_predictions),
    'MRF': aape(actual_values, MRF_predictions),
    'BVAR': aape(actual_values, BVAR_predictions),
    'Ensemble (MRF + Elastic Net)': aape(actual_values, ensemble_predictions)
}
# Print AAPE results
for model, error in aape_results.items():
    print(f'AAPE for {model}: {error:.4f}%')

#calculate R-squared
def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

# Calculate R-squared for each model
r_squared_results = {
    'Elastic Net': r_squared(actual_values, elastic_net_predictions),
    'MRF': r_squared(actual_values, MRF_predictions),
    'BVAR': r_squared(actual_values, BVAR_predictions),
    'Ensemble (MRF + Elastic Net)': r_squared(actual_values, ensemble_predictions)
}
# Print R-squared results
for model, r2 in r_squared_results.items():
    print(f'R-squared for {model}: {r2:.4f}')

# Save all results to a CSV file
results_df = pd.DataFrame({
    'Model': ['Elastic Net', 'MRF', 'BVAR', 'Ensemble (MRF + Elastic Net)'],
    'RMSE': [rmse_results['Elastic Net'], rmse_results['MRF'], rmse_results['BVAR'], rmse_results['Ensemble (MRF + Elastic Net)']],
    'AAPE (%)': [aape_results['Elastic Net'], aape_results['MRF'], aape_results['BVAR'], aape_results['Ensemble (MRF + Elastic Net)']],
    'R-squared': [r_squared_results['Elastic Net'], r_squared_results['MRF'], r_squared_results['BVAR'], r_squared_results['Ensemble (MRF + Elastic Net)']]
})
results_path = os.path.join(script_dir, 'results', 'model_performance_metrics.csv')
results_df.to_csv(results_path, index=False)
print(f'Model performance metrics saved to {results_path}')
print(f'Model performance metrics saved to {results_path}')