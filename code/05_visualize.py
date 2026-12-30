# This script visualizes the results of all models
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle

# Set professional style
plt.style.use('seaborn-v0_8-darkgrid')

# Configure matplotlib for better looking plots
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

#get the current script directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root


# load the GDP forecasts from different models
forecasts_df = pd.read_csv(os.path.join(script_dir, 'results', 'predictions_unadjusted.csv'))

elastic_net_forecasts = forecasts_df[[ 'y_pred_elastic_net']]
mrf_forecasts = forecasts_df[[ 'MRF_Predicted_GDP']]
bvar_forecasts = forecasts_df[['BVAR_GDP_Forecast']]
actual_gdp = forecasts_df[['y_true']]

#create forcasrt date range from 1st quarter of 2023 to 3th quarter of 2024
forecast_dates = pd.date_range(start='2022-12-30', periods=len(actual_gdp), freq='QE')

# Import formatter
from matplotlib.ticker import FuncFormatter

def format_y(x, p):
    return f'{x:,.0f}'

# Plot 1: All forecasts
fig, ax = plt.subplots(figsize=(12, 7))

# Plot with professional colors
ax.plot(forecast_dates, actual_gdp, label='Actual GDP', color='#1f77b4', linewidth=2.5, marker='o', markersize=6)
ax.plot(forecast_dates, elastic_net_forecasts, label='Elastic Net Forecast', color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=5, alpha=0.8)
ax.plot(forecast_dates, mrf_forecasts, label='MRF Forecast', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=5, alpha=0.8)
ax.plot(forecast_dates, bvar_forecasts, label='BVAR Forecast', color='#d62728', linewidth=2, linestyle='--', marker='d', markersize=5, alpha=0.8)

# Enhanced styling
ax.set_xlabel('Date', fontsize=12, fontweight='bold')
ax.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax.set_title('GDP Forecasts Comparison: Actual vs. Predicted Values', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax.set_axisbelow(True)

# Enhanced legend
legend = ax.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend.get_frame().set_linewidth(1.2)

# Format axes to show complete numbers without scientific notation
ax.ticklabel_format(style='plain', axis='y')
ax.yaxis.set_major_formatter(FuncFormatter(format_y))

# Rotate x-axis labels for better readability
fig.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison.eps'), format='eps', bbox_inches='tight')

# Plot 1b: Actual GDP, MRF and Elastic Net forecasts only
fig_1b, ax_1b = plt.subplots(figsize=(12, 7))

# Plot with professional colors
ax_1b.plot(forecast_dates, actual_gdp, label='Actual GDP', color='#1f77b4', linewidth=2.5, marker='o', markersize=6)
ax_1b.plot(forecast_dates, elastic_net_forecasts, label='Elastic Net Forecast', color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=5, alpha=0.8)
ax_1b.plot(forecast_dates, mrf_forecasts, label='MRF Forecast', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=5, alpha=0.8)

# Enhanced styling
ax_1b.set_xlabel('Date', fontsize=12, fontweight='bold')
ax_1b.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax_1b.set_title('GDP Forecasts Comparison: Actual vs. Predicted Values (MRF & Elastic Net)', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax_1b.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax_1b.set_axisbelow(True)

# Enhanced legend
legend_1b = ax_1b.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend_1b.get_frame().set_linewidth(1.2)

# Format axes to show complete numbers without scientific notation
ax_1b.ticklabel_format(style='plain', axis='y')
ax_1b.yaxis.set_major_formatter(FuncFormatter(format_y))

# Rotate x-axis labels for better readability
fig_1b.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax_1b.set_facecolor('#f8f9fa')
fig_1b.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison_mrf_en.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison_mrf_en.eps'), format='eps', bbox_inches='tight')

# Plot 2: First year (first 4 quarters)
fig2, ax2 = plt.subplots(figsize=(12, 7))

first_year_data = actual_gdp.iloc[:4].values.flatten()
first_year_dates = forecast_dates[:4]
first_year_en = elastic_net_forecasts.iloc[:4].values.flatten()
first_year_mrf = mrf_forecasts.iloc[:4].values.flatten()
first_year_bvar = bvar_forecasts.iloc[:4].values.flatten()

# Plot with professional colors
ax2.plot(first_year_dates, first_year_data, label='Actual GDP', color='#1f77b4', linewidth=2.5, marker='o', markersize=8)
ax2.plot(first_year_dates, first_year_en, label='Elastic Net Forecast', color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=6, alpha=0.8)
ax2.plot(first_year_dates, first_year_mrf, label='MRF Forecast', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=6, alpha=0.8)
ax2.plot(first_year_dates, first_year_bvar, label='BVAR Forecast', color='#d62728', linewidth=2, linestyle='--', marker='d', markersize=6, alpha=0.8)

# Enhanced styling
ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
ax2.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax2.set_title('GDP Forecasts Comparison (First Year): Actual vs. Predicted Values', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax2.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax2.set_axisbelow(True)

# Enhanced legend
legend2 = ax2.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend2.get_frame().set_linewidth(1.2)

# Format axes to show complete numbers without scientific notation
ax2.ticklabel_format(style='plain', axis='y')
ax2.yaxis.set_major_formatter(FuncFormatter(format_y))

# Rotate x-axis labels for better readability
fig2.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax2.set_facecolor('#f8f9fa')
fig2.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison_first_year.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'gdp_forecasts_comparison_first_year.eps'), format='eps', bbox_inches='tight')
plt.show()


#plot the absolute forecast errors for each model as a bar chart
fig3, ax3 = plt.subplots(figsize=(14, 7))

# Calculate absolute errors
abs_error_en = np.abs(actual_gdp.values.flatten() - elastic_net_forecasts.values.flatten())
abs_error_mrf = np.abs(actual_gdp.values.flatten() - mrf_forecasts.values.flatten())
abs_error_bvar = np.abs(actual_gdp.values.flatten() - bvar_forecasts.values.flatten())

# Create quarter labels
quarters = [f'Q{i+1}' for i in range(len(actual_gdp))]

# Set up bar positions
x = np.arange(len(quarters))
width = 0.25

# Create bars
bars1 = ax3.bar(x - width, abs_error_en, width, label='Elastic Net', color='#ff7f0e', alpha=0.8)
bars2 = ax3.bar(x, abs_error_mrf, width, label='MRF', color='#2ca02c', alpha=0.8)
bars3 = ax3.bar(x + width, abs_error_bvar, width, label='BVAR', color='#d62728', alpha=0.8)

# Enhanced styling
ax3.set_xlabel('Quarter', fontsize=12, fontweight='bold')
ax3.set_ylabel('Absolute Forecast Error (Millions of Euros)', fontsize=12, fontweight='bold')
#ax3.set_title('Absolute Forecast Errors by Model and Quarter', fontsize=14, fontweight='bold', pad=20)
ax3.set_xticks(x)
ax3.set_xticklabels(quarters)

# Improve grid
ax3.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, axis='y')
ax3.set_axisbelow(True)

# Enhanced legend
legend3 = ax3.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend3.get_frame().set_linewidth(1.2)

# Format axes to show complete numbers without scientific notation
ax3.ticklabel_format(style='plain', axis='y')
ax3.yaxis.set_major_formatter(FuncFormatter(format_y))

# Add subtle background color
ax3.set_facecolor('#f8f9fa')
fig3.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'absolute_forecast_errors_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'absolute_forecast_errors_comparison.eps'), format='eps', bbox_inches='tight')
plt.show()

# Plot 4: Scatter plot - Predicted vs Actual values with 45-degree reference line
fig4, axes = plt.subplots(1, 3, figsize=(16, 5))

# Get actual values as 1D array
actual_values = actual_gdp.values.flatten()
en_predicted = elastic_net_forecasts.values.flatten()
mrf_predicted = mrf_forecasts.values.flatten()
bvar_predicted = bvar_forecasts.values.flatten()

# Set axis limits based on max actual GDP for X-axis
max_actual = actual_values.max()
min_actual = actual_values.min()

# Add padding to prevent dots at the edge
padding = (max_actual - min_actual) * 0.05
x_min = min_actual - padding
x_max = max_actual + padding

# Set Y-axis limits based on max predicted values for each model
max_en_pred = en_predicted.max()
max_mrf_pred = mrf_predicted.max()
max_bvar_pred = bvar_predicted.max()
max_all_pred = max(max_en_pred, max_mrf_pred, max_bvar_pred)

# Y-axis padding
y_padding = (max_all_pred - min_actual) * 0.05
y_min = min_actual - y_padding
y_max = max_all_pred + y_padding

# Plot 4.1: Elastic Net
axes[0].scatter(actual_values, en_predicted, color='#ff7f0e', s=100, alpha=0.7, edgecolors='black', linewidth=1.5)
axes[0].plot([x_min, x_max], [x_min, x_max], 'k--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlim(x_min, x_max)
axes[0].set_ylim(y_min, y_max)
axes[0].set_xlabel('Actual GDP', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Predicted GDP', fontsize=11, fontweight='bold')
axes[0].set_title('Elastic Net: Predicted vs Actual', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)
axes[0].set_facecolor('#f8f9fa')
axes[0].legend(fontsize=9)
axes[0].ticklabel_format(style='plain', axis='both')
axes[0].yaxis.set_major_formatter(FuncFormatter(format_y))
axes[0].set_xticklabels([])

# Plot 4.2: MRF
axes[1].scatter(actual_values, mrf_predicted, color='#2ca02c', s=100, alpha=0.7, edgecolors='black', linewidth=1.5)
axes[1].plot([x_min, x_max], [x_min, x_max], 'k--', linewidth=2, label='Perfect Prediction')
axes[1].set_xlim(x_min, x_max)
axes[1].set_ylim(y_min, y_max)
axes[1].set_xlabel('Actual GDP', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Predicted GDP', fontsize=11, fontweight='bold')
axes[1].set_title('MRF: Predicted vs Actual', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)
axes[1].set_facecolor('#f8f9fa')
axes[1].legend(fontsize=9)
axes[1].ticklabel_format(style='plain', axis='both')
axes[1].yaxis.set_major_formatter(FuncFormatter(format_y))
axes[1].set_xticklabels([])

# Plot 4.3: BVAR
axes[2].scatter(actual_values, bvar_predicted, color='#d62728', s=100, alpha=0.7, edgecolors='black', linewidth=1.5)
axes[2].plot([x_min, x_max], [x_min, x_max], 'k--', linewidth=2, label='Perfect Prediction')
axes[2].set_xlim(x_min, x_max)
axes[2].set_ylim(y_min, y_max)
axes[2].set_xlabel('Actual GDP', fontsize=11, fontweight='bold')
axes[2].set_ylabel('Predicted GDP', fontsize=11, fontweight='bold')
axes[2].set_title('BVAR: Predicted vs Actual', fontsize=12, fontweight='bold')
axes[2].grid(True, alpha=0.3)
axes[2].set_facecolor('#f8f9fa')
axes[2].legend(fontsize=9)
axes[2].ticklabel_format(style='plain', axis='both')
axes[2].yaxis.set_major_formatter(FuncFormatter(format_y))
axes[2].set_xticklabels([])

#fig4.suptitle('Prediction Accuracy: Scatter Plots with 45° Reference Line', fontsize=14, fontweight='bold', y=1.02)
fig4.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'predicted_vs_actual_scatter.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'predicted_vs_actual_scatter.eps'), format='eps', bbox_inches='tight')
plt.show()

# Plot 5: Error distribution of all models
fig5, axes_dist = plt.subplots(1, 3, figsize=(16, 5))

# Calculate errors (actual - predicted)
error_en = actual_values - en_predicted
error_mrf = actual_values - mrf_predicted
error_bvar = actual_values - bvar_predicted

# Plot 5.1: Elastic Net error distribution
axes_dist[0].hist(error_en, bins=8, color='#ff7f0e', alpha=0.7, edgecolor='black', linewidth=1.5)
axes_dist[0].axvline(error_en.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {error_en.mean():.2f}')
axes_dist[0].axvline(0, color='green', linestyle='-', linewidth=2, label='Perfect (0)')
axes_dist[0].set_xlabel('Forecast Error (Millions of Euros)', fontsize=11, fontweight='bold')
axes_dist[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes_dist[0].set_title('Elastic Net Error Distribution', fontsize=12, fontweight='bold')
axes_dist[0].grid(True, alpha=0.3, axis='y')
axes_dist[0].set_facecolor('#f8f9fa')
axes_dist[0].legend(fontsize=9)
axes_dist[0].xaxis.set_major_formatter(FuncFormatter(format_y))

# Plot 5.2: MRF error distribution
axes_dist[1].hist(error_mrf, bins=8, color='#2ca02c', alpha=0.7, edgecolor='black', linewidth=1.5)
axes_dist[1].axvline(error_mrf.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {error_mrf.mean():.2f}')
axes_dist[1].axvline(0, color='green', linestyle='-', linewidth=2, label='Perfect (0)')
axes_dist[1].set_xlabel('Forecast Error (Millions of Euros)', fontsize=11, fontweight='bold')
axes_dist[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes_dist[1].set_title('MRF Error Distribution', fontsize=12, fontweight='bold')
axes_dist[1].grid(True, alpha=0.3, axis='y')
axes_dist[1].set_facecolor('#f8f9fa')
axes_dist[1].legend(fontsize=9)
axes_dist[1].xaxis.set_major_formatter(FuncFormatter(format_y))

# Plot 5.3: BVAR error distribution
axes_dist[2].hist(error_bvar, bins=8, color='#d62728', alpha=0.7, edgecolor='black', linewidth=1.5)
axes_dist[2].axvline(error_bvar.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {error_bvar.mean():.2f}')
axes_dist[2].axvline(0, color='green', linestyle='-', linewidth=2, label='Perfect (0)')
axes_dist[2].set_xlabel('Forecast Error (Millions of Euros)', fontsize=11, fontweight='bold')
axes_dist[2].set_ylabel('Frequency', fontsize=11, fontweight='bold')
axes_dist[2].set_title('BVAR Error Distribution', fontsize=12, fontweight='bold')
axes_dist[2].grid(True, alpha=0.3, axis='y')
axes_dist[2].set_facecolor('#f8f9fa')
axes_dist[2].legend(fontsize=9)
axes_dist[2].xaxis.set_major_formatter(FuncFormatter(format_y))

#fig5.suptitle('Error Distribution by Model', fontsize=14, fontweight='bold', y=1.02)
fig5.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'error_distribution.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'error_distribution.eps'), format='eps', bbox_inches='tight')
plt.show()




#plot the long time time series of gdp 
#load the full gdp data
gdp_full_df = pd.read_csv(os.path.join(script_dir, 'data', 'gdp_quarterly_raw.csv'))

#get the date range from Year and Month columns
gdp_full_df['Date'] = pd.to_datetime(gdp_full_df[['Year', 'Month']].assign(DAY=1))

pred_start_date = 2023

# Plot 6: Full time series with predictions overlay
fig6, ax6 = plt.subplots(figsize=(14, 7))

# Plot historical GDP data
ax6.plot(gdp_full_df['Date'], gdp_full_df['GDP'], label='Historical GDP', color='#1f77b4', linewidth=2.5, marker='o', markersize=4)

# Plot predictions
ax6.plot(forecast_dates, elastic_net_forecasts.values.flatten(), label='Elastic Net Forecast', 
         color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=6, alpha=0.8)
ax6.plot(forecast_dates, mrf_forecasts.values.flatten(), label='MRF Forecast', 
         color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=6, alpha=0.8)
ax6.plot(forecast_dates, bvar_forecasts.values.flatten(), label='BVAR Forecast', 
         color='#d62728', linewidth=2, linestyle='--', marker='d', markersize=6, alpha=0.8)

# Add vertical line for prediction start
pred_start_datetime = pd.Timestamp(f'{pred_start_date}-01-01')
ax6.axvline(pred_start_datetime, color='gray', linestyle=':', linewidth=2.5, alpha=0.7, label='Prediction Start')

# Add shaded region for prediction period
ax6.axvspan(pred_start_datetime, forecast_dates[-1], alpha=0.1, color='gray', label='Forecast Period')

# Enhanced styling
ax6.set_xlabel('Date', fontsize=12, fontweight='bold')
ax6.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax6.set_title('Historical GDP and Model Forecasts Over Time', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax6.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax6.set_axisbelow(True)

# Enhanced legend
legend6 = ax6.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend6.get_frame().set_linewidth(1.2)

# Format axes to show complete numbers without scientific notation
ax6.ticklabel_format(style='plain', axis='y')
ax6.yaxis.set_major_formatter(FuncFormatter(format_y))

# Rotate x-axis labels for better readability
fig6.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax6.set_facecolor('#f8f9fa')
fig6.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'full_timeseries_with_forecasts.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'full_timeseries_with_forecasts.eps'), format='eps', bbox_inches='tight')
plt.show()

# Plot 7: Percentage error of different models
fig7, ax7 = plt.subplots(figsize=(12, 7))

# Calculate percentage errors
pct_error_en = ((actual_values - en_predicted) / actual_values) * 100
pct_error_mrf = ((actual_values - mrf_predicted) / actual_values) * 100
pct_error_bvar = ((actual_values - bvar_predicted) / actual_values) * 100

# Create quarter labels
quarters = [f'Q{i+1}' for i in range(len(actual_values))]

# Set up bar positions
x = np.arange(len(quarters))
width = 0.25

# Create bars
bars1 = ax7.bar(x - width, pct_error_en, width, label='Elastic Net', color='#ff7f0e', alpha=0.8)
bars2 = ax7.bar(x, pct_error_mrf, width, label='MRF', color='#2ca02c', alpha=0.8)
bars3 = ax7.bar(x + width, pct_error_bvar, width, label='BVAR', color='#d62728', alpha=0.8)

# Add a horizontal line at 0% for reference
ax7.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)

# Enhanced styling
ax7.set_xlabel('Quarter', fontsize=12, fontweight='bold')
ax7.set_ylabel('Percentage Error (%)', fontsize=12, fontweight='bold')
#ax7.set_title('Percentage Forecast Error by Model and Quarter', fontsize=14, fontweight='bold', pad=20)
ax7.set_xticks(x)
ax7.set_xticklabels(quarters)

# Improve grid
ax7.grid(True, alpha=0.3, linestyle='-', linewidth=0.5, axis='y')
ax7.set_axisbelow(True)

# Enhanced legend
legend7 = ax7.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend7.get_frame().set_linewidth(1.2)

# Add subtle background color
ax7.set_facecolor('#f8f9fa')
fig7.patch.set_facecolor('white')

# Add percentage signs to y-axis
ax7.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'percentage_error_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'percentage_error_comparison.eps'), format='eps', bbox_inches='tight')
plt.show()


#import the forecast_percentile.csv to plot confidence intervals of BVAR model
forecast_percentile = pd.read_csv(os.path.join(script_dir, 'results', 'forecast_percentile.csv'))       

five_percentile = forecast_percentile['5_percent']
twentyfive_percentile = forecast_percentile['25_percent']
fifty_percentile = forecast_percentile['Median']
seventyfive_percentile = forecast_percentile['75_percent']
ninetyfive_percentile = forecast_percentile['95_percent']

# Plot 8: BVAR Forecast with Confidence Intervals
fig8, ax8 = plt.subplots(figsize=(12, 7))
# Plot median forecast
ax8.plot(forecast_dates, fifty_percentile, label='BVAR Median Forecast', color="#2c0b0b", linewidth=2.5, marker='d', markersize=6, alpha=0.9)           
# Fill between 25th and 75th percentiles
ax8.fill_between(forecast_dates, twentyfive_percentile, seventyfive_percentile, color='#d62728', alpha=0.3, label='25th-75th Percentile Range')
# Plot actual GDP
ax8.plot(forecast_dates, actual_gdp, label='Actual GDP', color='black', linewidth=2, linestyle='--')    
# Enhanced styling
ax8.set_xlabel('Date', fontsize=12, fontweight='bold')
ax8.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax8.set_title('BVAR GDP Forecast with Confidence Intervals', fontsize=14, fontweight='bold', pad=20)
# Improve grid
ax8.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax8.set_axisbelow(True)
# Enhanced legend
legend8 = ax8.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend8.get_frame().set_linewidth(1.2)
# Format axes to show complete numbers without scientific notation
ax8.ticklabel_format(style='plain', axis='y')
ax8.yaxis.set_major_formatter(FuncFormatter(format_y))
# Rotate x-axis labels for better readability
fig8.autofmt_xdate(rotation=45, ha='right')
# Add subtle background color
ax8.set_facecolor('#f8f9fa')
fig8.patch.set_facecolor('white')
plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'bvar_forecast_with_confidence_intervals.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'bvar_forecast_with_confidence_intervals.eps'), format='eps', bbox_inches='tight')
plt.show()


#plot the log diff predictions of macro random forest and BVAR model from predictions_unadjusted_log_diff.csv
log_diff_forecasts_df = pd.read_csv(os.path.join(script_dir, 'results', 'logdiff_predictions.csv'))
log_diff_mrf_forecasts = log_diff_forecasts_df[['Predicted']]
log_diff_bvar_forecasts = log_diff_forecasts_df[['BVAR_GDP_Forecast']]
log_diff_actual_gdp = log_diff_forecasts_df[['True']]

# Plot 9: Log Difference Forecasts Comparison
fig9, ax9 = plt.subplots(figsize=(12, 7))

# Plot with professional colors
ax9.plot(forecast_dates, log_diff_actual_gdp, label='Actual GDP Log Diff', color='#1f77b4', linewidth=2.5, marker='o', markersize=6)
ax9.plot(forecast_dates, log_diff_mrf_forecasts, label='MRF Forecast Log Diff', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=5, alpha=0.8)
ax9.plot(forecast_dates, log_diff_bvar_forecasts, label='BVAR Forecast Log Diff', color='#d62728', linewidth=2, linestyle='--', marker='d', markersize=5, alpha=0.8)

# Add a horizontal line at 0 for reference
ax9.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

# Enhanced styling
ax9.set_xlabel('Date', fontsize=12, fontweight='bold')
ax9.set_ylabel('Log Difference (GDP)', fontsize=12, fontweight='bold')
#ax9.set_title('GDP Log Difference Forecasts Comparison', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax9.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax9.set_axisbelow(True)

# Enhanced legend
legend9 = ax9.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend9.get_frame().set_linewidth(1.2)

# Format axes
ax9.ticklabel_format(style='plain', axis='y')

# Rotate x-axis labels for better readability
fig9.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax9.set_facecolor('#f8f9fa')
fig9.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'log_difference_forecasts_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'log_difference_forecasts_comparison.eps'), format='eps', bbox_inches='tight')
plt.show()

# Plot 9b: Log Difference Forecasts - MRF vs Actual only
fig9b, ax9b = plt.subplots(figsize=(12, 7))

# Plot with professional colors
ax9b.plot(forecast_dates, log_diff_actual_gdp, label='Actual GDP Log Diff', color='#1f77b4', linewidth=2.5, marker='o', markersize=6)
ax9b.plot(forecast_dates, log_diff_mrf_forecasts, label='MRF Forecast Log Diff', color='#2ca02c', linewidth=2, linestyle='--', marker='^', markersize=5, alpha=0.8)

# Add a horizontal line at 0 for reference
ax9b.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

# Enhanced styling
ax9b.set_xlabel('Date', fontsize=12, fontweight='bold')
ax9b.set_ylabel('Log Difference (GDP)', fontsize=12, fontweight='bold')
#ax9b.set_title('GDP Log Difference Forecasts Comparison (MRF vs Actual)', fontsize=14, fontweight='bold', pad=20)

# Improve grid
ax9b.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax9b.set_axisbelow(True)

# Enhanced legend
legend9b = ax9b.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend9b.get_frame().set_linewidth(1.2)

# Format axes
ax9b.ticklabel_format(style='plain', axis='y')

# Rotate x-axis labels for better readability
fig9b.autofmt_xdate(rotation=45, ha='right')

# Add subtle background color
ax9b.set_facecolor('#f8f9fa')
fig9b.patch.set_facecolor('white')

plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'log_difference_forecasts_mrf.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'log_difference_forecasts_mrf.eps'), format='eps', bbox_inches='tight')
plt.show()


# create the average forecast of elastic net and MRF model
average_forecast = (elastic_net_forecasts.values.flatten() + mrf_forecasts.values.flatten()) / 2

# Plot 10: Average Forecast Comparison
fig10, ax10 = plt.subplots(figsize=(12, 7))
# Plot with professional colors
ax10.plot(forecast_dates, actual_gdp, label='Actual GDP', color='#1f77b4', linewidth=2.5, marker='o', markersize=6)
ax10.plot(forecast_dates, average_forecast, label='Average Forecast (Elastic Net + MRF)', color='#9467bd', linewidth=2, linestyle='--', marker='h', markersize=5, alpha=0.8)
# Enhanced styling
ax10.set_xlabel('Date', fontsize=12, fontweight='bold')
ax10.set_ylabel('GDP (Millions of Euros)', fontsize=12, fontweight='bold')
#ax10.set_title('Average GDP Forecast Comparison: Actual vs. Predicted Values', fontsize=14, fontweight='bold', pad=20)
# Improve grid
ax10.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax10.set_axisbelow(True)
# Enhanced legend
legend10 = ax10.legend(loc='best', framealpha=0.95, edgecolor='black', fontsize=10, frameon=True)
legend10.get_frame().set_linewidth(1.2)
# Format axes to show complete numbers without scientific notation
ax10.ticklabel_format(style='plain', axis='y')
ax10.yaxis.set_major_formatter(FuncFormatter(format_y))
# Rotate x-axis labels for better readability
fig10.autofmt_xdate(rotation=45, ha='right')
# Add subtle background color
ax10.set_facecolor('#f8f9fa')
fig10.patch.set_facecolor('white')  
plt.tight_layout()
# Save the plot
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'average_forecast_comparison.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(script_dir, 'results', 'plots', 'average_forecast_comparison.eps'), format='eps', bbox_inches='tight')

print("All plots have been generated and saved successfully.")