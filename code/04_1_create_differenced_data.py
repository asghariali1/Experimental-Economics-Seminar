"""
Script to create first-differenced versions of non-stationary variables
Based on stationarity test results
"""

import os
import pandas as pd
import numpy as np

# Set the script directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

# Load the raw data
csv_path = os.path.join(script_dir, 'data', 'BVAR_dataset_combined.csv')
data = pd.read_csv(csv_path)

print("Original data shape:", data.shape)
print("\nOriginal columns:", data.columns.tolist())

# List of non-stationary variables (from stationarity test results)
non_stationary_vars = [
     'BCIT', 'BSIT', 'BEIT', 'BCIT_B', 'BSIT_B', 'BEIT_B',
    'BCM_B', 'BSM_B', 'BEM_B', 'BCS_B', 'BSS_B', 'BES_B',
    'BCT_B', 'BST_B', 'BET_B', 'BCW_B', 'BSW_B', 'BEW_B',
    'BCR_B', 'BSR_B', 'BER_B', 'BCC_B', 'BSC_B', 'BEC_B',
    'CNB', 'MIII', 'TE', 'PII', 'PIMI', 'PICG',
    'CI', 'CPIF', 'CPIO', 'IR_US', 'EXR', 'UNE_T_15_64'
]

# List of stationary variables (keep as is)
stationary_vars = [
    'Month', 'M2', 'M3', 'OS', 'PIIG', 'PIDG', 'PINDG', 'PIE', 'VINOMCS'
]

# Create a copy of the data for differencing
data_diff = data.copy()

# Apply first difference to non-stationary variables
# For each non-stationary variable, replace with its first difference
for var in non_stationary_vars:
    if var in data_diff.columns:
        # Special handling for Year (time index) - difference it
        if var == 'Year':
            # Year should just be sequential, so diff will be mostly 1s with NaNs at start
            data_diff[var] = data_diff[var].diff()
        else:
            # For other variables, compute first difference
            data_diff[var] = data_diff[var].diff()
        print(f"Differenced: {var}")
    else:
        print(f"Warning: {var} not found in data")

# Remove the first row (will have NaN values due to differencing)
data_diff = data_diff.iloc[1:].reset_index(drop=True)

print(f"\nData shape after differencing: {data_diff.shape}")
print(f"Data shape after removing NaN row: {data_diff.shape}")

# Check for any remaining NaN values
nan_counts = data_diff.isna().sum()
if nan_counts.sum() > 0:
    print("\nNaN counts per column:")
    print(nan_counts[nan_counts > 0])
else:
    print("\nNo NaN values in differenced data ✓")

# Save the differenced data
output_path = os.path.join(script_dir, 'data', 'BVAR_dataset_combined_differenced.csv')
data_diff.to_csv(output_path, index=False)
print(f"\nDifferenced data saved to: {output_path}")

# Create a summary report
summary_report = []
summary_report.append("=" * 80)
summary_report.append("FIRST DIFFERENCING SUMMARY REPORT")
summary_report.append("=" * 80)
summary_report.append(f"\nOriginal data shape: {data.shape}")
summary_report.append(f"Differenced data shape: {data_diff.shape}")
summary_report.append(f"\nVariables differenced: {len(non_stationary_vars)}")
summary_report.append(f"Variables kept as-is (stationary): {len(stationary_vars)}")

summary_report.append(f"\nNon-stationary variables differenced:")
for i, var in enumerate(non_stationary_vars, 1):
    status = "✓" if var in data.columns else "✗ NOT FOUND"
    summary_report.append(f"  {i:2d}. {var:15s} {status}")

summary_report.append(f"\nStationary variables (kept as-is):")
for i, var in enumerate(stationary_vars, 1):
    status = "✓" if var in data.columns else "✗ NOT FOUND"
    summary_report.append(f"  {i:2d}. {var:15s} {status}")

summary_report.append(f"\nBasic statistics of differenced data:")
summary_report.append(str(data_diff.describe()))

report_text = "\n".join(summary_report)
print("\n" + report_text)

# Save report to file
report_path = os.path.join(script_dir, 'results', 'DIFFERENCING_REPORT.txt')
os.makedirs(os.path.dirname(report_path), exist_ok=True)
with open(report_path, 'w') as f:
    f.write(report_text)

print(f"\nReport saved to: {report_path}")

# Display sample of differenced data
print("\nSample of differenced data (first 5 rows):")
print(data_diff.head())
print("\nSample of differenced data (last 5 rows):")
print(data_diff.tail())
