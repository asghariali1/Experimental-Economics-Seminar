import pandas as pd
import matplotlib.pyplot as plt
import os
from statsmodels.tsa.stattools import adfuller
#get the directory of the current script
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

# Define paths
data_file = os.path.join(script_dir, 'data/raw_data/final_merged.csv')
output_dir = os.path.join(script_dir, 'results/plots/variables/')

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Read the CSV file, skipping the first 3 metadata rows
df = pd.read_csv(data_file, skiprows=3)

# Skip the first column (date) and only use data columns
df = df.iloc[:, 1:]

print(f"Loaded data with shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Generate a plot for each column
for column in df.columns:
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df[column], linewidth=1.5, color='steelblue', label='Time Series')
    
    # Calculate and plot the mean as a horizontal line
    mean_value = df[column].mean()
    plt.axhline(y=mean_value, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_value:.4f}')
    
    # Perform ADF test
    adf_result = adfuller(df[column].dropna())
    adf_statistic = adf_result[0]
    p_value = adf_result[1]
    
    # Determine if stationary (p-value < 0.05)
    is_stationary = 'Stationary' if p_value < 0.05 else 'Non-Stationary'
    
    # Add ADF information to the plot
    adf_text = f'ADF Statistic: {adf_statistic:.6f}\np-value: {p_value:.6f}\n{is_stationary}'
    plt.text(0.02, 0.98, adf_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.title(f'Time Series: {column}', fontsize=14, fontweight='bold')
    plt.xlabel('Time Index', fontsize=12)
    plt.ylabel(column, fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    plt.tight_layout()
    
    # Save the plot
    filename = f'{column}.png'
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f'✓ Saved plot: {filename} | ADF: {adf_statistic:.6f} | p-value: {p_value:.6f} | {is_stationary}')

print(f'\n✓ All plots saved to {output_dir}')
