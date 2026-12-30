import pandas as pd
import os
#get the directory of the current script
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
#import the 3 last months from csv
last3 = pd.read_csv(os.path.join(script_dir, 'data','raw_data', 'final_merged_for_pred2025Q4.csv'), skiprows=3)

# Store original column names
original_cols = last3.columns.tolist()

# Create lagged variables with proper naming (matching num_lags_monthly=3 in training data)
lagged_data = {}
for col in original_cols:
    lagged_data[f'{col}_lag_0'] = last3[col].values
    lagged_data[f'{col}_lag_1'] = last3[col].shift(1).values
    lagged_data[f'{col}_lag_2'] = last3[col].shift(2).values
    lagged_data[f'{col}_lag_3'] = last3[col].shift(3).values

last3 = pd.DataFrame(lagged_data)

#print the head of last3
print("\nLast 3 months data head:")
print(last3.head())

# Extract the last row for prediction - use the shifted values directly
last_row = last3.iloc[-1:].copy()  # Get the last row (with all lag columns already computed)

# Remove Month/year columns as they're not used in the model
last_row = last_row.loc[:, ~last_row.columns.str.contains('Month/year', na=False)]

# Fill any remaining NaN values using forward fill on the entire dataframe first
last3_filled = last3.ffill()  # Use ffill() instead of deprecated fillna(method='ffill')
last_row = last3_filled.iloc[-1:].copy()
last_row = last_row.loc[:, ~last_row.columns.str.contains('Month/year', na=False)]

# Keep all columns - don't drop NaN (they should be minimal and expected)

#improt gdp df
gdp_df = pd.read_csv(os.path.join(script_dir, 'data', 'gdp_quarterly_raw.csv'))

#keep the last 4 quarters
last_4_quarters = gdp_df.tail(4).reset_index(drop=True)

#add GDP_lag_1, GDP_lag_2, GDP_lag_3, GDP_lag_4 to last_row
last_row['GDP_lag_1'] = last_4_quarters.iloc[-1]['GDP']
last_row['GDP_lag_2'] = last_4_quarters.iloc[-2]['GDP']
last_row['GDP_lag_3'] = last_4_quarters.iloc[-3]['GDP']
last_row['GDP_lag_4'] = last_4_quarters.iloc[-4]['GDP']

#save last_row to csv for checking
last_row.to_csv(os.path.join(script_dir, 'data', 'last_row_for_prediction.csv'), index=False)