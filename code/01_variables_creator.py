## This script processes a CSV file containing time series data with metadata,
## cleans it, extracts relevant information, merges it with GDP data, and creates lagged variables based on a bridge equation approach to deal with mixed frequencies.

#import necessary libraries
import os
import pandas as pd
import numpy as np


def create_variables(script_dir, X_file='final_merged.csv', gdp_file='GDP.csv', output_suffix='', num_lags_monthly=4):
    # Load the CSV file with pandas from the script directory
    csv_path = os.path.join(script_dir, 'data', 'raw_data', 'final_merged.csv')
    df = pd.read_csv(csv_path)

    # Structure of CSV:
    # Row 0: Unit/Description Info
    # Row 1: Additional Info
    # Row 2: Column Names
    # Row 3+: Data rows

    # Extract metadata from rows 0-1, skip first column
    metadata = df.iloc[:2, 1:].copy()
    metadata = metadata.T
    metadata.columns = ['Unit', 'Description']
    metadata.reset_index(drop=True, inplace=True)

    # Extract the column names from row 2 (index 2), skip first column
    raw_column_names = df.iloc[2, 1:].tolist()

    # Clean column names: replace NaN with unique placeholders and ensure string type
    cleaned_column_names = []
    nan_counter = 0
    for name in raw_column_names:
        if pd.isna(name):
            cleaned_column_names.append(f'Unnamed_Col_{nan_counter}')
            nan_counter += 1
        else:
            cleaned_column_names.append(str(name))

    # Extract the actual data starting from row 3 (index 3)
    final_df = df.iloc[3:, :].copy()
    final_df.reset_index(drop=True, inplace=True)
    final_df.columns = ['Date'] + cleaned_column_names

    # Add column names to metadata index for easy lookup
    metadata.index = cleaned_column_names

    print("Final DataFrame shape:", final_df.shape)
    print("\nFirst few rows of the data:")
    print(final_df.head())
    print("\nColumn metadata (first 5 columns):")
    print(metadata.head())

    start_index = 0
    end_index = 0

    # Find the suitable time horizon which covers all columns
    for i in range(len(final_df)):
        row = final_df.iloc[i]
        if row.isnull().sum() == 0:
            print("Suitable time horizon starts from index:", i)
            print("Date:", row['Date'])
            start_index = i
            break

    for i in range(len(final_df)-1, -1, -1):
        row = final_df.iloc[i]
        if row.isnull().sum() == 0:
            print("Suitable time horizon ends at index:", i)
            print("Date:", row['Date'])
            end_index = i
            break

    # Trimming the dataframe to the suitable time horizon
    final_df = final_df.iloc[start_index:end_index+1]
    # Reset index after trimming to ensure continuous indexing from 0
    final_df.reset_index(drop=True, inplace=True)

    # Save the cleaned data and metadata to new CSV files
    cleaned_data_path = os.path.join(script_dir, 'data', 'intermediate_data', 'cleaned_data.csv')
    metadata_path = os.path.join(script_dir, 'data', 'intermediate_data', 'column_metadata.csv')
    final_df.to_csv(cleaned_data_path, index=False)
    metadata.to_csv(metadata_path, index_label='Column Name')
    print(f"\nCleaned data saved to: {cleaned_data_path}")
    print(f"Column metadata saved to: {metadata_path}")

    print(final_df.head())

    # Separate the year and month from the Date column
    final_df['Date'] = pd.to_datetime(final_df['Date'])
    final_df['Year'] = final_df['Date'].dt.year
    final_df['Month'] = final_df['Date'].dt.month

    # Convert all columns except Date, Year, Month to numeric
    for col in final_df.columns:
        if col not in ['Date', 'Year', 'Month']:
            final_df[col] = pd.to_numeric(final_df[col], errors='coerce')

    print("\nData types after conversion:")
    print(final_df.dtypes[:10])
    if 'BCIT' in final_df.columns:
        print(f"\nConfirming BCIT is now numeric: {final_df['BCIT'].dtype}")

    # Import GDP quarterly data as y
    gdp_path = os.path.join(script_dir, 'data', 'raw_data', gdp_file)
    gdp_df = pd.read_csv(gdp_path)
    print("\nGDP DataFrame shape:", gdp_df.shape)
    print(gdp_df.head())

    # Change the data format from YYYY-MM-DD to MM-YYYY
    gdp_df['observation_date'] = pd.to_datetime(gdp_df['observation_date']).dt.strftime('%m-%Y')
    print(gdp_df.head())

    # Separate the month and year from the observation_date column
    gdp_df['Year'] = pd.to_datetime(gdp_df['observation_date']).dt.year
    gdp_df['Month'] = pd.to_datetime(gdp_df['observation_date']).dt.month

    # Convert GDP to numeric (in case it's read as string)
    gdp_df['GDP'] = pd.to_numeric(gdp_df['GDP'], errors='coerce')
    print(f"\nGDP dtype: {gdp_df['GDP'].dtype}")

    # Impose the time horizon on gdp_df
    gdp_df = gdp_df[(gdp_df['Year'] >= final_df['Year'].min()) & (gdp_df['Year'] <= final_df['Year'].max())]

    print("\nTrimmed GDP DataFrame shape:", gdp_df.shape)

    # Merge GDP and cleaned data based on date
    merged_df = pd.merge(final_df, gdp_df, on=['Year', 'Month'], how='left')

    # Save as CSV
    merged_df_path = os.path.join(script_dir, 'data', 'intermediate_data', f'merged_data_nolags{output_suffix}.csv')
    merged_df.to_csv(merged_df_path, index=False)
    print(f"\nMerged DataFrame saved to: {merged_df_path}")

    # Aggregate the monthly data to quarterly data by bridge equation
    quarterly_gdp = []
    # Create a list to hold quarterly data
    for i in range(0, len(merged_df), 3):
        gdp = merged_df.iloc[i]['GDP']
        year = merged_df.iloc[i]['Year']
        month = merged_df.iloc[i]['Month']
        quarterly_gdp.append({'Year': year, 'Month': month, 'GDP': gdp})

    # Save quarterly GDP to a new dataframe
    gdp_df = pd.DataFrame(quarterly_gdp)
    print("\nQuarterly GDP DataFrame shape:", gdp_df.shape)
    # Save as CSV
    gdp_quarterly_path = os.path.join(script_dir, 'data', f'gdp_quarterly{output_suffix}.csv')
    gdp_df.to_csv(gdp_quarterly_path, index=False)
    print(f"\nQuarterly GDP DataFrame saved to: {gdp_quarterly_path}")

    # Create the dataset for X variables
    X_columns = []
    colnames = final_df.columns.tolist()

    # Assign names to columns and initialize all lagged columns to zero
    for name in colnames:
        if name not in ['Date', 'Year', 'Month']:
            for lag in range(0, num_lags_monthly + 1):
                X_columns.append(f'{name}_lag_{lag}')
    
    # Add GDP lag columns
    for lag in range(1, 5):  # GDP lags: 1, 2, 3, 4
        X_columns.append(f'GDP_lag_{lag}')

    # Create DataFrame X with the same index as gdp_df and initialize with nans
    X = pd.DataFrame(np.nan, index=range(len(quarterly_gdp)), columns=X_columns)

    # Show the created lagged columns names
    print(f"\nCreated lagged columns names:")
    print(X_columns[-10:])  # Show last 10 columns as sample

    # Shaping the X variables
    for i in range(len(quarterly_gdp)):
        print(f"Processing quarterly GDP for Year: {quarterly_gdp[i]['Year']}, Month: {quarterly_gdp[i]['Month']}")
        month = quarterly_gdp[i]['Month']
        year = quarterly_gdp[i]['Year']
        # Find the index of corresponding month and year in final_df
        indices = final_df[(final_df['Year'] == year) & (final_df['Month'] == month)].index

        # Process each matching index (should typically be one)
        for idx in indices:
            for lag in range(0, num_lags_monthly + 1):
                # Calculate the index to look back (with lag)
                lag_idx = idx - lag
                if lag_idx >= 0 and lag_idx < len(final_df):  # Make sure we don't go before the start or beyond the end of data
                    for col in colnames:
                        if col not in ['Date', 'Year', 'Month']:
                            X.at[i, f'{col}_lag_{lag}'] = final_df.iloc[lag_idx][col]

    # Add lagged GDP to X variables
    for i in range(len(quarterly_gdp)):
        year = quarterly_gdp[i]['Year']
        month = quarterly_gdp[i]['Month']
        # Find the index of corresponding month and year in gdp_df
        indices = gdp_df[(gdp_df['Year'] == year) & (gdp_df['Month'] == month)].index

        # Process each matching index (should typically be one)
        for idx in indices:
            for lag in range(1, 5):  # GDP lags: 1, 2, 3, 4
                lag_idx = idx - lag
                if lag_idx >= 0 and lag_idx < len(gdp_df):  # Ensure we don't go before the start or beyond the end of data
                    X.at[i, f'GDP_lag_{lag}'] = gdp_df.iloc[lag_idx]['GDP']

    # Save X to CSV
    X_path = os.path.join(script_dir, 'data', f'X_variables{output_suffix}.csv')
    X.to_csv(X_path, index=False)
    print(f"\nX variables DataFrame saved to: {X_path}")
    
    return X, gdp_df, metadata, final_df


#get the script directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root


"""
X, gdp_quarterly, metadata, final_df = create_variables(
        script_dir=script_dir,
        gdp_file='GDP.csv',
        output_suffix='',
        num_lags_monthly=3
    )
    """
X, gdp_quarterly, metadata, final_df = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_raw.csv',
        output_suffix='_raw',
        num_lags_monthly=3
    )
    
"""
X_adjusted, gdp_quarterly_adjusted, metadata_adjusted, final_df_adjusted = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_adjusted.csv',
        output_suffix='_adjusted',
        num_lags_monthly=3
    )


X_adjusted, gdp_quarterly_adjusted, metadata_adjusted, final_df_adjusted = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_adjusted_raw.csv',
        output_suffix='_adjusted_raw',
        num_lags_monthly=3
    )

X, gdp_quarterly, metadata_adjusted, final_df_adjusted = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_logdiff.csv',
        output_suffix='_logdiff',
        num_lags_monthly=3
    )
"""
X, gdp_quarterly, metadata_adjusted, final_df_adjusted = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_logdiff.csv',
        output_suffix='_logdiff',
        num_lags_monthly=3,
        X_file='final_merged_stationary.csv'
    )

X, gdp_quarterly, metadata, final_df = create_variables(
        script_dir=script_dir,
        gdp_file='GDP_logdiff.csv',
        output_suffix='_logdiff_Normal',
        num_lags_monthly=3,
    )