# This script processes the raw CSV data to create a cleaned dataset suitable for BVAR modeling.


import os
import pandas as pd
import numpy as np
# Set the script directory to the current directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

# load the csv file with pandas from the script directory
csv_path = os.path.join(script_dir,'data','raw_data','final_merged.csv')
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
# Ensure metadata index also uses cleaned column names for consistency
metadata.index = cleaned_column_names

print("Final DataFrame shape:", final_df.shape)
print("\nFirst few rows of the data:")
print(final_df.head())
print("\nColumn metadata (first 5 columns):")
print(metadata.head())

start_index = 0
end_index = 0

# find the sutable time horizen which covert all columns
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

#trimning the dataframe to the suitable time horizon
final_df = final_df.iloc[start_index:end_index+1]
# Reset index after trimming to ensure continuous indexing from 0
final_df.reset_index(drop=True, inplace=True)



print(final_df.head())

#Separate the year and month from the Date column
final_df['Date'] = pd.to_datetime(final_df['Date'])
final_df['Year'] = final_df['Date'].dt.year
final_df['Month'] = final_df['Date'].dt.month

# Convert all columns except Date, Year, Month to numeric
# This is crucial because the data was read as strings from the CSV
for col in final_df.columns:
    if col not in ['Date', 'Year', 'Month']:
        final_df[col] = pd.to_numeric(final_df[col], errors='coerce')

print("\nData types after conversion:")
print(final_df.dtypes[:10])
print(f"\nConfirming BCIT is now numeric: {final_df['BCIT'].dtype}")


# Import GDP quarterly data as y
gdp_path = os.path.join(script_dir,'data','raw_data','GDP_raw.csv')
gdp_df = pd.read_csv(gdp_path)
print("\nGDP DataFrame shape:", gdp_df.shape)
print(gdp_df.head())

#change the data format from YYYY-MM-DD to MM-YYYY
gdp_df['observation_date'] = pd.to_datetime(gdp_df['observation_date']).dt.strftime('%m-%Y')
print(gdp_df.head())

#separate the month and year from the observation_date column
gdp_df['Year'] = pd.to_datetime(gdp_df['observation_date']).dt.year
gdp_df['Month'] = pd.to_datetime(gdp_df['observation_date']).dt.month

# Convert GDP to numeric (in case it's read as string)
gdp_df['GDP'] = pd.to_numeric(gdp_df['GDP'], errors='coerce')
print(f"\nGDP dtype: {gdp_df['GDP'].dtype}")


# impose the time horizon on gdp_df
gdp_df = gdp_df[(gdp_df['Year'] >= final_df['Year'].min()) & (gdp_df['Year'] <= final_df['Year'].max())]

#sa

print("\nTrimmed GDP DataFrame shape:", gdp_df.shape)



#merge gdp and cleaned data based on date

merged_df = pd.merge(final_df, gdp_df, on=['Year', 'Month'], how='left')


# aggrregate the monthly data to quarterly data by bridge equation


quarterly_gdp=[]
# Create a list to hold quarterly data
for i in range (0, len(merged_df),3):
    gdp = merged_df.iloc[i]['GDP']
    year = merged_df.iloc[i]['Year']
    month = merged_df.iloc[i]['Month']
    quarterly_gdp.append({'Year': year, 'Month': month, 'GDP': gdp})


#save quarterly gdp to a new dataframe
gdp_df = pd.DataFrame(quarterly_gdp)
print("\nQuarterly GDP DataFrame shape:", gdp_df.shape)



#average the monthly data to create X variables for quarterly gdp (NO GDP LAGS)

#create the dataset for combined Y and X variables
combined_columns = ['Year', 'Month', 'GDP']
colnames=final_df.columns.tolist()

#assign names to columns for X variables
for name in colnames:
    if name not in ['Date', 'Year', 'Month']:
        combined_columns.append(name)

# Create DataFrame with combined Y and X data
combined_df = pd.DataFrame(np.nan, index=range(len(quarterly_gdp)), columns=combined_columns)

#populate Year, Month, and GDP columns
for i in range(len(quarterly_gdp)):
    combined_df.at[i, 'Year'] = quarterly_gdp[i]['Year']
    combined_df.at[i, 'Month'] = quarterly_gdp[i]['Month']
    combined_df.at[i, 'GDP'] = quarterly_gdp[i]['GDP']

#shaping the X variables (averaging monthly data)
for i in range(len(quarterly_gdp)):
    print (f"Processing quarterly GDP for Year: {quarterly_gdp[i]['Year']}, Month: {quarterly_gdp[i]['Month']}")
    month = quarterly_gdp[i]['Month']
    year = quarterly_gdp[i]['Year']
    # find the index of coresponding month and year in final_df
    indices = final_df[(final_df['Year'] == year) & (final_df['Month'] == month)].index

    # Process each matching index (should typically be one)
    for idx in indices:
        for col in colnames:
            if col not in ['Date', 'Year', 'Month']:
                combined_df.at[i, col] = (final_df.iloc[idx][col]+ final_df.iloc[idx-1][col]+ final_df.iloc[idx-2][col])/3

#save combined dataset to csv
combined_path = os.path.join(script_dir, 'data','BVAR_dataset_combined.csv')
combined_df.to_csv(combined_path, index=False)
print(f"\nCombined Y and X variables DataFrame saved to: {combined_path}")

#NOTE: since the first year include nan values they will drop in further analysis so we are not worry about averaging mistake in those rows