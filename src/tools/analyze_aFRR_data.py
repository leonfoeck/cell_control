import numpy as np
import pandas as pd
def create_afrr_demand_dataframe():
    # Load the Excel file
    df = pd.read_excel('../../data/aFRR/LIST_OF_TENDERS_CAPACITY_MARKET_aFRR_2024-01-01_2024-12-31.xlsx')
    df = df[['DATE_FROM', 'PRODUCT', 'GERMANY_BLOCK_DEMAND_[MW]']]

    # Ensure DATE_FROM is in datetime format
    df['DATE_FROM'] = pd.to_datetime(df['DATE_FROM'])

    unmatched = df[~df['PRODUCT'].str.match(r'.*_\d+_\d+')]
    if not unmatched.empty:
        print("Unmatched rows in 'PRODUCT':")
        print(unmatched)

    # Extract start and end hours from the PRODUCT column
    extract_df = df["PRODUCT"].str.extract(r"_(\d+)_(\d+)").astype(int).values
    df['START_HOUR'], df['END_HOUR'] = np.array(extract_df).T

    df['END_HOUR'] = df['END_HOUR'].replace(0, 24)

    # Define the start and end of the year
    year = 2024
    start_date = f"{year}-01-01 00:00:00"
    end_date = f"{year}-12-31 23:59:56"

    # Create the time series with a 4-second step
    time_series = pd.date_range(start=start_date, end=end_date, freq='4s')

    # Create a DataFrame for the time series
    df_new = pd.DataFrame(time_series, columns=['Timestamp'])
    df_new['DATE'] = df_new['Timestamp'].dt.date
    df_new['HOUR'] = df_new['Timestamp'].dt.hour

    # Merge the original data with the time series
    df['DATE'] = df['DATE_FROM'].dt.date
    merged = df_new.merge(df, on='DATE', how='left')

    # Filter rows where the timestamp falls within the product's time block
    merged['VALID_NEG'] = (merged['PRODUCT'].str.startswith('NEG')) & (
        (merged['HOUR'] >= merged['START_HOUR']) & (merged['HOUR'] < merged['END_HOUR'])
    )
    merged['VALID_POS'] = (merged['PRODUCT'].str.startswith('POS')) & (
        (merged['HOUR'] >= merged['START_HOUR']) & (merged['HOUR'] < merged['END_HOUR'])
    )

    # Assign demand values based on the conditions
    merged['NEGATIVE_DEMAND_[MW]'] = np.where(merged['VALID_NEG'], merged['GERMANY_BLOCK_DEMAND_[MW]'], np.nan)
    merged['POSITIVE_DEMAND_[MW]'] = np.where(merged['VALID_POS'], merged['GERMANY_BLOCK_DEMAND_[MW]'], np.nan)

    # Aggregate to combine multiple rows per timestamp
    df_final = merged.groupby('Timestamp').agg({
        'NEGATIVE_DEMAND_[MW]': 'sum',
        'POSITIVE_DEMAND_[MW]': 'sum'
    }).reset_index()

    df_final.set_index('Timestamp', inplace=True)


    df_final.to_csv('afrr_demand_2024.csv')

    print(df_final.head())

    return df_final



def create_avg_day_afrr_data():
    df_c = pd.read_csv(
        '../../data/aFRR/SRL_Soll_20240101_20241225.csv',
        sep=';',
        decimal=',',
        dayfirst=True
    )

    # Step 2: Combine 'DATE' and 'TIME' into a single datetime column
    df_c['timestamp'] = pd.to_datetime(df_c['DATE'] + ' ' + df_c['TIME'], dayfirst=True)

    # Step 3: Drop original 'DATE' and 'TIME' columns (optional)
    df_c.drop(columns=['DATE', 'TIME'], inplace=True)

    # Step 4: Set 'timestamp' as the index
    df_c.set_index('timestamp', inplace=True)

    afrr_soll_4s = df_c.resample('4s').mean()
    afrr_soll_4s.to_csv('afrr_setpoints_2024.csv')

def normalize_data():
    df = pd.read_csv('../../data/aFRR/average_day.csv', index_col='time_of_day')
    # Ensure the index is datetime
    df.index = pd.to_datetime(df.index)

    # Extract only the time portion
    df.index = df.index.time
    df.index.name = 'time_of_day'
    df['GERMANY_aFRR_SETPOINT_[MW]'] = np.where(df['GERMANY_aFRR_SETPOINT_[MW]'] < 0, df['GERMANY_aFRR_SETPOINT_[MW]'] / -23700, df['GERMANY_aFRR_SETPOINT_[MW]'] / -22500)
    df.to_csv('average_day_normalized.csv')

def calculate_afrr_percentage():
    df_demand = pd.read_csv('afrr_demand_2024.csv', index_col='Timestamp')
    df_setpoints = pd.read_csv('../../data/aFRR/afrr_setpoints_2024.csv', index_col='timestamp')

    # Get the lengths of the DataFrames
    len_demand = len(df_demand)
    len_setpoints = len(df_setpoints)

    # Find the minimum length
    min_length = min(len_demand, len_setpoints)

    # Trim the longer DataFrame
    df_demand = df_demand.iloc[:min_length]
    df_setpoints = df_setpoints.iloc[:min_length]

    df_percentage_setpoints = df_setpoints.copy()
    df_percentage_setpoints['GERMANY_aFRR_SETPOINT_[MW]'] = np.where(df_percentage_setpoints['GERMANY_aFRR_SETPOINT_[MW]'] < 0, df_percentage_setpoints['GERMANY_aFRR_SETPOINT_[MW]'] / df_demand['NEGATIVE_DEMAND_[MW]'], df_percentage_setpoints['GERMANY_aFRR_SETPOINT_[MW]'] / df_demand['POSITIVE_DEMAND_[MW]'])
    df_percentage_setpoints.to_csv('afrr_setpoints_percentage_2024.csv')


if __name__ == '__main__':
    #create_avg_day_afrr_data()
    #create_afrr_demand_dataframe()
    #normalize_data()
    calculate_afrr_percentage()

