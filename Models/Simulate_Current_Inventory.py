import pandas as pd
import numpy as np

BASE_PATH = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast\Forecast and Outputs\\'
file_name = BASE_PATH + 'stable_foods_MONTHLY_data_for_POWER_BI.csv'
# --- 1. Load Data and Prepare Keys ---

df_sales = pd.read_csv(file_name)

# Calculate Item Master ID and State ID from the SKU 'id'
def extract_keys(sku_id):
    parts = sku_id.split('_')
    item_id = '_'.join(parts[:3])
    state_id = parts[3]
    return item_id, state_id

df_sales[['item_id', 'state_id']] = df_sales['id'].apply(lambda x: pd.Series(extract_keys(x)))

# --- 2. Create Unique Inventory Dimension Table ---
df_inventory_dim = df_sales[['item_id', 'state_id']].drop_duplicates().reset_index(drop=True)

# Calculate average monthly demand (used for guiding SOH simulation bounds)
df_avg_demand = df_sales.dropna(subset=['Actuals']).groupby('item_id')['Actuals'].mean().reset_index()
df_avg_demand.rename(columns={'Actuals': 'Avg_Monthly_Demand'}, inplace=True)

# Merge average demand into the dimension table
df_inventory_dim = df_inventory_dim.merge(df_avg_demand, on='item_id', how='left')

# FIX APPLIED HERE: Replace inplace=True with direct assignment
df_inventory_dim['Avg_Monthly_Demand'] = df_inventory_dim['Avg_Monthly_Demand'].fillna(50) 

# --- 3. Simulate Inventory Columns ---

np.random.seed(42) # for reproducibility

# A. Simulate Stock On Hand (SOH)
df_inventory_dim['Stock_On_Hand'] = np.round(
    df_inventory_dim['Avg_Monthly_Demand'] * np.random.uniform(0.5, 3.0, size=len(df_inventory_dim))
).astype(int)
df_inventory_dim['Stock_On_Hand'] = df_inventory_dim['Stock_On_Hand'].clip(lower=0)

# B. Simulate Open PO Quantity
has_open_po = np.random.choice([0, 1], size=len(df_inventory_dim), p=[0.90, 0.10])
df_inventory_dim['Open_PO_QTY'] = has_open_po * np.random.choice([100, 200, 300], size=len(df_inventory_dim))

# C. Simulate In Transit Quantity
df_inventory_dim['In_Transit_QTY'] = np.round(
    df_inventory_dim['Open_PO_QTY'] * np.random.uniform(0.5, 1.0, size=len(df_inventory_dim))
).astype(int)


df_simulated_inventory = df_inventory_dim[['item_id', 'state_id', 'Stock_On_Hand', 'Open_PO_QTY', 'In_Transit_QTY']].copy()

# MODIFIED LINE: Using the absolute path provided by you
output_file_name = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast\Dataset\simulated_current_inventory.csv'

df_simulated_inventory.to_csv(output_file_name, index=False)

print(f"Simulated inventory file saved to: {output_file_name}")