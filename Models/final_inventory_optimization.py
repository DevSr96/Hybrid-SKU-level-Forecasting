import pandas as pd
import numpy as np
from scipy.stats import norm

# ====================================================================
# 1. FILE PATH CONFIGURATION: VERIFY THESE PATHS
# ====================================================================

# Base path for Sales and Vendor data (Based on previous user input)
SALES_VENDOR_PATH = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast\Forecast and Outputs\\'

# Base path for the newly generated Inventory file
INVENTORY_PATH = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast\Dataset\\'

# Full file paths
SALES_FILE = SALES_VENDOR_PATH + 'stable_foods_MONTHLY_data_for_POWER_BI.csv'
VENDOR_FILE = SALES_VENDOR_PATH + 'synthetic_vendor_master.csv'
INVENTORY_FILE = INVENTORY_PATH + 'simulated_current_inventory.csv'
OUTPUT_FILE = INVENTORY_PATH + 'FINAL_PHASE3_OPTIMIZATION_REPORT.csv'


# ====================================================================
# 2. CONSTANTS AND FALLBACKS
# ====================================================================

SERVICE_LEVEL = 0.95
Z_SCORE = norm.ppf(SERVICE_LEVEL) 
ORDERING_COST = 50.0  # K ($ per order)
HOLDING_COST_PERCENT = 0.20  # h (% of unit cost)
DAYS_PER_MONTH = 30.44

# Fallback values for missing Vendor/Inventory data
FALLBACK_UNIT_COST = 10.50
FALLBACK_LEAD_TIME_MONTHS = 1.0
FALLBACK_MOQ = 100.0
FALLBACK_INV_QTY = 0.0


# ====================================================================
# 3. DATA LOADING AND MERGING
# ====================================================================

# Load All Data Files using the absolute paths
df_sales = pd.read_csv(SALES_FILE)
df_vendor = pd.read_csv(VENDOR_FILE)
df_inventory = pd.read_csv(INVENTORY_FILE)

df_sales['ds'] = pd.to_datetime(df_sales['ds'])

# A. Clean Sales Data (Use Backcast as Forecast Proxy)
df_clean = df_sales.dropna(subset=['Backcast']).copy()
df_clean.rename(columns={'Backcast': 'Forecast_Proxy'}, inplace=True)
df_clean['Error'] = df_clean['Actuals'] - df_clean['Forecast_Proxy']

# B. Create Item/State Keys for Merging
def extract_keys(sku_id):
    parts = sku_id.split('_')
    return '_'.join(parts[:3]), parts[3] 

df_clean[['item_id_key', 'state_id']] = df_clean['id'].apply(lambda x: pd.Series(extract_keys(x)))
df_vendor.rename(columns={'item_id': 'item_id_key'}, inplace=True)

# C. Merge Vendor Master Data (for C, L, MOQ)
df_merged = df_clean.merge(
    df_vendor[['item_id_key', 'lead_time_mean', 'unit_cost', 'vendor_moq']],
    on='item_id_key',
    how='left'
)

# D. Merge Simulated Inventory Data (for SOH, Open PO, In Transit)
df_merged = df_merged.merge(
    df_inventory[['item_id', 'state_id', 'Stock_On_Hand', 'Open_PO_QTY', 'In_Transit_QTY']],
    left_on=['item_id_key', 'state_id'],
    right_on=['item_id', 'state_id'],
    how='left'
).drop(columns=['item_id'])


# E. Apply Contingency for missing data
df_merged['Unit_Cost_C'] = df_merged['unit_cost'].fillna(FALLBACK_UNIT_COST)
df_merged['Lead_Time_L'] = (df_merged['lead_time_mean'] / DAYS_PER_MONTH).fillna(FALLBACK_LEAD_TIME_MONTHS)
df_merged['MOQ'] = df_merged['vendor_moq'].fillna(FALLBACK_MOQ)
df_merged['SOH'] = df_merged['Stock_On_Hand'].fillna(FALLBACK_INV_QTY)
df_merged['Open_PO'] = df_merged['Open_PO_QTY'].fillna(FALLBACK_INV_QTY)
df_merged['In_Transit'] = df_merged['In_Transit_QTY'].fillna(FALLBACK_INV_QTY)


# ====================================================================
# 4. INVENTORY OPTIMIZATION CALCULATIONS
# ====================================================================

# A. Calculate Std Dev of Error (σe)
error_std_dev = df_merged.groupby('id')['Error'].std().reset_index()
error_std_dev.rename(columns={'Error': 'StdDev_Error'}, inplace=True)
df_merged = df_merged.merge(error_std_dev, on='id', how='left')

# B. Calculate Annual Demand (D)
annual_demand = df_merged.groupby('id')['Actuals'].mean().reset_index()
annual_demand['Annual_Demand_D'] = annual_demand['Actuals'] * 12 
annual_demand.drop(columns=['Actuals'], inplace=True)
df_merged = df_merged.merge(annual_demand, on='id', how='left')

# C. Safety Stock (SS = Z * σe * sqrt(L))
df_merged['Safety_Stock_SS'] = (
    Z_SCORE * df_merged['StdDev_Error'] * np.sqrt(df_merged['Lead_Time_L'])
).round(0).fillna(0)





# D. Economic Order Quantity (EOQ = sqrt( (2 * K * D) / (h * C) ))
df_merged['EOQ'] = np.sqrt(
    (2 * ORDERING_COST * df_merged['Annual_Demand_D']) / 
    (HOLDING_COST_PERCENT * df_merged['Unit_Cost_C'])
).round(0).fillna(0)




# ====================================================================
# 5. GENERATE FINAL ORDER RECOMMENDATION
# ====================================================================

# Select the last available period for a snapshot (e.g., 2016-03-31)
recommendation_df = df_merged.groupby('id').tail(1).copy() 

# ROP = Forecasted Demand * L + SS
recommendation_df['Reorder_Point_ROP'] = (
    recommendation_df['Forecast_Proxy'] * recommendation_df['Lead_Time_L'] + recommendation_df['Safety_Stock_SS']
).round(0)

# Calculate Net-to-Order Quantity (The deficit needed to hit ROP)
# Net = ROP - (SOH + Open PO + In Transit)
recommendation_df['Net_to_Order_QTY'] = (
    recommendation_df['Reorder_Point_ROP'] - 
    recommendation_df['SOH'] - 
    recommendation_df['Open_PO'] - 
    recommendation_df['In_Transit']
)

# Apply Final Ordering Rule: Order = max(Net_to-Order, MOQ) if Net_to-Order > 0
def final_order_rule(row):
    net_qty = row['Net_to_Order_QTY']
    moq = row['MOQ']
    
    if net_qty > 0:
        # If order needed, quantity is max(Net_to_Order, MOQ)
        return max(net_qty, moq) 
    else:
        # If surplus (Net_to_Order <= 0), order 0
        return 0.0

recommendation_df['Suggested_Order_QTY'] = recommendation_df.apply(final_order_rule, axis=1)


# ====================================================================
# 6. FINAL REPORTING AND OUTPUT
# ====================================================================

# Select relevant columns for the final report
final_report = recommendation_df[[
    'ds', 'id', 'item_id_key', 'state_id', 
    'Forecast_Proxy', 'Unit_Cost_C', 'Lead_Time_L', 'MOQ',
    'SOH', 'Open_PO', 'In_Transit', 'Safety_Stock_SS', 'EOQ', 
    'Reorder_Point_ROP', 'Net_to_Order_QTY', 'Suggested_Order_QTY'
]].sort_values(by='Suggested_Order_QTY', ascending=False)


# Save the final report to the Dataset folder
final_report.to_csv(OUTPUT_FILE, index=False)

print(f"Final Inventory Optimization Report generated and saved to: {OUTPUT_FILE}")