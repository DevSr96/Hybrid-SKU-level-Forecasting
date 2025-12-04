import pandas as pd
import numpy as np
import os
import time

# --- 1. Define Your File Path ---
# This is the folder where your files are.
# The 'r' before the string is important, it tells Python to treat backslashes normally.
base_path = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast'

print(f"Starting data processing in folder: {base_path}")

# --- Define File Names ---
sales_file = 'sales_train_validation.csv'
calendar_file = 'calendar.csv'
prices_file = 'sell_prices.csv'

# --- Define Full Paths ---
sales_file_path = os.path.join(base_path, sales_file)
calendar_file_path = os.path.join(base_path, calendar_file)
prices_file_path = os.path.join(base_path, prices_file)

# ===================================================================
# STEP 1: Load and "Melt" the M5 Sales Data
# ===================================================================
print("\n--- Step 1: Processing Sales Data ---")
start_time = time.time()

try:
    sales_df = pd.read_csv(sales_file_path)
    print(f"Loaded sales data. Shape: {sales_df.shape}")
except FileNotFoundError:
    print(f"Error: '{sales_file_path}' not found.")
    print("Please double-check the path and file name.")
    exit() # Stop the script if the main file is missing

# Get all day columns (d_1, d_2, ... d_1913)
day_columns = [col for col in sales_df.columns if col.startswith('d_')]

# Melt the DataFrame
melted_sales = pd.melt(
    sales_df,
    id_vars=['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'],
    value_vars=day_columns,
    var_name='day',
    value_name='sales'
)

print(f"Melted sales data. Shape: {melted_sales.shape}")

# Merge with calendar to get actual dates
try:
    calendar_df = pd.read_csv(calendar_file_path)
    calendar_df = calendar_df[['d', 'date']]
    calendar_df.rename(columns={'d': 'day'}, inplace=True)
    
    final_sales_data = pd.merge(melted_sales, calendar_df, on='day')
    final_sales_data['date'] = pd.to_datetime(final_sales_data['date'])
    final_sales_data = final_sales_data.drop(columns=['day'])
    
    print("Successfully merged with calendar.")
    
except FileNotFoundError:
    print(f"Error: '{calendar_file_path}' not found. Skipping date merge.")
    final_sales_data = melted_sales 

# Save the processed sales data
output_sales_path = os.path.join(base_path, 'm5_sales_long_format.parquet')
final_sales_data.to_parquet(output_sales_path)

print(f"Step 1 complete. Saved to 'm5_sales_long_format.parquet'")
print(f"Time taken: {time.time() - start_time:.2f} seconds")

# ===================================================================
# STEP 2: Create Your Synthetic Vendor Master
# ===================================================================
print("\n--- Step 2: Creating Synthetic Vendor Data ---")
start_time = time.time()

# Get all unique items from the sales data
all_items = sales_df['item_id'].unique()
print(f"Found {len(all_items)} unique items.")

# Create the base DataFrame
vendor_master = pd.DataFrame({'item_id': all_items})

# Create synthetic vendor IDs
vendor_ids = [f"V-{str(i).zfill(3)}" for i in range(1, 201)]
vendor_master['vendor_id'] = np.random.choice(vendor_ids, size=len(vendor_master))

# Generate stochastic lead times
vendor_master['lead_time_mean'] = np.random.randint(10, 61, size=len(vendor_master))
vendor_master['lead_time_stddev'] = np.random.randint(1, 11, size=len(vendor_master))

# Generate cost and order constraints
try:
    prices_df = pd.read_csv(prices_file_path)
    
    # Get the average price for each item
    avg_price = prices_df.groupby('item_id')['sell_price'].mean().reset_index()
    
    vendor_master = pd.merge(vendor_master, avg_price, on='item_id', how='left')
    
    # Create 'unit_cost' (40%-70% of sell price)
    cost_multiplier = np.random.uniform(0.4, 0.7, size=len(vendor_master))
    vendor_master['unit_cost'] = (vendor_master['sell_price'] * cost_multiplier).round(2)
    
    # Fill any missing prices/costs with a random default
    vendor_master['unit_cost'].fillna(np.random.uniform(1.0, 5.0), inplace=True)
    vendor_master = vendor_master.drop(columns=['sell_price'])
    print("Merged prices and created unit costs.")
    
except FileNotFoundError:
    print(f"Warning: '{prices_file_path}' not found. Creating a random 'unit_cost'.")
    vendor_master['unit_cost'] = np.random.uniform(1.0, 20.0, size=len(vendor_master)).round(2)

# Assign a random Minimum Order Quantity (MOQ)
vendor_master['vendor_moq'] = np.random.choice([25, 50, 100, 200], size=len(vendor_master))

# --- Final Synthetic Vendor Master Table ---
print("\nSynthetic Vendor Master created (first 5 rows):")
print(vendor_master.head())

# Save this to your M5 folder
output_vendor_path = os.path.join(base_path, 'synthetic_vendor_master.csv')
vendor_master.to_csv(output_vendor_path, index=False)

print(f"Step 2 complete. Saved to 'synthetic_vendor_master.csv'")
print(f"Time taken: {time.time() - start_time:.2f} seconds")

print("\n--- \nAll processing finished!")
print("Your two new files are ready in your M5 Forecast folder:")
print(f"1. {output_sales_path}")
print(f"2. {output_vendor_path}")