import pandas as pd
import numpy as np
import os
import time

# --- 1. Define File Paths ---
base_path = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast'
sales_file_path = os.path.join(base_path, 'sales_train_validation.csv')
output_analysis_path = os.path.join(base_path, 'sku_demand_analysis.csv')

print("Loading original 'sales_train_validation.csv'...")
start_time = time.time()

try:
    sales_df = pd.read_csv(sales_file_path)
except FileNotFoundError:
    print(f"Error: File not found at {sales_file_path}")
    exit()

print(f"File loaded. Shape: {sales_df.shape}")

# ===================================================================
# --- 2. Isolate Day Columns (Dynamic Method) ---
# THIS IS THE UPDATED, DYNAMIC BLOCK
# ===================================================================
print("Dynamically finding day columns...")

# Find ALL columns that start with 'd_'
all_day_columns = [col for col in sales_df.columns if col.startswith('d_')]
    
# Define how far back we want to analyze (e.g., the last year)
analysis_period_days = 365


if len(all_day_columns) >= analysis_period_days:
    day_columns = all_day_columns[-analysis_period_days:]
    print(f"Found {len(all_day_columns)} total day columns. Analyzing the last {analysis_period_days}.")
    print(f"Analysis range: {day_columns[0]} to {day_columns[-1]}")
else:
    # Fallback if the file has less than 365 days (unlikely here)
    day_columns = all_day_columns
    print(f"Warning: Found only {len(all_day_columns)} day columns. Analyzing all of them.")
        
# This DataFrame now contains only the columns for our analysis period
day_cols_df = sales_df[day_columns]

# ===================================================================
# --- 3. Calculate Key Metrics (Vectorized) ---
# ===================================================================
print("Calculating demand metrics for all SKUs...")

# 1. Total Sales
sales_df['total_sales_last_period'] = day_cols_df.sum(axis=1)

# 2. Mean & Std Dev
sales_df['mean_sales'] = day_cols_df.mean(axis=1)
sales_df['std_dev_sales'] = day_cols_df.std(axis=1)

# 3. Percent Zeros (Intermittency)
sales_df['percent_zeros'] = (day_cols_df == 0).mean(axis=1)

# 4. Coefficient of Variation (CV)
sales_df['cv'] = sales_df['std_dev_sales'] / sales_df['mean_sales']

# Handle divide-by-zero (for items that never sold)
sales_df['cv'] = sales_df['cv'].replace([np.inf, -np.inf], np.nan).fillna(0)

# --- 4. Classify Demand Type ---
print("Classifying demand patterns...")

def classify_demand(row):
    cv_threshold = 1.0  
    zero_threshold = 0.7 
    
    if row['percent_zeros'] > zero_threshold:
        if row['cv'] > cv_threshold:
            return 'Lumpy'
        else:
            return 'Intermittent'
    else:
        if row['cv'] > cv_threshold:
            return 'Erratic'
        else:
            return 'Stable'

sales_df['demand_type'] = sales_df.apply(classify_demand, axis=1)

# --- 5. Save Summary File ---
summary_cols = [
    'id', 'item_id', 'dept_id', 'cat_id', 'store_id', 
    'total_sales_last_period', 'mean_sales', 'std_dev_sales', 
    'percent_zeros', 'cv', 'demand_type'
]
analysis_df = sales_df[summary_cols]

analysis_df.to_csv(output_analysis_path, index=False)

print(f"\n--- Analysis Complete ---")
print(f"Summary file saved to: {output_analysis_path}")
print(f"Time taken: {time.time() - start_time:.2f} seconds")

# --- 6. Show Summary ---
print("\nSnapshot of Demand Types:")
print(analysis_df['demand_type'].value_counts())

print("\nTop 5 'High Performing' SKUs (by total sales in period):")
print(analysis_df.sort_values('total_sales_last_period', ascending=False).head())

print("\nExample 'Lumpy' SKUs (high CV, high zeros):")
print(analysis_df[analysis_df['demand_type'] == 'Lumpy'].head())