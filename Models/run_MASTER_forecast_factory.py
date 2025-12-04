import pandas as pd
import numpy as np
import os
import time
import warnings
import lightgbm as lgb
from sklearn.metrics import accuracy_score, mean_squared_error

# Suppress warnings
warnings.filterwarnings("ignore")

# --- 1. Define File Paths ---
base_path = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast'
sales_data_path = os.path.join(base_path, 'm5_sales_long_format.parquet')
analysis_file_path = os.path.join(base_path, 'sku_MONTHLY_demand_analysis.csv') 

# ===================================================================
# --- Step 1: Get User Inputs ---
# ===================================================================
print("--- Starting Master Forecasting Factory ---")

# --- Get TARGET_CATEGORY ---
while True:
    cat_input = input("Enter the Target Category (FOODS, HOBBIES, or HOUSEHOLD): ").upper()
    if cat_input in ['FOODS', 'HOBBIES', 'HOUSEHOLD']:
        TARGET_CATEGORY = cat_input
        break
    else:
        print("Invalid category. Please try again.")

# --- Get FORECAST_HORIZON_MONTHS ---
while True:
    try:
        forecast_horizon_months = int(input(f"Enter the forecast horizon for {TARGET_CATEGORY} (in months, e.g., 12): "))
        if forecast_horizon_months > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Invalid input. Please enter a number.")

print(f"\nOK. Building {forecast_horizon_months}-month forecast for ALL quadrants in {TARGET_CATEGORY}.")
        
# --- DYNAMICALLY set output file name ---
output_csv_master_path = os.path.join(base_path, f'{TARGET_CATEGORY.lower()}_MASTER_forecast.csv')

# ===================================================================
# --- Step 2: Load and Aggregate Data to MONTHLY ---
# ===================================================================
print("\n--- Step 2: Loading and Aggregating Data to MONTHLY ---")
try:
    all_sales_data = pd.read_parquet(sales_data_path, columns=['id', 'date', 'sales'])
except FileNotFoundError:
    print(f"Error: File not found at {sales_data_path}")
    exit()

all_sales_data['date'] = pd.to_datetime(all_sales_data['date'])
df_monthly = all_sales_data.groupby('id').resample('ME', on='date')['sales'].sum().reset_index()
df_monthly.rename(columns={'date': 'ds', 'sales': 'y'}, inplace=True)
del all_sales_data 

# Drop incomplete last month (Apr 2016)
last_date = df_monthly['ds'].max()
df_monthly = df_monthly[df_monthly['ds'] < last_date].copy()
print(f"Using all history. Last full month of data: {df_monthly['ds'].max().strftime('%Y-%m')}")


# ===================================================================
# --- Step 3: Identify and Separate ALL Target SKUs ---
# ===================================================================
print(f"\n--- Step 3: Classifying all {TARGET_CATEGORY} SKUs ---")
try:
    analysis_df = pd.read_csv(analysis_file_path)
except FileNotFoundError:
    print(f"Error: Could not find '{analysis_file_path}'")
    exit()

# Filter for the user's chosen category
category_skus = analysis_df[analysis_df['cat_id'] == TARGET_CATEGORY]

# Create four separate lists of SKUs
sku_lists = {
    "Stable": category_skus[category_skus['demand_type'] == 'Stable']['id'].unique(),
    "Erratic": category_skus[category_skus['demand_type'] == 'Erratic']['id'].unique(),
    "Intermittent": category_skus[category_skus['demand_type'] == 'Intermittent']['id'].unique(),
    "Lumpy": category_skus[category_skus['demand_type'] == 'Lumpy']['id'].unique()
}
print(f"Found {len(sku_lists['Stable'])} Stable SKUs.")
print(f"Found {len(sku_lists['Erratic'])} Erratic SKUs.")
print(f"Found {len(sku_lists['Intermittent'])} Intermittent SKUs.")
print(f"Found {len(sku_lists['Lumpy'])} Lumpy SKUs.")

# Get ALL SKUs for this category
all_target_skus = category_skus['id'].unique()
if len(all_target_skus) == 0:
    print("Error: No SKUs found for this category. Stopping.")
    exit()

# ===================================================================
# --- Step 4: Global Feature Engineering ---
# ===================================================================
print("\n--- Step 4: Engineering Features for ALL SKUs ---")
df_target = df_monthly[df_monthly['id'].isin(all_target_skus)].copy()

def create_monthly_features_global(df):
    df_feat = df.copy()
    df_feat['month'] = df_feat['ds'].dt.month
    df_feat['lag_1'] = df_feat.groupby('id')['y'].shift(1)
    df_feat['lag_3'] = df_feat.groupby('id')['y'].shift(3)
    df_feat['lag_12'] = df_feat.groupby('id')['y'].shift(12)
    df_feat['rolling_3'] = df_feat.groupby('id')['y'].shift(1).rolling(3).mean()
    return df_feat

df_features = create_monthly_features_global(df_target)

# Create the target for Model 1 (Classifier)
df_features['did_sell'] = (df_features['y'] > 0).astype(int)

# Add categorical features
df_features['item_id'] = df_features['id'].str.split('_', n=3).str[:3].str.join('_')
df_features['store_id'] = df_features['id'].str.split('_', n=3).str[3:].str.join('_')
df_features['store_id'] = df_features['store_id'].astype('category')
df_features['item_id'] = df_features['item_id'].astype('category')
df_features['id'] = df_features['id'].astype('category')

features = [
    'id', 'item_id', 'store_id', # Categorical
    'month', # Time
    'lag_1', 'lag_3', 'lag_12', 'rolling_3' # History
]
categorical_features = ['id', 'item_id', 'store_id']

# Prepare final training data (drop NaNs from lags)
train_data_full = df_features.dropna().copy()

# Create a list of all historical data (for final output)
historical_df = df_target[['ds', 'id', 'y']] 
historical_df.rename(columns={'y': 'Actuals'}, inplace=True)

# Create a master list to hold all forecasts
all_forecast_dfs = [historical_df]

# ===================================================================
# --- Step 5: MODEL 1 (Stable & Erratic SKUs) ---
# ===================================================================
print("\n--- Step 5: Running Model 1 (Standard) for Stable & Erratic SKUs ---")
stable_erratic_skus = np.concatenate([sku_lists['Stable'], sku_lists['Erratic']])
train_data_model1 = train_data_full[train_data_full['id'].isin(stable_erratic_skus)]

if not train_data_model1.empty:
    # --- Train Model ---
    X_train_m1 = train_data_model1[features]
    y_train_m1 = train_data_model1['y']

    model_stable = lgb.LGBMRegressor(
        objective='regression_l1', n_estimators=200, learning_rate=0.05,
        n_jobs=-1, num_leaves=32
    )
    model_stable.fit(X_train_m1, y_train_m1, categorical_feature=categorical_features)

    # --- Generate Backcast ---
    print("  Generating Backcast for Stable/Erratic...")
    backcast_preds_m1 = model_stable.predict(X_train_m1)
    backcast_preds_m1[backcast_preds_m1 < 0] = 0
    train_data_model1['Backcast'] = np.round(backcast_preds_m1, 0)
    all_forecast_dfs.append(train_data_model1[['ds', 'id', 'Backcast']])

    # --- Generate Forecast ---
    print(f"  Generating {forecast_horizon_months}-Month Forecast for Stable/Erratic...")
    last_month_of_data = df_features['ds'].max()
    start_data = df_features[df_features['id'].isin(stable_erratic_skus)]
    start_data = start_data[start_data['ds'] >= (last_month_of_data - pd.DateOffset(months=24))]
    
    future_preds_list = []
    current_month = last_month_of_data 
    
    for i in range(forecast_horizon_months):
        current_month = current_month + pd.DateOffset(months=1)
        
        future_rows = pd.DataFrame({'id': stable_erratic_skus, 'ds': current_month})
        temp_df = pd.concat([start_data, future_rows])
        temp_df_features = create_monthly_features_global(temp_df)
        X_future = temp_df_features[temp_df_features['ds'] == current_month].copy()
        
        X_future['item_id'] = X_future['id'].str.split('_', n=3).str[:3].str.join('_')
        X_future['store_id'] = X_future['id'].str.split('_', n=3).str[3:].str.join('_')
        X_future['store_id'] = X_future['store_id'].astype('category')
        X_future['item_id'] = X_future['item_id'].astype('category')
        X_future['id'] = X_future['id'].astype('category')
        
        preds = model_stable.predict(X_future[features])
        preds[preds < 0] = 0 
        future_rows['Forecast'] = np.round(preds, 0) # Round to whole numbers
        future_preds_list.append(future_rows[['ds', 'id', 'Forecast']])
        
        future_rows.rename(columns={'Forecast': 'y'}, inplace=True)
        start_data = pd.concat([start_data, future_rows])

    all_forecast_dfs.extend(future_preds_list)
else:
    print("  No Stable/Erratic SKUs found. Skipping Model 1.")

# ===================================================================
# --- Step 6: MODEL 2 (Intermittent & Lumpy SKUs) ---
# ===================================================================
print("\n--- Step 6: Running Model 2 (Two-Part) for Intermittent & Lumpy SKUs ---")
intermittent_lumpy_skus = np.concatenate([sku_lists['Intermittent'], sku_lists['Lumpy']])
train_data_model2 = train_data_full[train_data_full['id'].isin(intermittent_lumpy_skus)]

if not train_data_model2.empty:
    # --- Train Classifier ---
    print("  Training Classifier ('Will it sell?')...")
    X_train_c = train_data_model2[features]
    y_train_c = train_data_model2['did_sell'] # The 0/1 target

    model_classifier = lgb.LGBMClassifier(
        objective='binary', n_estimators=100, learning_rate=0.05, n_jobs=-1
    )
    model_classifier.fit(X_train_c, y_train_c, categorical_feature=categorical_features)

    # --- Train Regressor ---
    print("  Training Regressor ('How much?')...")
    train_data_reg = train_data_model2[train_data_model2['did_sell'] == 1].copy()
    X_train_r = train_data_reg[features]
    y_train_r = train_data_reg['y'] # The actual sales amount

    model_regressor = lgb.LGBMRegressor(
        objective='regression_l1', n_estimators=100, learning_rate=0.05, n_jobs=-1
    )
    model_regressor.fit(X_train_r, y_train_r, categorical_feature=categorical_features)
    
    # --- Generate Forecast ---
    print(f"  Generating {forecast_horizon_months}-Month Forecast for Intermittent/Lumpy...")
    last_month_of_data = df_features['ds'].max()
    start_data = df_features[df_features['id'].isin(intermittent_lumpy_skus)]
    start_data = start_data[start_data['ds'] >= (last_month_of_data - pd.DateOffset(months=24))]

    future_preds_list = []
    current_month = last_month_of_data 

    for i in range(forecast_horizon_months):
        current_month = current_month + pd.DateOffset(months=1)
        
        future_rows = pd.DataFrame({'id': intermittent_lumpy_skus, 'ds': current_month})
        temp_df = pd.concat([start_data, future_rows])
        temp_df_features = create_monthly_features_global(temp_df)
        X_future = temp_df_features[temp_df_features['ds'] == current_month].copy()
        
        X_future['item_id'] = X_future['id'].str.split('_', n=3).str[:3].str.join('_')
        X_future['store_id'] = X_future['id'].str.split('_', n=3).str[3:].str.join('_')
        X_future['store_id'] = X_future['store_id'].astype('category')
        X_future['item_id'] = X_future['item_id'].astype('category')
        X_future['id'] = X_future['id'].astype('category')
        
        # --- The Two-Part Prediction ---
        pred_probs = model_classifier.predict_proba(X_future[features])[:, 1] 
        pred_quants = model_regressor.predict(X_future[features])
        pred_quants[pred_quants < 0] = 0 
        final_preds = pred_probs * pred_quants
        
        future_rows['Forecast'] = np.round(final_preds, 0) # Round to whole numbers
        future_preds_list.append(future_rows[['ds', 'id', 'Forecast']])
        
        future_rows.rename(columns={'Forecast': 'y'}, inplace=True)
        start_data = pd.concat([start_data, future_rows])
    
    all_forecast_dfs.extend(future_preds_list)
else:
    print("  No Intermittent/Lumpy SKUs found. Skipping Model 2.")

# ===================================================================
# --- Step 7: Combine All Results and Save ---
# ===================================================================
print("\n--- Step 7: Combining all results into one master file ---")

# Combine all DataFrames (History, Backcast, Forecasts)
# We will combine them by 'ds' and 'id'
from functools import reduce
master_df = reduce(lambda left, right: pd.merge(left, right, on=['ds', 'id'], how='outer'), all_forecast_dfs)

# Merge in the quadrant classification
master_df = master_df.merge(category_skus[['id', 'demand_type']], on='id', how='left')
master_df = master_df.sort_values(['id', 'ds'])

# Save the final master file
master_df.to_csv(output_csv_master_path, index=False)

print(f"\n--- ALL PROCESSES COMPLETE ---")
print(f"Master forecast file for {TARGET_CATEGORY} saved to:")
print(output_csv_master_path)
print("This file contains the history, backcast (for Stable/Erratic), and forecast for all SKUs.")