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

# --- Constants ---
# (These will be set by the user)

# ===================================================================
# --- Step 1: Get User Inputs ---
# ===================================================================
print("--- Starting Advanced (Two-Part) Forecasting Model ---")

# --- Get TARGET_CATEGORY ---
while True:
    cat_input = input("Enter the Target Category (FOODS, HOBBIES, or HOUSEHOLD): ").upper()
    if cat_input in ['FOODS', 'HOBBIES', 'HOUSEHOLD']:
        TARGET_CATEGORY = cat_input
        break
    else:
        print("Invalid category. Please try again.")

# --- Get TARGET_QUADRANT ---
while True:
    quad_input = input("Enter the Target Quadrant (Intermittent or Lumpy): ").capitalize()
    if quad_input in ['Intermittent', 'Lumpy']:
        TARGET_QUADRANT = quad_input
        break
    else:
        print("Invalid quadrant. Please enter 'Intermittent' or 'Lumpy'.")

# --- Get FORECAST_HORIZON_MONTHS ---
while True:
    try:
        forecast_horizon_months = int(input(f"Enter the forecast horizon for {TARGET_QUADRANT}-{TARGET_CATEGORY} (in months, e.g., 6, 12): "))
        if forecast_horizon_months > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Invalid input. Please enter a number.")

print(f"\nOK. Building {forecast_horizon_months}-month forecast for {TARGET_QUADRANT}-{TARGET_CATEGORY} SKUs.")

# --- DYNAMICALLY set output file names ---
output_csv_pivot_path = os.path.join(base_path, f'{TARGET_QUADRANT.lower()}_{TARGET_CATEGORY.lower()}_forecast_PIVOT.csv')
output_csv_power_bi_path = os.path.join(base_path, f'{TARGET_QUADRANT.lower()}_{TARGET_CATEGORY.lower()}_data_for_POWER_BI.csv')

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
# --- Step 3: Identify Target SKUs ---
# ===================================================================
print(f"\n--- Step 3: Identifying {TARGET_QUADRANT}-{TARGET_CATEGORY} SKUs ---")
try:
    analysis_df = pd.read_csv(analysis_file_path)
except FileNotFoundError:
    print(f"Error: Could not find '{analysis_file_path}'")
    exit()

target_sku_df = analysis_df[
    (analysis_df['cat_id'] == TARGET_CATEGORY) & 
    (analysis_df['demand_type'] == TARGET_QUADRANT)
]
target_sku_list = target_sku_df['id'].unique()
print(f"Found {len(target_sku_list)} SKUs in this quadrant.")

if len(target_sku_list) == 0:
    print("Error: No SKUs found matching the criteria. Stopping.")
    exit()

# ===================================================================
# --- Step 4: Feature Engineering (for BOTH models) ---
# ===================================================================
print("\n--- Step 4: Engineering Features ---")
df_target = df_monthly[df_monthly['id'].isin(target_sku_list)].copy()

def create_monthly_features_global(df):
    df_feat = df.copy()
    df_feat['month'] = df_feat['ds'].dt.month
    df_feat['lag_1'] = df_feat.groupby('id')['y'].shift(1)
    df_feat['lag_3'] = df_feat.groupby('id')['y'].shift(3)
    df_feat['lag_12'] = df_feat.groupby('id')['y'].shift(12)
    df_feat['rolling_3'] = df_feat.groupby('id')['y'].shift(1).rolling(3).mean()
    return df_feat

df_features = create_monthly_features_global(df_target)

# Create the target for Model 1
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

# ===================================================================
# --- Step 5: Train MODEL 1 (The Classifier) ---
# ===================================================================
print("\n--- Step 5: Training Model 1 (Classifier: 'Will it sell?') ---")

X_train_c = train_data_full[features]
y_train_c = train_data_full['did_sell'] # The 0/1 target

model_classifier = lgb.LGBMClassifier(
    objective='binary',
    n_estimators=100,
    learning_rate=0.05,
    n_jobs=-1
)
model_classifier.fit(X_train_c, y_train_c, categorical_feature=categorical_features)

print("Classifier training complete.")

# ===================================================================
# --- Step 6: Train MODEL 2 (The Regressor) ---
# ===================================================================
print("\n--- Step 6: Training Model 2 (Regressor: 'How much?') ---")

# Train ONLY on months where a sale happened
train_data_reg = train_data_full[train_data_full['did_sell'] == 1].copy()

X_train_r = train_data_reg[features]
y_train_r = train_data_reg['y'] # The actual sales amount

model_regressor = lgb.LGBMRegressor(
    objective='regression_l1', 
    n_estimators=100,
    learning_rate=0.05,
    n_jobs=-1
)
model_regressor.fit(X_train_r, y_train_r, categorical_feature=categorical_features)

print("Regressor training complete.")

# ===================================================================
# --- Step 7: Generate Iterative Forecast ---
# ===================================================================
print(f"\n--- Step 7: Generating {forecast_horizon_months}-Month Forecast (Iterative) ---")

last_month_of_data = df_features['ds'].max() # '2016-03-31'
start_data = df_features[df_features['ds'] >= (last_month_of_data - pd.DateOffset(months=24))]
future_preds_list = []
current_month = last_month_of_data 

for i in range(forecast_horizon_months):
    current_month = current_month + pd.DateOffset(months=1) 
    print(f"  Forecasting month {i+1}/{forecast_horizon_months}... {current_month.strftime('%Y-%m')}")
    
    future_rows = pd.DataFrame({'id': target_sku_list, 'ds': current_month})
    temp_df = pd.concat([start_data, future_rows])
    temp_df_features = create_monthly_features_global(temp_df)
    X_future = temp_df_features[temp_df_features['ds'] == current_month].copy()
    
    # Add categorical types
    X_future['item_id'] = X_future['id'].str.split('_', n=3).str[:3].str.join('_')
    X_future['store_id'] = X_future['id'].str.split('_', n=3).str[3:].str.join('_')
    X_future['store_id'] = X_future['store_id'].astype('category')
    X_future['item_id'] = X_future['item_id'].astype('category')
    X_future['id'] = X_future['id'].astype('category')
    
    # --- The Two-Part Prediction ---
    # 1. Predict PROBABILITY of sale (e.g., 0.25)
    pred_probs = model_classifier.predict_proba(X_future[features])[:, 1] 
    
    # 2. Predict QUANTITY of sale (e.g., 80)
    pred_quants = model_regressor.predict(X_future[features])
    pred_quants[pred_quants < 0] = 0 
    
    # 3. Final Forecast = Probability * Quantity
    final_preds = pred_probs * pred_quants
    
    future_rows['y'] = np.round(final_preds, 0) # Round to whole numbers
    
    future_preds_list.append(future_rows)
    start_data = pd.concat([start_data, future_rows])

print("Iterative forecast complete.")
final_forecast_df = pd.concat(future_preds_list)
final_forecast_df.rename(columns={'y': 'Forecast'}, inplace=True)

# ===================================================================
# --- Step 8: Save BOTH Output Files ---
# ===================================================================
print("\n--- Step 8: Saving Final Output Files ---")

# --- 1. Prepare the FULL "LONG" DataFrame (for Excel PivotChart) ---
print(f"Preparing data for {output_csv_power_bi_path}...")

historical_df = df_target[['ds', 'id', 'y']] 
historical_df.rename(columns={'y': 'Actuals'}, inplace=True)
forecast_df = final_forecast_df[['ds', 'id', 'Forecast']]

power_bi_df = pd.concat([historical_df, forecast_df], ignore_index=True)
power_bi_df = power_bi_df.sort_values(['id', 'ds'])

power_bi_df.to_csv(output_csv_power_bi_path, index=False)
print(f"  Successfully saved LONG file: {output_csv_power_bi_path}")

# --- 2. Prepare the PIVOT DataFrame (for simple Excel view) ---
print(f"Preparing data for {output_csv_pivot_path}...")

power_bi_df['Value'] = power_bi_df['Actuals'].fillna(power_bi_df['Forecast'])
power_bi_df['Month-Year'] = power_bi_df['ds'].dt.strftime('%Y-%m')

df_pivot = power_bi_df.pivot_table(
    index='id', 
    columns='Month-Year', 
    values='Value'
)
df_pivot = df_pivot.fillna(0).astype(int)

df_pivot.to_csv(output_csv_pivot_path)
print(f"  Successfully saved PIVOT file: {output_csv_pivot_path}")

print(f"\n--- ALL PROCESSES COMPLETE for {TARGET_QUADRANT}-{TARGET_CATEGORY} ---")