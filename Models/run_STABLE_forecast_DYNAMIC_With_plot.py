import pandas as pd
import numpy as np
import os
import time
import matplotlib.pyplot as plt # Make sure this is imported
import warnings

# --- Model Imports ---
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression  
from sklearn.tree import DecisionTreeRegressor 

# Suppress warnings
warnings.filterwarnings("ignore")

# --- 1. Define File Paths ---
base_path = r'C:\Users\deva\OneDrive\Desktop\IIT\M5 Forecast'
sales_data_path = os.path.join(base_path, 'm5_sales_long_format.parquet')
analysis_file_path = os.path.join(base_path, 'sku_MONTHLY_demand_analysis.csv') 

# --- Constants ---
TEST_PERIOD_MONTHS = 12 

# --- Get User Inputs ---
print("--- Starting 'Stable' Forecasting Model ---")
while True:
    cat_input = input("Enter the Target Category (FOODS, HOBBIES, or HOUSEHOLD): ").upper()
    if cat_input in ['FOODS', 'HOBBIES', 'HOUSEHOLD']:
        TARGET_CATEGORY = cat_input
        break
    else:
        print("Invalid category. Please try again.")

while True:
    quad_input = input("Enter the Target Quadrant (e.g., Stable, Erratic): ").capitalize()
    if quad_input in ['Stable', 'Erratic']:
        TARGET_QUADRANT = quad_input
        break
    else:
        print("Invalid quadrant. Please enter 'Stable' or 'Erratic'.")

while True:
    try:
        forecast_horizon_months = int(input(f"Enter the forecast horizon for {TARGET_QUADRANT}-{TARGET_CATEGORY} (in months, e.g., 12): "))
        if forecast_horizon_months > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Invalid input. Please enter a number.")
        
# --- DYNAMICALLY set output file names ---
output_csv_pivot_path = os.path.join(base_path, f'{TARGET_QUADRANT.lower()}_{TARGET_CATEGORY.lower()}_forecast_PIVOT.csv')
output_csv_power_bi_path = os.path.join(base_path, f'{TARGET_QUADRANT.lower()}_{TARGET_CATEGORY.lower()}_data_for_POWER_BI.csv')
# --- NEW: Path for saving charts ---
chart_output_path = os.path.join(base_path, 'model_competition_charts')
if not os.path.exists(chart_output_path):
    os.makedirs(chart_output_path)
print(f"Competition charts will be saved to: {chart_output_path}")

print(f"\nOK. Building {forecast_horizon_months}-month forecast for {TARGET_QUADRANT}-{TARGET_CATEGORY} SKUs.")

# ===================================================================
# --- Step 1: Load and Aggregate Data to MONTHLY ---
# ===================================================================
print("\n--- Step 1: Loading 58M+ daily rows... ---")
try:
    all_sales_data = pd.read_parquet(sales_data_path, columns=['id', 'date', 'sales'])
except FileNotFoundError:
    print(f"Error: File not found at {sales_data_path}")
    exit()

print("Aggregating daily sales to MONTHLY...")
all_sales_data['date'] = pd.to_datetime(all_sales_data['date'])
df_monthly = all_sales_data.groupby('id').resample('ME', on='date')['sales'].sum().reset_index()
df_monthly.rename(columns={'date': 'ds', 'sales': 'y'}, inplace=True)
del all_sales_data 

print("Dropping incomplete last month (Apr 2016)...")
last_date = df_monthly['ds'].max()
df_monthly = df_monthly[df_monthly['ds'] < last_date].copy()
print(f"Using all history. Last full month of data: {df_monthly['ds'].max().strftime('%Y-%m')}")


# ===================================================================
# --- Step 2: Identify Target SKUs ---
# ===================================================================
print(f"\n--- Step 2: Identifying {TARGET_QUADRANT}-{TARGET_CATEGORY} SKUs ---")
try:
    analysis_df = pd.read_csv(analysis_file_path)
except FileNotFoundError:
    print(f"Error: Could not find '{analysis_file_path}'")
    print("Please run the 'analyze_MONTHLY_demand_patterns.py' script first.")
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
# --- Step 3: Run 6-MODEL MONTHLY Competition & PLOT ---
# ===================================================================
print("\n--- Step 3: Re-Analyzing Models on MONTHLY Data ---")
target_monthly_sales = df_monthly[df_monthly['id'].isin(target_sku_list)]
agg_monthly_sales = target_monthly_sales.groupby('ds')['y'].sum().reset_index()

train_df = agg_monthly_sales.iloc[:-TEST_PERIOD_MONTHS]
test_df = agg_monthly_sales.iloc[-TEST_PERIOD_MONTHS:]

competition_results = []

def create_monthly_features_uni(df):
    df_feat = df.copy()
    df_feat['month'] = df_feat['ds'].dt.month
    df_feat['lag_1'] = df_feat['y'].shift(1)
    df_feat['lag_3'] = df_feat['y'].shift(3)
    df_feat['lag_12'] = df_feat['y'].shift(12) 
    df_feat['rolling_3'] = df_feat['y'].shift(1).rolling(3).mean()
    return df_feat.fillna(0)

X_train_df = create_monthly_features_uni(train_df)
X_test_df = create_monthly_features_uni(test_df)
features = ['month', 'lag_1', 'lag_3', 'lag_12', 'rolling_3']

print("  Running 6-model competition (Prophet, ETS, SARIMAX, LR, DT, LGBM)...")

# --- 1. Prophet ---
print("  Running Prophet...")
model_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False).fit(train_df)
future_prophet = model_prophet.make_future_dataframe(periods=TEST_PERIOD_MONTHS, freq='ME')
fcst_prophet_full = model_prophet.predict(future_prophet)
fcst_prophet = fcst_prophet_full.iloc[-TEST_PERIOD_MONTHS:]
rmse_prophet = np.sqrt(mean_squared_error(test_df['y'], fcst_prophet['yhat']))
competition_results.append({'Model': 'Prophet', 'RMSE': rmse_prophet})
# --- PLOT PROPHET ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(fcst_prophet_full['ds'], fcst_prophet_full['yhat'], label='Backcast & Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: Prophet')
plt.savefig(os.path.join(chart_output_path, 'model_competition_prophet.png'))
plt.close(fig)

# --- 2. ETS ---
print("  Running ETS...")
model_ets = ExponentialSmoothing(train_df['y'], trend='add', seasonal='add', seasonal_periods=12).fit()
fcst_ets = model_ets.forecast(steps=TEST_PERIOD_MONTHS)
rmse_ets = np.sqrt(mean_squared_error(test_df['y'], fcst_ets))
competition_results.append({'Model': 'ETS', 'RMSE': rmse_ets})
# --- PLOT ETS ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(train_df['ds'], model_ets.fittedvalues, label='Backcast', linestyle='--')
ax.plot(test_df['ds'], fcst_ets, label='Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: ETS')
plt.savefig(os.path.join(chart_output_path, 'model_competition_ets.png'))
plt.close(fig)

# --- 3. SARIMAX ---
print("  Running SARIMAX...")
model_sarimax = SARIMAX(train_df.set_index('ds')['y'], order=(1, 1, 1), seasonal_order=(1, 0, 1, 12)).fit(disp=False)
fcst_sarimax = model_sarimax.get_forecast(steps=TEST_PERIOD_MONTHS).predicted_mean
rmse_sarimax = np.sqrt(mean_squared_error(test_df['y'], fcst_sarimax))
competition_results.append({'Model': 'SARIMAX', 'RMSE': rmse_sarimax})
# --- PLOT SARIMAX ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(train_df['ds'][1:], model_sarimax.get_prediction(start=1).predicted_mean, label='Backcast', linestyle='--')
ax.plot(test_df['ds'], fcst_sarimax, label='Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: SARIMAX')
plt.savefig(os.path.join(chart_output_path, 'model_competition_sarimax.png'))
plt.close(fig)

# --- 4. Linear Regression ---
print("  Running Linear Regression...")
model_lr = LinearRegression().fit(X_train_df[features], X_train_df['y'])
fcst_lr = model_lr.predict(X_test_df[features])
rmse_lr = np.sqrt(mean_squared_error(test_df['y'], fcst_lr))
competition_results.append({'Model': 'Linear Regression', 'RMSE': rmse_lr})
# --- PLOT LR ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(train_df['ds'], model_lr.predict(X_train_df[features]), label='Backcast', linestyle='--')
ax.plot(test_df['ds'], fcst_lr, label='Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: Linear Regression')
plt.savefig(os.path.join(chart_output_path, 'model_competition_lr.png'))
plt.close(fig)

# --- 5. Decision Tree ---
print("  Running Decision Tree...")
model_dt = DecisionTreeRegressor(random_state=42).fit(X_train_df[features], X_train_df['y'])
fcst_dt = model_dt.predict(X_test_df[features])
rmse_dt = np.sqrt(mean_squared_error(test_df['y'], fcst_dt))
competition_results.append({'Model': 'Decision Tree', 'RMSE': rmse_dt})
# --- PLOT DT ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(train_df['ds'], model_dt.predict(X_train_df[features]), label='Backcast', linestyle='--')
ax.plot(test_df['ds'], fcst_dt, label='Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: Decision Tree')
plt.savefig(os.path.join(chart_output_path, 'model_competition_dt.png'))
plt.close(fig)

# --- 6. LightGBM ---
print("  Running LightGBM...")
model_lgbm = lgb.LGBMRegressor(objective='regression_l1', n_estimators=100).fit(X_train_df[features], X_train_df['y'])
fcst_lgbm = model_lgbm.predict(X_test_df[features])
rmse_lgbm = np.sqrt(mean_squared_error(test_df['y'], fcst_lgbm))
competition_results.append({'Model': 'LightGBM', 'RMSE': rmse_lgbm})
# --- PLOT LGBM ---
fig, ax = plt.subplots(figsize=(14, 7))
ax.plot(train_df['ds'], train_df['y'], label='Actuals (Train)')
ax.plot(test_df['ds'], test_df['y'], label='Actuals (Test)', color='orange')
ax.plot(train_df['ds'], model_lgbm.predict(X_train_df[features]), label='Backcast', linestyle='--')
ax.plot(test_df['ds'], fcst_lgbm, label='Forecast', color='green', linestyle='--')
ax.legend()
ax.set_title('Model Competition: LightGBM')
plt.savefig(os.path.join(chart_output_path, 'model_competition_lgbm.png'))
plt.close(fig)

print("  ...Competition complete. All 6 charts saved.")

# --- Show the Final Competition Results ---
print("\n--- MONTHLY Model Competition Results ---")
avg_monthly_sales = train_df['y'].mean()
print(f"Average Monthly Sales (for this group): {avg_monthly_sales:,.2f} units")
results_df = pd.DataFrame(competition_results)
results_df['nRMSE (Error % of Avg)'] = (results_df['RMSE'] / avg_monthly_sales) * 100
results_df = results_df.sort_values('RMSE')
print(results_df.round(2))
print(f"\nChampion Model: {results_df.iloc[0]['Model']}")
print("Proceeding with LightGBM as it's the only model that scales to all SKUs.")

# ===================================================================
# --- Step 4: Train 'Specialist' GLOBAL Monthly Model ---
# ===================================================================
print("\n--- Step 4: Building GLOBAL Monthly Model ---")
df_specialist = df_monthly[df_monthly['id'].isin(target_sku_list)].copy()

print("Creating global monthly features...")
def create_monthly_features_global(df):
    df_feat = df.copy()
    df_feat['month'] = df_feat['ds'].dt.month
    df_feat['lag_1'] = df_feat.groupby('id')['y'].shift(1)
    df_feat['lag_3'] = df_feat.groupby('id')['y'].shift(3)
    df_feat['lag_12'] = df_feat.groupby('id')['y'].shift(12)
    df_feat['rolling_3'] = df_feat.groupby('id')['y'].shift(1).rolling(3).mean()
    return df_feat

df_features = create_monthly_features_global(df_specialist)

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

print("Training final model...")
train_data = df_features.dropna().copy() 
X_train = train_data[features]
y_train = train_data['y']

model_global = lgb.LGBMRegressor(
    objective='regression_l1', n_estimators=200, learning_rate=0.05,
    n_jobs=-1, num_leaves=32
)
model_global.fit(X_train, y_train, categorical_feature=categorical_features)

print("Generating 'Backcast' (model fit on training data)...")
backcast_preds = model_global.predict(X_train)
backcast_preds[backcast_preds < 0] = 0
train_data['Backcast'] = np.round(backcast_preds, 0) # Round to whole numbers

# ===================================================================
# --- Step 5: Generate DYNAMIC-Month Iterative Forecast ---
# ===================================================================
print(f"\n--- Step 5: Generating {forecast_horizon_months}-Month Forecast (Iterative) ---")

last_month_of_data = df_features['ds'].max() # '2016-03-31'
start_data = df_features[df_features['ds'] >= (last_month_of_data - pd.DateOffset(months=24))]
future_preds = []
current_month = last_month_of_data 

for i in range(forecast_horizon_months):
    current_month = current_month + pd.DateOffset(months=1) # '2016-04-30'
    print(f"  Forecasting month {i+1}/{forecast_horizon_months}... {current_month.strftime('%Y-%m')}")
    
    future_rows = pd.DataFrame({'id': target_sku_list, 'ds': current_month})
    temp_df = pd.concat([start_data, future_rows])
    temp_df_features = create_monthly_features_global(temp_df)
    X_future = temp_df_features[temp_df_features['ds'] == current_month].copy()
    
    X_future['item_id'] = X_future['id'].str.split('_', n=3).str[:3].str.join('_')
    X_future['store_id'] = X_future['id'].str.split('_', n=3).str[3:].str.join('_')
    X_future['store_id'] = X_future['store_id'].astype('category')
    X_future['item_id'] = X_future['item_id'].astype('category')
    X_future['id'] = X_future['id'].astype('category')
    
    preds = model_global.predict(X_future[features])
    preds[preds < 0] = 0 
    future_rows['y'] = np.round(preds, 0) # Round to whole numbers
    
    future_preds.append(future_rows)
    start_data = pd.concat([start_data, future_rows])

print("Iterative forecast complete.")
final_forecast_df = pd.concat(future_preds)
final_forecast_df.rename(columns={'y': 'Forecast'}, inplace=True)

# ===================================================================
# --- Step 6: Save BOTH Output Files (RECTIFIED) ---
# ===================================================================
print("\n--- Step 6: Saving Final Output Files ---")

# --- 1. Prepare the FULL "LONG" DataFrame (for Excel PivotChart) ---
print(f"Preparing data for {output_csv_power_bi_path}...")

historical_df = df_specialist[['ds', 'id', 'y']] 
historical_df.rename(columns={'y': 'Actuals'}, inplace=True)
backcast_df = train_data[['ds', 'id', 'Backcast']]
forecast_df = final_forecast_df[['ds', 'id', 'Forecast']]

power_bi_df = historical_df.merge(backcast_df, on=['ds', 'id'], how='left')
power_bi_df = pd.concat([power_bi_df, forecast_df], ignore_index=True)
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