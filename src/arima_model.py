import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from skopt import BayesSearchCV
from skopt.space import Integer

# Step 1: Load the dataset and perform basic cleaning
df = pd.read_excel(r'C:\Users\Edward Fynn\Desktop\oil_data.xlsx', sheet_name='Sheet1')
df.columns = ['Time (days)', 'Gas Volume (scf/d)', 'Oil Volume (stb/d)', 'Water Volume (stb/d)', 'GOR (scf/stb)', 'WC (%)',
              'Gas Lift Inj Volume (MMscf/d)', 'Casing Pressure (psia)', 'Tubing Pressure (psia)', 'Active Pressure (psia)',
              'Line Pressure (psia)', 'Sandface Pressure (psia)']
# Basic cleaning: Drop rows with NaN values if any
df = df.dropna()
# Ensure Time_Days is sorted (assuming it's already sequential)
df = df.sort_values('Time (days)').reset_index(drop=True)

# Step 2: Define features and targets
feature_cols = ['Time (days)', 'Water Volume (stb/d)', 'GOR (scf/stb)', 'WC (%)', 'Gas Lift Inj Volume (MMscf/d)',
                'Casing Pressure (psia)', 'Tubing Pressure (psia)', 'Active Pressure (psia)', 'Line Pressure (psia)',
                'Sandface Pressure (psia)']
target_cols = ['Oil Volume (stb/d)', 'Gas Volume (scf/d)']  # Note: Targets are Oil_Volume and Gas_Volume

X = df[feature_cols].values
y_oil = df['Oil Volume (stb/d)'].values
y_gas = df['Gas Volume (scf/d)'].values

# Step 3: Normalize features and targets (0-1 range)
feature_scaler = MinMaxScaler()
target_scaler_oil = MinMaxScaler()
target_scaler_gas = MinMaxScaler()

X_scaled = feature_scaler.fit_transform(X)
y_oil_scaled = target_scaler_oil.fit_transform(y_oil.reshape(-1, 1)).ravel()
y_gas_scaled = target_scaler_gas.fit_transform(y_gas.reshape(-1, 1)).ravel()

# Step 4: Split the data for training and testing (70% train, 30% test, chronological)
split_idx = int(0.7 * len(X_scaled))
X_train = X_scaled[:split_idx]
X_test = X_scaled[split_idx:]
y_oil_train = y_oil_scaled[:split_idx]
y_oil_test = y_oil_scaled[split_idx:]
y_gas_train = y_gas_scaled[:split_idx]
y_gas_test = y_gas_scaled[split_idx:]

# Custom SARIMAX Regressor wrapper
class SARIMAXRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, p=1, d=1, q=1):
        self.p = p
        self.d = d
        self.q = q
        self.order = (p, d, q)

    def set_params(self, **params):
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        self.order = (self.p, self.d, self.q)
        return self

    def fit(self, X, y):
        self.X_train_ = X
        self.y_train_ = y
        self.model_ = sm.tsa.SARIMAX(y, exog=X, order=self.order, seasonal_order=(0, 0, 0, 0))
        self.fitted_model_ = self.model_.fit(disp=False)
        self.fittedvalues_ = self.fitted_model_.fittedvalues
        return self

    def predict(self, X):
        if len(X) == len(self.y_train_):
            return self.fittedvalues_
        else:
            return self.fitted_model_.forecast(steps=len(X), exog=X)

# Step 5 & 3: Hyperparameter optimization with Bayesian optimization for Oil_Volume
search_space_oil = {
    'p': Integer(0, 3),
    'd': Integer(0, 2),
    'q': Integer(0, 3)
}

tscv = TimeSeriesSplit(n_splits=3)
bayes_search_oil = BayesSearchCV(
    SARIMAXRegressor(), search_space_oil, n_iter=20, cv=tscv, n_jobs=1, random_state=42  # n_jobs=1 to avoid parallel issues
)
bayes_search_oil.fit(X_train, y_oil_train)

# Print hyperparameters for Oil
print("Best hyperparameters for Oil Volume:")
print({'p': bayes_search_oil.best_params_['p'], 'd': bayes_search_oil.best_params_['d'], 'q': bayes_search_oil.best_params_['q']})

# Train final model for Oil
model_oil = SARIMAXRegressor(
    p=bayes_search_oil.best_params_['p'],
    d=bayes_search_oil.best_params_['d'],
    q=bayes_search_oil.best_params_['q']
)
model_oil.fit(X_train, y_oil_train)

# Step 5 & 3: Hyperparameter optimization with Bayesian optimization for Gas_Volume
bayes_search_gas = BayesSearchCV(
    SARIMAXRegressor(), search_space_oil, n_iter=20, cv=tscv, n_jobs=1, random_state=42
)
bayes_search_gas.fit(X_train, y_gas_train)

# Print hyperparameters for Gas
print("Best hyperparameters for Gas Volume:")
print({'p': bayes_search_gas.best_params_['p'], 'd': bayes_search_gas.best_params_['d'], 'q': bayes_search_gas.best_params_['q']})

# Train final model for Gas
model_gas = SARIMAXRegressor(
    p=bayes_search_gas.best_params_['p'],
    d=bayes_search_gas.best_params_['d'],
    q=bayes_search_gas.best_params_['q']
)
model_gas.fit(X_train, y_gas_train)

# Step 6: Analyze performance
def evaluate_model(y_true, y_pred, dataset_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset_name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    return mae, rmse, r2

# Predictions (scaled)
y_oil_train_pred = model_oil.fittedvalues_
y_oil_test_pred = model_oil.fitted_model_.forecast(steps=len(X_test), exog=X_test)
y_gas_train_pred = model_gas.fittedvalues_
y_gas_test_pred = model_gas.fitted_model_.forecast(steps=len(X_test), exog=X_test)

# Performance for Oil
print("\nOil Volume Performance:")
evaluate_model(y_oil_train, y_oil_train_pred, "Training")
evaluate_model(y_oil_test, y_oil_test_pred, "Testing")

# Performance for Gas
print("\nGas Volume Performance:")
evaluate_model(y_gas_train, y_gas_train_pred, "Training")
evaluate_model(y_gas_test, y_gas_test_pred, "Testing")

plt.rcParams['font.family'] = ('Times New Roman')

# Inverse transform to original scale for plotting
y_oil_train_orig = target_scaler_oil.inverse_transform(y_oil_train.reshape(-1, 1)).ravel()
y_oil_test_orig = target_scaler_oil.inverse_transform(y_oil_test.reshape(-1, 1)).ravel()
y_oil_train_pred_orig = target_scaler_oil.inverse_transform(y_oil_train_pred.reshape(-1, 1)).ravel()
y_oil_test_pred_orig = target_scaler_oil.inverse_transform(y_oil_test_pred.reshape(-1, 1)).ravel()

y_gas_train_orig = target_scaler_gas.inverse_transform(y_gas_train.reshape(-1, 1)).ravel()
y_gas_test_orig = target_scaler_gas.inverse_transform(y_gas_test.reshape(-1, 1)).ravel()
y_gas_train_pred_orig = target_scaler_gas.inverse_transform(y_gas_train_pred.reshape(-1, 1)).ravel()
y_gas_test_pred_orig = target_scaler_gas.inverse_transform(y_gas_test_pred.reshape(-1, 1)).ravel()

# Step 7: Create scatter plots
fig_scatter, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Oil scatter
ax1.scatter(y_oil_train_orig, y_oil_train_pred_orig, color='red', alpha=0.6, label='Training')
ax1.scatter(y_oil_test_orig, y_oil_test_pred_orig, color='blue', alpha=0.6, label='Testing')
min_val = 0  # Set minimum to 0
max_val = max(np.max(y_oil_train_orig), np.max(y_oil_test_orig), np.max(y_oil_train_pred_orig), np.max(y_oil_test_pred_orig))
ax1.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal')
ax1.set_xlabel('Actual Oil Volume (stb/d)')
ax1.set_ylabel('Predicted Oil Volume (stb/d)')
ax1.set_title('Oil Volume: Actual vs Predicted')
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.grid(True)
ax1.legend()

# Gas scatter
ax2.scatter(y_gas_train_orig, y_gas_train_pred_orig, color='red', alpha=0.6, label='Training')
ax2.scatter(y_gas_test_orig, y_gas_test_pred_orig, color='blue', alpha=0.6, label='Testing')
min_val_g = 0  # Set minimum to 0
max_val_g = max(np.max(y_gas_train_orig), np.max(y_gas_test_orig), np.max(y_gas_train_pred_orig), np.max(y_gas_test_pred_orig))
ax2.plot([min_val_g, max_val_g], [min_val_g, max_val_g], 'k--', lw=2, label='Ideal')
ax2.set_xlabel('Actual Gas Volume (scf/d)')
ax2.set_ylabel('Predicted Gas Volume (scf/d)')
ax2.set_title('Gas Volume: Actual vs Predicted')
ax2.set_xlim(min_val_g, max_val_g)
ax2.set_ylim(min_val_g, max_val_g)
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()
