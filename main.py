import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Setup
DATA_PATH = 'data/data.csv'
SCREENSHOTS_DIR = 'screenshots'
if not os.path.exists(SCREENSHOTS_DIR):
    os.makedirs(SCREENSHOTS_DIR)

# 2. Data Loading
print("--- Data Loading ---")
df = pd.read_csv(DATA_PATH)
print(f"Dataset Loaded Successfully. Shape: {df.shape}")

# 3. Full EDA
print("\n--- Exploratory Data Analysis ---")
print("Data Types:\n", df.dtypes)
print("\nSummary Statistics:\n", df.describe())
print("\nNull Values:\n", df.isnull().sum())

# Correlation Matrix (Numerical only)
plt.figure(figsize=(12, 8))
corr_matrix = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig(f"{SCREENSHOTS_DIR}/correlation_heatmap.png")
plt.close()

# 4. Data Preprocessing
print("\n--- Data Preprocessing ---")

# Handle missing/invalid data: Remove rows where price is 0
df = df[df['price'] > 0]
print(f"Filtered rows with price > 0. New shape: {df.shape}")

# Drop columns with too high cardinality or low relevance for a basic model
# street, date, country (all USA), statezip (high cardinality but maybe keep if encoded)
cols_to_drop = ['date', 'street', 'country']
df = df.drop(columns=cols_to_drop)

# Encode Categorical Variables
# city and statezip
le = LabelEncoder()
df['city'] = le.fit_transform(df['city'])
df['statezip'] = le.fit_transform(df['statezip'])

# Skewness Handling: Log Transform for Price
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df['price'], kde=True)
plt.title('Price Distribution (Original)')

df['price_log'] = np.log1p(df['price'])

plt.subplot(1, 2, 2)
sns.histplot(df['price_log'], kde=True)
plt.title('Price Distribution (Log Transformed)')
plt.savefig(f"{SCREENSHOTS_DIR}/price_distribution.png")
plt.close()

# Prepare Features and Target
X = df.drop(['price', 'price_log'], axis=1)
y = df['price_log'] # Using log transformed target for training

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Modeling
print("\n--- Modeling & Evaluation ---")

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

def evaluate(y_true, y_pred, model_name):
    # Transform back to original scale
    y_true_orig = np.expm1(y_true)
    y_pred_orig = np.expm1(y_pred)
    
    r2 = r2_score(y_true_orig, y_pred_orig)
    mae = mean_absolute_error(y_true_orig, y_pred_orig)
    rmse = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))
    
    print(f"\n[{model_name} Results]")
    print(f"R² Score: {r2:.4f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    return r2, mae, rmse

lr_metrics = evaluate(y_test, y_pred_lr, "Linear Regression")
rf_metrics = evaluate(y_test, y_pred_rf, "Random Forest")

# 7. Final Visualizations
best_model = "Random Forest" if rf_metrics[0] > lr_metrics[0] else "Linear Regression"
best_preds = y_pred_rf if best_model == "Random Forest" else y_pred_lr

# Actual vs Predicted (Best Model)
plt.figure(figsize=(8, 6))
plt.scatter(np.expm1(y_test), np.expm1(best_preds), alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title(f'Actual vs Predicted - {best_model}')
plt.savefig(f"{SCREENSHOTS_DIR}/actual_vs_predicted.png")
plt.close()

# Feature Importance (Random Forest)
importances = rf.feature_importances_
feature_names = X.columns
feat_importances = pd.Series(importances, index=feature_names)
plt.figure(figsize=(10, 6))
feat_importances.nlargest(10).plot(kind='barh')
plt.title('Top 10 Feature Importances (Random Forest)')
plt.savefig(f"{SCREENSHOTS_DIR}/feature_importance.png")
plt.close()

# 8. Summary
print("\n--- Final Summary ---")
print(f"METRICS_START")
print(f"Linear Regression R2: {lr_metrics[0]:.4f}, MAE: {lr_metrics[1]:.2f}, RMSE: {lr_metrics[2]:.2f}")
print(f"Random Forest R2: {rf_metrics[0]:.4f}, MAE: {rf_metrics[1]:.2f}, RMSE: {rf_metrics[2]:.2f}")
print(f"METRICS_END")
print(f"Model Comparison: Random Forest (R²={rf_metrics[0]:.4f}) vs Linear Regression (R²={lr_metrics[0]:.4f})")
print(f"The {best_model} performed better because it achieved a higher R² Score and lower error metrics.")
print(f"All visualizations saved in '{SCREENSHOTS_DIR}/' folder.")
