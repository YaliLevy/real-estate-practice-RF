# Random Forest Regressor for House Price Prediction
# This script builds a machine learning model to predict house prices using Random Forest algorithm

# ==================== Import Required Libraries ====================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime

# ==================== 1. Load the Dataset ====================
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

# Load the CSV file
df = pd.read_csv('Project housing data .csv')

# Display basic information about the dataset
print(f"\nDataset Shape: {df.shape}")
print(f"Total Rows: {df.shape[0]}, Total Columns: {df.shape[1]}")
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Display column names and data types
print("\nDataset Info:")
print(df.info())

# ==================== 2. Check for Missing Values ====================
print("\n" + "=" * 70)
print("CHECKING FOR MISSING VALUES")
print("=" * 70)

missing_values = df.isnull().sum()
print("\nMissing values per column:")
print(missing_values)

# Handle missing values if any exist
if missing_values.sum() > 0:
    print("\nMissing values detected! Filling with median values...")
    df.fillna(df.median(), inplace=True)
    print("Missing values handled successfully.")
else:
    print("\nNo missing values detected. Dataset is clean!")

# ==================== 2.5. Feature Engineering ====================
print("\n" + "=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)

print("\nCreating new features to enhance model performance...")

# Calculate current year for house age
current_year = datetime.now().year

# Create new engineered features
df['house_age'] = current_year - df['yr_built']
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
df['living_to_lot_ratio'] = df['sqft_living'] / (df['sqft_lot'] + 1)  # Add 1 to avoid division by zero
df['basement_ratio'] = df['sqft_basement'] / (df['sqft_living'] + 1)
df['above_ground_ratio'] = df['sqft_above'] / (df['sqft_living'] + 1)
df['room_size_avg'] = df['sqft_living'] / (df['total_rooms'] + 1)

print("\nNew features created:")
print("  1. house_age: Age of the house (current_year - yr_built)")
print("  2. total_rooms: Total number of rooms (bedrooms + bathrooms)")
print("  3. living_to_lot_ratio: Ratio of living space to lot size")
print("  4. basement_ratio: Proportion of basement to total living space")
print("  5. above_ground_ratio: Proportion of above-ground space")
print("  6. room_size_avg: Average room size")

print(f"\nDataset now has {df.shape[1]} columns (original + engineered features)")

# ==================== 3. Prepare Features and Target Variable ====================
print("\n" + "=" * 70)
print("PREPARING DATA FOR MODELING")
print("=" * 70)

# Define features (X) and target variable (y)
# Include both original features and engineered features
X = df[['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors',
        'waterfront', 'view', 'condition', 'sqft_above', 'sqft_basement', 'yr_built',
        'house_age', 'total_rooms', 'living_to_lot_ratio', 'basement_ratio',
        'above_ground_ratio', 'room_size_avg']]
y = df['price']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nTotal features: {X.shape[1]} (11 original + 6 engineered)")
print(f"\nAll feature columns:")
for i, col in enumerate(X.columns, 1):
    feature_type = "Engineered" if col in ['house_age', 'total_rooms', 'living_to_lot_ratio',
                                            'basement_ratio', 'above_ground_ratio', 'room_size_avg'] else "Original"
    print(f"  {i:2d}. {col:25s} ({feature_type})")

# ==================== 4. Split Data into Training and Testing Sets ====================
print("\n" + "=" * 70)
print("SPLITTING DATA")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"Testing set size: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")

# ==================== 5. Initialize and Train the Random Forest Model ====================
print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST MODEL")
print("=" * 70)

# Initialize Random Forest Regressor with default parameters
rf_model = RandomForestRegressor(random_state=42)

print("\nTraining the model...")
# Train the model
rf_model.fit(X_train, y_train)
print("Model training completed!")

# ==================== 6. Make Predictions and Evaluate the Model ====================
print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# Make predictions on the test set
y_pred = rf_model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Display the results
print("\nPerformance Metrics on Test Set:")
print("-" * 50)
print(f"Mean Absolute Error (MAE):        ${mae:,.2f}")
print(f"Root Mean Squared Error (RMSE):   ${rmse:,.2f}")
print(f"R² Score:                         {r2:.4f}")
print("-" * 50)

# Interpretation
print("\nInterpretation:")
print(f"- On average, predictions are off by ${mae:,.2f}")
print(f"- The model explains {r2*100:.2f}% of the variance in house prices")

# Display some sample predictions
print("\nSample Predictions (first 5 test samples):")
print("-" * 50)
comparison_df = pd.DataFrame({
    'Actual Price': y_test.values[:5],
    'Predicted Price': y_pred[:5],
    'Difference': y_test.values[:5] - y_pred[:5]
})
print(comparison_df.to_string(index=False))

# ==================== 6.5. Cross-Validation ====================
print("\n" + "=" * 70)
print("CROSS-VALIDATION ANALYSIS")
print("=" * 70)

print("\nPerforming 5-Fold Cross-Validation...")
print("This provides a more reliable estimate of model performance...")

# Perform 5-fold cross-validation for R² score
cv_r2_scores = cross_val_score(rf_model, X, y, cv=5, scoring='r2', n_jobs=-1)

# Perform 5-fold cross-validation for negative MAE (sklearn returns negative values)
cv_mae_scores = -cross_val_score(rf_model, X, y, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)

# Perform 5-fold cross-validation for negative RMSE
cv_rmse_scores = np.sqrt(-cross_val_score(rf_model, X, y, cv=5, scoring='neg_mean_squared_error', n_jobs=-1))

print("\nCross-Validation Results (5-Fold):")
print("-" * 50)
print(f"R² Score:   {cv_r2_scores.mean():.4f} (± {cv_r2_scores.std():.4f})")
print(f"MAE:        ${cv_mae_scores.mean():,.2f} (± ${cv_mae_scores.std():,.2f})")
print(f"RMSE:       ${cv_rmse_scores.mean():,.2f} (± ${cv_rmse_scores.std():,.2f})")
print("-" * 50)

print("\nCross-Validation Interpretation:")
print(f"  - The model consistently explains {cv_r2_scores.mean()*100:.2f}% of variance across folds")
print(f"  - Low standard deviation ({cv_r2_scores.std():.4f}) indicates stable performance")
print(f"  - Model is {'reliable and not overfitting' if cv_r2_scores.std() < 0.05 else 'reasonably stable'}")

# Display individual fold scores
print("\nDetailed Scores per Fold:")
print("-" * 50)
for i in range(5):
    print(f"Fold {i+1}: R²={cv_r2_scores[i]:.4f}, MAE=${cv_mae_scores[i]:,.2f}, RMSE=${cv_rmse_scores[i]:,.2f}")

# ==================== 7. Feature Importance Visualization ====================
print("\n" + "=" * 70)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

# Extract feature importances
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance Ranking:")
print(feature_importance.to_string(index=False))

# Create visualization
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='skyblue', edgecolor='navy')
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.ylabel('Features', fontsize=12, fontweight='bold')
plt.title('Feature Importance in Random Forest Model\nfor House Price Prediction',
          fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()  # Highest importance at the top
plt.grid(axis='x', alpha=0.3, linestyle='--')
plt.tight_layout()

print("\nDisplaying feature importance plot...")
plt.show()

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)
