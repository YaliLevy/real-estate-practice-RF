# House Price Prediction using Random Forest

A machine learning project that predicts house prices using Random Forest Regressor algorithm. This model analyzes various housing features to estimate property values with high accuracy.

## Project Overview

This project implements a complete end-to-end machine learning pipeline for predicting residential property prices. Using a Random Forest Regressor, the model learns patterns from historical housing data to make accurate price predictions based on property characteristics.

## Features

- **Data Preprocessing**: Automatic handling of missing values using median imputation
- **Feature Engineering**: Creates 6 additional features to enhance model performance
- **Machine Learning Model**: Random Forest Regressor with optimized default parameters
- **Cross-Validation**: 5-Fold CV for reliable performance estimation and overfitting detection
- **Comprehensive Evaluation**: Multiple performance metrics (MAE, RMSE, R²)
- **Feature Analysis**: Visual representation of which factors most influence house prices
- **Clean Code**: Well-documented and structured for easy understanding and modification

## Dataset

The dataset (`Project housing data .csv`) contains housing information with the following features:

| Feature | Description |
|---------|-------------|
| `price` | Target variable - House sale price |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `sqft_living` | Living area square footage |
| `sqft_lot` | Lot size square footage |
| `floors` | Number of floors |
| `waterfront` | Waterfront property (0/1) |
| `view` | Quality of view rating |
| `condition` | Property condition rating |
| `sqft_above` | Square footage above ground |
| `sqft_basement` | Basement square footage |
| `yr_built` | Year the house was built |

### Engineered Features

The model automatically creates 6 additional features to improve prediction accuracy:

| Feature | Description |
|---------|-------------|
| `house_age` | Age of the house (current year - year built) |
| `total_rooms` | Total rooms (bedrooms + bathrooms) |
| `living_to_lot_ratio` | Ratio of living space to lot size |
| `basement_ratio` | Proportion of basement to total living space |
| `above_ground_ratio` | Proportion of above-ground space |
| `room_size_avg` | Average room size (living space / total rooms) |

These engineered features help the model understand relationships and patterns that aren't directly visible in the raw data.

## Installation

### Prerequisites

Make sure you have Python 3.7 or higher installed on your system.

### Required Libraries

Install the required dependencies using pip:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Or create a `requirements.txt` file with:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
```

Then install:

```bash
pip install -r requirements.txt
```

## Usage

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd "real estate practice RF"
   ```

2. **Ensure the dataset is in the project directory**:
   - File name: `Project housing data .csv`
   - Should be in the same folder as `rfhousingdata.py`

3. **Run the model**:
   ```bash
   python rfhousingdata.py
   ```

## Output

The script provides:

### Console Output
- Dataset summary (shape, preview, data types)
- Missing value analysis
- **Feature Engineering**: List of 6 newly created features with descriptions
- Train/test split information (80/20)
- Performance metrics on test set:
  - **MAE (Mean Absolute Error)**: Average prediction error in dollars
  - **RMSE (Root Mean Squared Error)**: Standard deviation of prediction errors
  - **R² Score**: Proportion of variance explained (0-1, higher is better)
- Sample predictions comparison
- **Cross-Validation Results**: 5-Fold CV scores with mean and standard deviation
  - Detailed per-fold performance breakdown
  - Model stability analysis
- Feature importance ranking (17 features: 11 original + 6 engineered)

### Visualization
- Interactive bar chart showing feature importance
- Helps identify which property characteristics most impact price

## Model Details

- **Algorithm**: Random Forest Regressor
- **Parameters**: scikit-learn defaults (n_estimators=100, max_depth=None)
- **Total Features**: 17 (11 original + 6 engineered)
- **Feature Engineering**: Automatic creation of derived features
- **Training Split**: 80% training, 20% testing
- **Cross-Validation**: 5-Fold CV for robust evaluation
- **Random State**: 42 (for reproducibility)
- **Missing Values Strategy**: Median imputation

## Project Structure

```
real estate practice RF/
│
├── rfhousingdata.py           # Main Python script
├── Project housing data .csv  # Dataset
└── README.md                  # This file
```

## How It Works

1. **Data Loading**: Reads the CSV file and performs initial exploration
2. **Preprocessing**: Checks and handles missing values if present
3. **Feature Engineering**: Creates 6 new features from existing data
   - house_age, total_rooms, living_to_lot_ratio, basement_ratio, above_ground_ratio, room_size_avg
4. **Feature Preparation**: Separates independent variables (X) from target (y)
5. **Data Splitting**: Divides data into training and testing sets
6. **Model Training**: Trains Random Forest model on training data
7. **Prediction**: Generates predictions on unseen test data
8. **Evaluation**: Calculates performance metrics on test set
9. **Cross-Validation**: Performs 5-Fold CV for robust performance assessment
10. **Analysis**: Ranks all 17 features by importance and visualizes results

## Performance Metrics Explained

- **MAE (Mean Absolute Error)**:
  - Average absolute difference between predicted and actual prices
  - Lower is better
  - Expressed in dollars

- **RMSE (Root Mean Squared Error)**:
  - Square root of average squared errors
  - Penalizes larger errors more heavily
  - Lower is better

- **R² Score**:
  - Percentage of variance in prices explained by the model
  - Ranges from 0 to 1 (1 = perfect predictions)
  - Higher is better

## Future Enhancements

Potential improvements for this project:

- [ ] Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- [x] Cross-validation for more robust evaluation ✅ **Implemented**
- [x] Feature engineering (house age, room ratios, etc.) ✅ **Implemented**
- [ ] Comparison with other algorithms (XGBoost, Gradient Boosting, Linear Regression)
- [ ] Feature selection to identify most impactful features
- [ ] Web interface for interactive predictions
- [ ] Model persistence (save/load trained model)
- [ ] Outlier detection and handling

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## License

This project is open source and available under the MIT License.

## Author

Data Science Project - Random Forest Implementation

## Acknowledgments

- Dataset provided for educational purposes
- Built using scikit-learn machine learning library
- Visualization powered by matplotlib

---

**Note**: This project is designed for educational and portfolio purposes to demonstrate machine learning skills in regression tasks.
