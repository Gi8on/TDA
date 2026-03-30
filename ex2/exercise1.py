import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# TODO: Load the dataset
data = pd.read_csv("regression.csv")

# TODO: Separate features (X) and target variable (y)
# Assuming the last column is the target variable
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# TODO: Split data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# [OPTIONAL] TODO: Standardize the features (important for regularization)
# scaler = ...
# X_train = ...
# X_test = ...

# Lambda values to experiment with
lambda_values = [0.1, 0.5, 1]

# TODO: Train models with different lambda values and calculate RMSE
for lambda_val in lambda_values:
    # Create and train Ridge regression model
    model = Ridge(alpha=lambda_val)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate RMSE
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # Print results
    print(f"Lambda = {lambda_val}:")
    print(f"  Training RMSE: {train_rmse:.4f}")
    print(f"  Testing RMSE: {test_rmse:.4f}")
    print("-" * 40)
