# this script implements an ElasticNet regression model for time series forecasting of quarterly GDP.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.ar_model import AutoReg
import warnings
import os

#get the script directory
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

#################################### DEFINE FUNCTIONS ##################################


# HYPERPARAMETER SEARCH FUNCTION

def hyperparameter_search(X_train_scaled, y_train, alphas=None, l1_ratios=None, n_splits=5, 
                         max_iter=20000, tol=0.001, random_state=42, verbose=True):
    if alphas is None:
        alphas = np.logspace(-1, 3, 50)
    if l1_ratios is None:
        l1_ratios = [0.0,0.3, 0.7, 0.99, 1.0]
    
    if verbose:
        print("\nRunning optimized hyperparameter search...")
    
    # Use TimeSeriesSplit for cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    # Suppress convergence warnings during grid search
    warnings.filterwarnings('ignore', category=UserWarning)
    
    best_rmse = float('inf')
    best_params = {}
    
    if verbose:
        print("Testing parameter combinations...")
    
    total_combos = len(alphas) * len(l1_ratios)
    tested = 0
    
    for alpha in alphas:
        for l1_ratio in l1_ratios:
            tested += 1
            if verbose and tested % 20 == 0:
                print(f"  Progress: {tested}/{total_combos} combinations tested...")
            
            rmse_scores = []
            
            for train_idx, val_idx in tscv.split(X_train_scaled):
                X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                
                # Create model for each fold
                if l1_ratio == 1.0:
                    model = Lasso(alpha=alpha, max_iter=max_iter, tol=tol,
                                random_state=random_state, selection='random', fit_intercept=True)
                else:
                    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio,
                                     max_iter=max_iter, tol=tol,
                                     random_state=random_state, selection='random', fit_intercept=True)
                
                model.fit(X_tr, y_tr)
                
                # Use RMSE for evaluation
                y_pred = model.predict(X_val)
                mse = mean_squared_error(y_val, y_pred)
                rmse = np.sqrt(mse)
                rmse_scores.append(rmse)
            
            avg_rmse = np.mean(rmse_scores)
            
            # Update best parameters if RMSE is lower (better)
            if avg_rmse < best_rmse:
                best_rmse = avg_rmse
                best_params = {'alpha': alpha, 'l1_ratio': l1_ratio, 'best_rmse': best_rmse}
                if verbose:
                    print(f"  ✓ New best! RMSE={avg_rmse:.4f}, alpha={alpha:.6f}, l1_ratio={l1_ratio:.2f}")
    
    # Print the results of hyperparameter search
    if verbose:
        print(f"\n✓ Hyperparameter search complete!")
        print(f"\nBest Parameters:")
        print(f"  Alpha: {best_params['alpha']:.6f}")
        print(f"  L1 Ratio: {best_params['l1_ratio']:.4f}")
        print(f"  CV RMSE: {best_params['best_rmse']:.4f}")
    
    return best_params


# TRAIN FINAL MODEL FUNCTION
def train_final_model(X_train_scaled, y_train, best_params, max_iter=20000, tol=0.001, random_state=42, verbose=True):
    if verbose:
        print("\nTraining final model on full training set...")
    
    # Select model type based on l1_ratio
    if best_params['l1_ratio'] == 1.0:
        model = Lasso(
            alpha=best_params['alpha'],
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            selection='random',
            fit_intercept=True
        )
    else:
        if verbose:
            print(f"\nUsing ElasticNet with l1_ratio={best_params['l1_ratio']} and alpha={best_params['alpha']}")
        model = ElasticNet(
            alpha=best_params['alpha'],
            l1_ratio=best_params['l1_ratio'],
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            selection='random',
            fit_intercept=True
        )
    
    # Fit the model
    model.fit(X_train_scaled, y_train)
    
    return model


# FEATURE ANALYSIS AND EXPORT FUNCTION

def analyze_feature_importance(model, feature_names, output_dir, outputname, n_features=None, top_n=5, verbose=True):
    if n_features is None:
        n_features = len(feature_names)
    
    # Feature selection analysis
    n_features_used = np.sum(model.coef_ != 0)
    
    if verbose:
        print(f"  Features selected: {n_features_used} out of {n_features}")
        print(f"  Sparsity: {(1 - n_features_used/n_features)*100:.1f}%")
    
    # Export feature importance
    feature_importance = None
    if n_features_used > 0:
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': model.coef_,
            'abs_coefficient': np.abs(model.coef_)
        }).sort_values('abs_coefficient', ascending=False)
        
        # Save features
        feature_path = os.path.join(output_dir, f'elasticnet_feature_importance_{outputname}.csv')
        feature_importance.to_csv(feature_path, index=False)
        
        if verbose:
            top_features = feature_importance[feature_importance['coefficient'] != 0].head(30)
            print(f"\n  Top {top_n} Most Important Features:")
            for idx, row in top_features.head(top_n).iterrows():
                print(f"    • {row['feature']}: {row['coefficient']:.4f}")
            print(f"  Full feature list saved to: {feature_path}")
    
    return feature_importance


# DATA LOADING AND PREPROCESSING FUNCTION

def load_and_preprocess_data(data_dir,X_csv_names, y_csv_name, verbose=True):
    # Load data
    x_path = os.path.join(data_dir, X_csv_names)
    X = pd.read_csv(x_path)
    y = pd.read_csv(os.path.join(data_dir, y_csv_name))
    
    # Remove rows with any NaN value
    indexes_to_remove = X[X.isna().any(axis=1)].index.tolist()
    
    if verbose:
        print(f"Indexes with NaN values: {indexes_to_remove}")
        print(f"Number of rows to remove: {len(indexes_to_remove)}")
    
    X = X.drop(indexes_to_remove)
    y = y.drop(indexes_to_remove)
    
    # Reset the indexes
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    return X, y


# TIME SERIES SPLIT FUNCTION

def split_time_series_data(X, y, split_year=2023, target_col=2, verbose=True):
    # Find the index of the first row with split_year
    split_index = y[y['Year'] == split_year].index[0]
    
    # Split the data into train and test
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index, target_col]
    y_test = y.iloc[split_index:, target_col]
    
    if verbose:
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_test shape: {y_test.shape}")
        
        print("="*60)
        print("TIME SERIES ELASTICNET MODEL")
        print("="*60)
        
        print("\nData Info:")
        print(f"Training period: {len(y_train)} quarters")
        print(f"Test period: {len(y_test)} quarters")
        print(f"Features: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test


# DATA SCALING FUNCTION

def scale_features(X_train, X_test, verbose=True):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if verbose:
        print("\n✓ Features scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, scaler


# VISUALIZATION FUNCTIONS

def plot_coefficient_distributions(model, output_dir, outputname, verbose=True):
    # Create subdirectories if they don't exist
    coef_dist_dir = os.path.join(output_dir, 'coefficient_distribution')
    abs_coef_dist_dir = os.path.join(output_dir, 'absolute_coefficient_distribution')
    os.makedirs(coef_dist_dir, exist_ok=True)
    os.makedirs(abs_coef_dist_dir, exist_ok=True)
    
    # Plot distribution of coefficients
    plt.figure(figsize=(10, 6))
    plt.hist(model.coef_, bins=50, color='skyblue', edgecolor='black')
    plt.title("Distribution of Coefficients")
    plt.xlabel("Coefficient Value")
    plt.ylabel("Frequency")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(coef_dist_dir, f'{outputname}.png'))
    plt.close()
    
    # Plot distribution of absolute coefficients
    plt.figure(figsize=(10, 6))
    plt.hist(np.abs(model.coef_), bins=50, color='salmon', edgecolor='black')
    plt.title("Distribution of Absolute Coefficients")
    plt.xlabel("Coefficient Value")
    plt.ylabel("Frequency")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(os.path.join(abs_coef_dist_dir, f'{outputname}.png'))
    plt.close()
    
    if verbose:
        print("\n✓ Coefficient distribution plots have been saved.")


def plot_top_features(feature_importance, output_dir, outputname, top_n=20, verbose=True):

    top_features = feature_importance.head(top_n)
    plt.figure(figsize=(12, 8))
    plt.barh(top_features['feature'][::-1], top_features['abs_coefficient'][::-1], color='teal')
    plt.xlabel("Absolute Coefficient Value")
    plt.title(f"Top {top_n} Most Important Features")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'top_{top_n}_features_{outputname}.png'))
    plt.close()
    
    if verbose:
        print(f"✓ Top {top_n} features plot has been saved.")


# PREDICTION AND METRICS EXPORT FUNCTION

def save_predictions_and_metrics(model, X_train_scaled, X_test_scaled, y_train, y_test, output_dir, outputname, verbose=True):

    # Make predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    
    # Calculate comprehensive metrics
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mape = mean_absolute_percentage_error(y_test, y_test_pred)
    
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    train_mape = mean_absolute_percentage_error(y_train, y_train_pred)
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred_elastic_net': y_test_pred
    })
    
    # Save predictions
    predictions_df.to_csv(os.path.join(output_dir, f'predictions_{outputname}.csv'), index=False)
    
        
    # Save metrics to a text file
    metrics_path = os.path.join(output_dir, f'model_metrics_{outputname}.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"{'='*60}\n")
        f.write(f"ElasticNet Model Metrics - {outputname.upper()}\n")
        f.write(f"{'='*60}\n\n")
        
        f.write("TRAINING SET METRICS:\n")
        f.write(f"  MSE (Mean Squared Error):  {train_mse:.4f}\n")
        f.write(f"  RMSE (Root Mean Squared Error): {train_rmse:.4f}\n")
        f.write(f"  MAE (Mean Absolute Error): {train_mae:.4f}\n")
        f.write(f"  MAPE (Mean Absolute Percentage Error): {train_mape:.4f}%\n")
        f.write(f"  R² Score: {train_r2:.4f}\n")
        
        f.write("\nTEST SET METRICS:\n")
        f.write(f"  MSE (Mean Squared Error):  {test_mse:.4f}\n")
        f.write(f"  RMSE (Root Mean Squared Error): {test_rmse:.4f}\n")
        f.write(f"  MAE (Mean Absolute Error): {test_mae:.4f}\n")
        f.write(f"  MAPE (Mean Absolute Percentage Error): {test_mape:.4f}%\n")
        f.write(f"  R² Score: {test_r2:.4f}\n")
    
    if verbose:
        print("\n✓ Predictions and residuals have been saved to CSV files.")
        print(f"\nTest Set Performance Metrics:")
        print(f"  RMSE: {test_rmse:.4f}")
        print(f"  MAE:  {test_mae:.4f}")
        print(f"  R²:   {test_r2:.4f}")
        print(f"  MAPE: {test_mape:.4f}%")
        print(f"\n✓ Detailed metrics saved to: {metrics_path}")
    
    return y_train_pred, y_test_pred

################################ END OF FUNCTION DEFINITIONS ################################


# ============================================
# DATA LOADING AND PREPARATION
# ============================================

# Load and preprocess data with unadjusted gdp
X, y = load_and_preprocess_data(os.path.join(script_dir, 'data'), 'X_variables_raw.csv', 'gdp_quarterly_raw.csv')

# Split into train and test sets
X_train, X_test, y_train, y_test = split_time_series_data(X, y, split_year=2023)

# Scale features

X_train_scaled, X_test_scaled, scaler_X = scale_features(X_train, X_test)

#print the header of X_train
print("\nX_train head:")
print(X_train.head())

# Run hyperparameter search
best_params = hyperparameter_search(X_train_scaled, y_train)


# ============================================
#Best Parameters:
 # Alpha: 9.102982
  #L1 Ratio: 1
  #CV RMSE: 39443.4513

#save the best parameters to a text file
with open(os.path.join(script_dir, 'results','best_params_elastic_net.txt'), 'w') as f:
    f.write(f"Best Parameters:\n")
    f.write(f"Alpha: {best_params['alpha']:.6f}\n")
    f.write(f"L1 Ratio: {best_params['l1_ratio']:.4f}\n")
    f.write(f"CV RMSE: {best_params['best_rmse']:.4f}\n")


# Train the final model
final_model = train_final_model(X_train_scaled, y_train, best_params)

# Check if converged
if hasattr(final_model, 'n_iter_'):
    print(f"  Converged in {final_model.n_iter_} iterations")
else:
    print("  Model training complete")

# Analyze feature importance
feature_importance = analyze_feature_importance(
    model=final_model,
    feature_names=X_train.columns,
    output_dir=os.path.join(script_dir, 'results'),
    n_features=X_train.shape[1],
    top_n=5,
    outputname='unadjusted'
)

# Create visualizations
plots_dir = os.path.join(script_dir, 'results', 'plots')
plot_coefficient_distributions(final_model, plots_dir, 'unadjusted')

if feature_importance is not None:
    plot_top_features(feature_importance, plots_dir, 'unadjusted', top_n=20)

# Save predictions and metrics
y_train_pred, y_test_pred = save_predictions_and_metrics(
    model=final_model,
    X_train_scaled=X_train_scaled,
    X_test_scaled=X_test_scaled,
    y_train=y_train,
    y_test=y_test,
    output_dir=os.path.join(script_dir, 'results'),
    outputname='unadjusted'
)
"""
# Now do it for adjusted gdp
# Load and preprocess data with adjusted gdp
X, y = load_and_preprocess_data(os.path.join(script_dir, 'data'), 'X_variables_adjusted_raw.csv', 'gdp_quarterly_adjusted_raw.csv')

# Split into train and test sets
X_train, X_test, y_train, y_test = split_time_series_data(X, y, split_year=2023)

# Scale features
X_train_scaled, X_test_scaled, scaler_X = scale_features(X_train, X_test)

# Run hyperparameter search
best_params = hyperparameter_search(X_train_scaled, y_train)

# Save the best parameters to a text file
with open(os.path.join(script_dir, 'results', 'best_params_elastic_net_adjusted.txt'), 'w') as f:
    f.write(f"Best Parameters:\n")
    f.write(f"Alpha: {best_params['alpha']:.6f}\n")
    f.write(f"L1 Ratio: {best_params['l1_ratio']:.4f}\n")
    f.write(f"CV RMSE: {best_params['best_rmse']:.4f}\n")

# Train the final model
final_model = train_final_model(X_train_scaled, y_train, best_params)

# Check if converged
if hasattr(final_model, 'n_iter_'):
    print(f"  Converged in {final_model.n_iter_} iterations")
else:
    print("  Model training complete")

# Analyze feature importance
feature_importance = analyze_feature_importance(
    model=final_model,
    feature_names=X_train.columns,
    output_dir=os.path.join(script_dir, 'results'),
    n_features=X_train.shape[1],
    top_n=5,
    outputname='adjusted'
)

# Create visualizations
plots_dir = os.path.join(script_dir, 'results', 'plots')
plot_coefficient_distributions(final_model, plots_dir, 'adjusted')

if feature_importance is not None:
    plot_top_features(feature_importance, plots_dir, 'adjusted', top_n=20)

# Save predictions and metrics
y_train_pred, y_test_pred = save_predictions_and_metrics(
    model=final_model,
    X_train_scaled=X_train_scaled,
    X_test_scaled=X_test_scaled,
    y_train=y_train,
    y_test=y_test,
    output_dir=os.path.join(script_dir, 'results'),
    outputname='adjusted'
)
"""
print("\n✓ Model training and evaluation complete!")

# Train the model on all data and predict the gdp of upcomming quarter
final_model_all = train_final_model(
    X_train_scaled=np.vstack((X_train_scaled, X_test_scaled)),
    y_train=pd.concat([y_train, y_test]),
    best_params=best_params
)
# get the coefficient of the final model
final_coefficients = final_model_all.coef_
"""
print("\nFinal model coefficients:")
for feature, coef in zip(X_train.columns, final_coefficients):
    print(f"  {feature}: {coef:.6f}")
"""
## IN HERE WE CAN USE THE LATEST X TO PREDICT THE NEXT GDP VALUE ##
"""
#load the data 
X, y = load_and_preprocess_data(os.path.join(script_dir, 'data'), 'X_variables_raw.csv', 'gdp_quarterly_raw.csv')

#

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run hyperparameter search
best_params_all = hyperparameter_search(X_scaled, y)
# Train the final model
final_model_all = train_final_model(
    X_train_scaled=X_scaled,
    y_train=y,
    best_params=best_params_all
)

# Get the latest X to predict the next GDP value
X_latest = pd.read_csv(os.path.join(script_dir, 'data', 'last_row_for_prediction.csv'))

# Remove all Month/year columns (they're not used in the model)
X_latest = X_latest.loc[:, ~X_latest.columns.str.contains('Month/year', na=False)]

# Scale the latest data
X_latest_scaled = scaler.transform(X_latest)

# Make prediction on the latest data
next_gdp_pred = final_model_all.predict(X_latest_scaled)
pred_value = float(next_gdp_pred[0]) if hasattr(next_gdp_pred, '__len__') else float(next_gdp_pred)
print(f"\n✓ Predicted GDP for the next quarter: {pred_value:.2f}")

# Save the predicted GDP to a text file
with open(os.path.join(script_dir, 'results', 'predicted_next_quarter_gdp.txt'), 'w') as f:
    f.write(f"Predicted GDP for the next quarter: {pred_value:.2f}\n")
"""