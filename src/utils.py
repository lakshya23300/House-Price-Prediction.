# Import necessary libraries
import os
import sys
from src.exception import CustomException
import dill # Used for saving Python objects
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
from src.logger import logging
# --- Function to Save Objects ---
# Saves a given Python object ('obj') to the specified file path ('file_path') using dill.
def save_object(file_path, obj):
    try:
        # Extract the directory path from the full file path
        dir_path = os.path.dirname(file_path)

        # Create the directory if it doesn't already exist (including parent directories)
        os.makedirs(dir_path, exist_ok=True)

        # Open the file in 'write binary' ('wb') mode
        # 'wb' is needed because dill saves objects as binary data
        with open(file_path, "wb") as file_obj:
            # Use dill to serialize the object and write it to the file
            dill.dump(obj, file_obj)

    # If any error occurs during the process
    except Exception as e:
        # Raise the custom exception for better error tracking
        raise CustomException(e, sys)
'''
problem with below function is that it is not doing hyperparameter tuning
so model evaluation is not proper. Hence I will pass params also and do hyperparameter tuning, so I am creating a new function.

'''
def evaluate_model_simple(X_train, y_train, X_test, y_test, models):
    """
    This function evaluates multiple machine learning models on the provided training and testing data.
    
    Parameters:
    X_train: Features for training
    y_train: Target variable for training
    X_test: Features for testing
    y_test: Target variable for testing
    models: A dictionary where keys are model names and values are model instances
    
    Returns:
    A dictionary with model names as keys and their corresponding R2 scores on the test set as values.
    """
    try:
        report = {}
        
        for model_name, model in models.items():
            # Train the model
            # model = LinearRegression(), .........
            model.fit(X_train, y_train)
            
            # Make predictions on the train set
            y_train_pred = model.predict(X_train)
            # Make predictions on the test set
            y_test_pred = model.predict(X_test)
            # Here we predict on both train and test sets to evaluate overfitting, like if r2 score of train is very high and test is low it indicates overfitting.
            # Calculate R2 score
            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test,y_test_pred)
            
            # Store the R2 score in the report dictionary
            report[model_name] = test_model_score
            
        return report
    
    except Exception as e:
        raise CustomException(e, sys)
    
'''
problem with above function is that it is not doing hyperparameter tuning
so model evaluation is not proper. Hence I will pass params also and do hyperparameter tuning, so I am creating a new function.

'''


from sklearn.model_selection import GridSearchCV# For hyperparameter tuning. could use RandomizedSearchCV also.

def evaluate_model(X_train, y_train, X_test, y_test, models, params):
    """
    This function evaluates multiple ML models using GridSearchCV for hyperparameter tuning.
    
    Parameters:
    X_train: Training features
    y_train: Training target
    X_test: Testing features
    y_test: Testing target
    models: Dictionary of model instances {name: model}
    params: Dictionary of hyperparameter grids for each model {name: param_grid}
    
    Returns:
    A dictionary with model names as keys and their corresponding R2 scores 
    on the test set using the best found hyperparameters.
    """
    try:
        report = {}
        
        # Loop through each model name and model object
        for model_name, model in models.items():
            logging.info(f"Starting tuning for model: {model_name}")
            
            # Get the hyperparameter grid for the current model
            # Use an empty dict {} if no parameters are defined for a model (like Linear Regression)
            param_grid = params.get(model_name, {}) 

            # --- Hyperparameter Tuning with GridSearchCV ---
            # Create the GridSearchCV object
            #   estimator: The model to tune
            #   param_grid: The hyperparameters to try
            #   cv: Number of cross-validation folds
            #   scoring: Metric to optimize (e.g., 'r2')
            #   n_jobs: Use multiple CPU cores (-1 means use all)
            gs = GridSearchCV(
                estimator=model, 
                param_grid=param_grid, 
                cv=3, # Use 3-fold cross-validation 
                scoring='r2', 
                n_jobs=-1,# use all cpu cores
                verbose=0# Set to 1 or higher to see progress
            )
            
            # Fit GridSearchCV on the training data
            # This performs the search and finds the best parameters
            gs.fit(X_train, y_train) 
            
            # --- Use the BEST model found by GridSearchCV ---
            # Set the model's parameters to the best ones found during the search
            model.set_params(**gs.best_params_)## this ** is used to unpack the dictionary, 
            ## like dict is {'n_estimators': 100, 'max_depth': 10}, then this will unpack it to n_estimators=100, max_depth=10
            
            # Re-train the model on the ENTIRE training set using the best parameters
            # (GridSearchCV does this internally when refit=True (default), 
            #  but doing it explicitly here can be clearer or useful if refit=False)
            # could also just use gs.predict() directly if refit=True.
            model.fit(X_train, y_train) 
            y_train_pred = model.predict(X_train)
         
            y_test_pred = model.predict(X_test)
            
            train_model_score = r2_score(y_train, y_train_pred)
            test_model_score = r2_score(y_test,y_test_pred)
            
            # Store the test R2 score in the report
            report[model_name] = test_model_score
            logging.info(f"Finished tuning for {model_name}. Best Params: {gs.best_params_}, Test R2: {test_model_score:.4f}")

        return report
    
    except Exception as e:
        raise CustomException(e, sys)
    
def load_object(file_path):
    try:
        with open(file_path,"rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e,sys)