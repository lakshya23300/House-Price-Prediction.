# Import necessary libraries
import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.compose import ColumnTransformer # Tool to apply different pipelines to different columns
from sklearn.impute import SimpleImputer      # Tool for handling missing values
from sklearn.pipeline import Pipeline         # Tool to chain processing steps
from sklearn.preprocessing import OneHotEncoder, StandardScaler # Tools for encoding and scaling

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object # Utility function to save Python objects (like the preprocessor)

# --- Configuration for Data Transformation ---
# Note: Typo in class name 'DataTRansformationConfig' below
@dataclass
class DataTRansformationConfig:
    # Define the file path for saving the preprocessor object
    preprocessor_obj_file_path = os.path.join('artifacts', 'preprocessor.pkl')

# --- Data Transformation Class ---
# Note: Typo in class name 'DataTRansformation' below
class DataTRansformation:
    def __init__(self):
        # Create an instance of the configuration when the class is initialized
        self.data_transformation_config = DataTRansformationConfig()

    def get_data_transformer_object(self):
        '''
        This function defines and returns the scikit-learn ColumnTransformer object
        which bundles all preprocessing steps (imputation, scaling, encoding).
        '''
        try:
            # Define numerical and categorical column names
            numerical_features = ["writing_score", "reading_score"]
            categorical_columns = [
                "gender", "race_ethnicity", "parental_level_of_education",
                "lunch", "test_preparation_course"
            ]

            # --- Create Pipeline for Numerical Features ---
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")), # Step 1: Fill missing values with the median
                    ("scaler", StandardScaler())                  # Step 2: Scale data to zero mean, unit variance
                ]
            )

            # --- Create Pipeline for Categorical Features ---
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")), # Step 1: Fill missing values with the mode
                    ("one_hot_encoder", OneHotEncoder()),                 # Step 2: Convert categories to binary columns
                    ("scaler", StandardScaler(with_mean=False))          # Step 3: Scale the binary columns (optional, without centering)
                ]
            )

            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_features}")

            # --- Combine Pipelines using ColumnTransformer ---
            preprocessor = ColumnTransformer(
                # List of transformers: (name, pipeline_object, columns_to_apply_to)
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_features),     # Apply num_pipeline to numerical_features
                    ("cat_pipelines", cat_pipeline, categorical_columns)    # Apply cat_pipeline to categorical_columns
                ]
            )

            # Return the configured ColumnTransformer object
            return preprocessor

        except Exception as e:
            # If an error occurs, raise a custom exception
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        '''
        This function reads train/test data, applies the preprocessing steps,
        saves the preprocessor object, and returns the transformed data arrays.
        '''
        try:
            # Read the raw train and test CSV files
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Read train and test data completed")

            logging.info("Obtaining preprocessing object")
            # Get the configured ColumnTransformer from the method above
            preprocessing_obj = self.get_data_transformer_object()

            # Define the target column name
            target_column_name = "math_score"
            # Define numerical columns (redundant, already defined above but good for clarity here)
            numerical_columns = ['writing_score', 'reading_score']

            # --- Separate features (X) and target (y) for Training Data ---
            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1) # X_train
            target_feature_train_df = train_df[target_column_name]                      # y_train

            # --- Separate features (X) and target (y) for Test Data ---
            input_feature_test_df = test_df.drop(columns=[target_column_name], axis=1)   # X_test
            target_feature_test_df = test_df[target_column_name]                        # y_test

            logging.info("Applying preprocessing object on training and testing datasets")
            # --- Apply Preprocessing ---
            # Fit on training features AND transform them into a NumPy array
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            # Transform test features using the SAME fitted preprocessor -> NumPy array
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # --- Combine Processed Features and Target into Arrays ---
            # np.c_ concatenates arrays column-wise
            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info("Saved preprocessing object.")
            # --- Save the Fitted Preprocessor Object ---
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path, # Path from config
                obj=preprocessing_obj                                                  # The fitted ColumnTransformer
            )

            # Return the processed train/test arrays and the preprocessor file path
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
            )
        except Exception as e:
            # If an error occurs, raise a standard Exception (vs. CustomException in get_data_transformer_object)
            raise Exception(e, sys)