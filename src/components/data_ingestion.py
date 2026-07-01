# Import necessary libraries
import os
import sys
from src.exception import CustomException
from src.logger import logging
from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split
from src.components.model_trainer import ModelTrainerConfig, ModelTrainer
# Import the DataTransformation class 
# Note: Ensure the class name matches ('DataTRansformation' or 'DataTransformation')
from src.components.data_transformation import DataTRansformation
from src.components.data_transformation import DataTRansformationConfig # Or DataTransformationConfig

# --- Configuration for Data Ingestion ---
@dataclass # A decorator to create a simple class for holding data/paths
class DataIngestionConfig:
    # Define default file paths for saving data artifacts
    train_data_path: str = os.path.join('artifacts', 'train.csv') # Path for training data CSV
    test_data_path: str = os.path.join('artifacts', 'test.csv')   # Path for testing data CSV
    raw_data_path: str = os.path.join('artifacts', 'data.csv')    # Path for the raw, unprocessed data CSV

# --- Data Ingestion Class ---
class DataIngestion:
    def __init__(self):
        # Create an instance of the configuration when the class is initialized
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        # Main method to perform data ingestion steps
        logging.info("Entered the data ingestion method or component")
        try:
            # Read the original dataset from its source file
            # Note: Ensure the path 'notbook\stud.csv' is correct
            df = pd.read_csv('notbook\stud.csv')
            logging.info('Read the dataset as dataframe')

            # Create the 'artifacts' directory if it doesn't exist
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            # Save a copy of the raw, unprocessed data
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Train test split initiated")
            # Split the dataframe into training (80%) and testing (20%) sets
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            # Save the training set to its CSV file
            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            # Save the testing set to its CSV file
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info("Ingestion of the data is completed")

            # Return the paths to the newly created train and test files
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
        except Exception as e:
            # If an error occurs, raise a custom exception
            raise CustomException(e, sys)

# --- Main execution block (runs only when the script is executed directly) ---
if __name__ == "__main__":
    # Create an instance of DataIngestion
    data_ingestion = DataIngestion()
    # Run the ingestion process and get the paths for train/test files
    train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

    # Create an instance of DataTransformation
    # Note: Ensure the class name 'DataTRansformation' matches the actual class definition
    data_transformation = DataTRansformation()
    # Run the data transformation process using the generated train/test file paths
    # The returned processed arrays are not captured here, but the preprocessor object is saved.
    data_transformation.initiate_data_transformation(train_data_path, test_data_path)
    train_arr,test_arr,preprocessor_file_path=data_transformation.initiate_data_transformation(train_data_path, test_data_path)
    modeltrainer=ModelTrainer()
    print(modeltrainer.initiate_model_trainer(train_arr,test_arr,None))