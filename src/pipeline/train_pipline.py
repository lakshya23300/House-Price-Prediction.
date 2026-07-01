
import sys
import os

from src.exception import CustomException
from src.logger import logging

# Import the component classes
from src.components.data_ingestion import DataIngestion
# Use the correct class name as defined in your file (DataTRansformation or DataTRansformation)
from src.components.data_transformation import DataTRansformation 
from src.components.model_trainer import ModelTrainer

# --- Main execution block ---
# This code runs only when the script is executed directly (e.g., python train_pipeline.py)
if __name__ == "__main__":
    logging.info("========================================")
    logging.info("Starting the Training Pipeline...")
    logging.info("========================================")
    
    try:
        # === Step 1: Data Ingestion ===
        logging.info(">>> Step 1: Data Ingestion Started <<<")
        # Create an instance of the DataIngestion class
        data_ingestion = DataIngestion()
        # Run the ingestion process (read raw data, split, save train/test CSVs)
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
        logging.info(f"Data Ingestion completed. Files saved:")
        logging.info(f"  Train data: {train_data_path}")
        logging.info(f"  Test data:  {test_data_path}")
        logging.info(">>> Step 1: Data Ingestion Finished <<<")
        logging.info("-" * 40)

        # === Step 2: Data Transformation ===
        logging.info(">>> Step 2: Data Transformation Started <<<")
        # Create an instance of the DataTRansformation class
        data_transformation = DataTRansformation() # Use the correct class name
        # Run the transformation process (preprocess data, save preprocessor object)
        # Capture all three returned values
        train_arr, test_arr, preprocessor_file_path = data_transformation.initiate_data_transformation(
            train_data_path, test_data_path
        )
        logging.info("Data Transformation completed.")
        logging.info(f"  Preprocessor object saved to: {preprocessor_file_path}")
        logging.info(f"  Processed train_arr shape: {train_arr.shape}")
        logging.info(f"  Processed test_arr shape:  {test_arr.shape}")
        logging.info(">>> Step 2: Data Transformation Finished <<<")
        logging.info("-" * 40)

        # === Step 3: Model Training ===
        logging.info(">>> Step 3: Model Training Started <<<")
        # Create an instance of the ModelTrainer class
        model_trainer = ModelTrainer()
        # Run the model training process (train models, evaluate, find best, save best model)
        # Pass the processed NumPy arrays to the trainer
        best_model_name, best_r2_score = model_trainer.initiate_model_trainer(train_array=train_arr,test_array=test_arr,preprocessor_path=None)
        logging.info("Model Training completed.")
        logging.info(f"  Best model found: {best_model_name}")
        logging.info(f"  Best model R2 score on test set: {best_r2_score}")
        logging.info(">>> Step 3: Model Training Finished <<<")
        logging.info("-" * 40)

        logging.info("========================================")
        logging.info("Training Pipeline Completed Successfully.")
        logging.info("========================================")

    # --- Error Handling ---
    except Exception as e:
        # Log the error if any step fails
        logging.error("Exception occurred during the training pipeline", exc_info=True)
        # Raise your custom exception for detailed error reporting
        raise CustomException(e, sys)