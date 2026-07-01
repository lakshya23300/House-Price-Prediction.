import logging
import os
from datetime import datetime

# 1. Create a unique log file name with a timestamp
LOG_FILE_NAME = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

# 2. Define the path for the "logs" directory
logs_directory = os.path.join(os.getcwd(), "logs")

# 3. Create the "logs" directory if it doesn't exist
os.makedirs(logs_directory, exist_ok=True)

# 4. Create the full path to the log file
LOG_FILE_PATH = os.path.join(logs_directory, LOG_FILE_NAME)

# 5. Configure the logging
logging.basicConfig(
    filename=LOG_FILE_PATH,
    format="[ %(asctime)s ] %(lineno)d %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

# Example of how to use it
if __name__ == "__main__":
    logging.info("Logging has started.")
    try:
        result = 1 / 0
    except Exception as e:
        logging.error("An error occurred!", exc_info=True)