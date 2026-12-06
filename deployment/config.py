import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# Retrieve required configuration
def get_required(name):
    value = os.getenv(name)

    if not value or not value.strip():
        raise ValueError(f"Missing required configuration: {name}")

    return value


# AWS RDS configuration
def get_rds_config():
    port = int(get_required("RDS_PORT"))

    if not 1 <= port <= 65535:
        raise ValueError("Invalid RDS_PORT")

    return {
        "host": get_required("RDS_HOST"),
        "port": port,
        "user": get_required("RDS_USER"),
        "password": get_required("RDS_PASSWORD"),
        "database": get_required("RDS_DATABASE"),
        "ca": get_required("RDS_CA")
    }


# MLflow configuration
def get_mlflow_config():
    timeout = int(get_required("MLFLOW_HTTP_REQUEST_TIMEOUT"))

    if timeout <= 0:
        raise ValueError("MLflow timeout must be positive")

    return {
        "tracking_uri": get_required("MLFLOW_TRACKING_URI"),
        "experiment_name": get_required("MLFLOW_EXPERIMENT_NAME"),
        "timeout": timeout
    }


# Model configuration
def get_model_config():
    random_state = int(get_required("MODEL_RANDOM_STATE"))
    test_size = float(get_required("MODEL_TEST_SIZE"))

    if not 0 < test_size < 0.5:
        raise ValueError("MODEL_TEST_SIZE must be between 0 and 0.5")

    if not 0 <= random_state <= 4294967295:
        raise ValueError("Invalid MODEL_RANDOM_STATE")

    return {
        "random_state": random_state,
        "test_size": test_size
    }


# ETL configuration
def get_etl_config():
    item_median = int(get_required("ITEM_COUNT_MEDIAN"))

    if item_median <= 0:
        raise ValueError("ITEM_COUNT_MEDIAN must be positive")

    return {
        "item_count_median": item_median,
        "report_dir": get_required("ETL_REPORT_DIR")
    }