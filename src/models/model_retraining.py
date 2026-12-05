import os
import ssl
import pymysql
from pathlib import Path
from importlib.metadata import version
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4
from collections import deque

import pandas as pd
import numpy as np
import mlflow

from dotenv import load_dotenv
from prefect import flow
from mlflow import MlflowClient

# Machine learning models
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import the models used by all three teammates
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

# MLflow model logging
import mlflow.sklearn

# Load the .env file from the main project folder
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

# Increase MLflow request timeout to 10 minutes
os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "600"

# Configure the number of database retrieval and MLflow logging workers
READ_WORKERS = int(os.getenv("RETRAIN_READ_WORKERS", "3"))
UPLOAD_WORKERS = int(os.getenv("RETRAIN_UPLOAD_WORKERS", "1"))
PARALLEL_READS = READ_WORKERS > 1

# Specify model dependencies to avoid repeated dependency detection
MODEL_REQUIREMENTS = [
    f"{package}=={version(package)}"
    for package in [
        "mlflow",
        "scikit-learn",
        "numpy",
        "pandas",
        "scipy",
        "skops",
        "xgboost",
        "cloudpickle"
    ]
]

# Measure the execution time of each pipeline process
@contextmanager
def timed(name):
    start = time.perf_counter()

    try:
        yield

    finally:
        elapsed = time.perf_counter() - start
        print(f"[TIMING] {name}: {elapsed:.2f}s", flush=True)


# Connect to the AWS RDS database
def connect_to_rds():

    # Get the SSL certificate path from .env
    ca_file = os.getenv("RDS_CA")

    if ca_file:
        ca_file = Path(__file__).resolve().parent.parent / ca_file
        tls = ssl.create_default_context(cafile=str(ca_file))
    else:
        tls = None

    # Connect using the RDS settings
    connection = pymysql.connect(
        host=os.environ["RDS_HOST"],
        port=int(os.getenv("RDS_PORT", "3306")),
        user=os.environ["RDS_USER"],
        database=os.environ["RDS_DATABASE"],
        password=os.getenv("RDS_PASSWORD"),
        ssl=tls,
        autocommit=False,
        charset="utf8mb4"
    )

    return connection


# SQL queries to retrieve historical and new datasets from RDS
QUERIES = {
    "customers": """SELECT
                        country_code,
                        customer_id,
                        mobile_verified,
                        num_orders_last_50days,
                        num_cancelled_orders_last_50days,
                        num_refund_orders_last_50days,
                        total_payment_last_50days,
                        num_associated_customers,
                        first_order_datetime
                        FROM customers;""",

    "orders": """SELECT
                    country_code,
                    order_id,
                    collect_type,
                    payment_method,
                    order_value,
                    num_items_ordered,
                    order_date
                    FROM orders;""",

    "labels": """SELECT
                    country_code,
                    order_id,
                    customer_id,
                    is_fraud
                    FROM labels;"""
}


# Retrieve records from an individual RDS table
def read_table(table_name):

    with timed(f"RDS retrieval: {table_name}"):

        connection = connect_to_rds()

        try:
            with connection.cursor() as cursor:

                cursor.execute(QUERIES[table_name])

                rows = cursor.fetchall()
                columns = [column[0] for column in cursor.description]

                dataframe = pd.DataFrame.from_records(
                    rows, columns=columns)

                print(f"{table_name}: {dataframe.shape}")

                return dataframe

        finally:
            connection.close()


# Retrieve historical and new datasets from RDS
def load_data_from_rds():

    print("Connecting to RDS...")
    print("Loading data from permanent RDS tables...")

    table_names = list(QUERIES)

    # Retrieve the three datasets concurrently using separate connections
    # ETL must complete before retrieval and no concurrent writes should occur
    if PARALLEL_READS:

        with ThreadPoolExecutor(
                max_workers=min(READ_WORKERS, 3)) as executor:

            customers, orders, labels = list(
                executor.map(read_table, table_names))

    else:

        # Retrieve datasets sequentially for runtime comparison
        connection = connect_to_rds()

        try:
            connection.begin()
            datasets = []

            with connection.cursor() as cursor:

                for table_name in table_names:

                    with timed(f"RDS retrieval: {table_name}"):

                        cursor.execute(QUERIES[table_name])

                        dataframe = pd.DataFrame.from_records(
                            cursor.fetchall(),
                            columns=[column[0]
                                     for column in cursor.description])

                        datasets.append(dataframe)

            customers, orders, labels = datasets

        finally:
            connection.close()

    # Display dataset sizes
    print("\nData loaded successfully!")
    print("Customers:", customers.shape)
    print("Orders:", orders.shape)
    print("Labels:", labels.shape)

    return customers, orders, labels


# Merge the three datasets into one
def merge_data(customers, orders, labels):

    # Match fraud labels with their order details
    merged_df = labels.merge(
        orders,
        on=["country_code", "order_id"],
        how="inner",
        validate="one_to_one"
    )

    # Match the orders with their customer details
    merged_df = merged_df.merge(
        customers,
        on=["country_code", "customer_id"],
        how="inner",
        validate="many_to_one"
    )

    # Display the merged dataset size
    print("Successfully merged all three datasets!")
    print("Merged dataset:", merged_df.shape)

    return merged_df


# Prepare the merged data for model training
def engineer_features(df):

    # Check that all required columns are available
    required = [
        "country_code", "order_id", "customer_id", "is_fraud",
        "mobile_verified", "num_orders_last_50days",
        "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days",
        "total_payment_last_50days", "num_associated_customers",
        "first_order_datetime", "collect_type", "payment_method",
        "order_value", "num_items_ordered", "order_date"
    ]

    # Stop if any required columns are missing
    missing_columns = [col for col in required if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Convert date columns into datetime format
    df["order_date"] = pd.to_datetime(
        df["order_date"], errors="coerce")

    df["first_order_datetime"] = pd.to_datetime(
        df["first_order_datetime"], errors="coerce")

    # Convert numeric columns into numeric format
    number_columns = [
        "num_orders_last_50days", "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days", "total_payment_last_50days",
        "num_associated_customers", "order_value", "num_items_ordered"
    ]

    for col in number_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convert fraud labels into numeric values
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")

    # Calculate customer account age when the order was placed
    df["account_age_days"] = (
        df["order_date"].dt.normalize() -
        df["first_order_datetime"].dt.normalize()
    ).dt.days

    # Identify missing and invalid account ages
    df["account_age_missing"] = df["account_age_days"].isna().astype(int)
    df["account_age_invalid"] = (df["account_age_days"] < 0).astype(int)

    # Treat negative account ages as missing values
    df.loc[df["account_age_days"] < 0, "account_age_days"] = np.nan

    # Avoid division by zero for customers with no previous orders
    previous_orders = df["num_orders_last_50days"].where(
        df["num_orders_last_50days"] > 0)

    # Calculate average spending and cancellation/refund rates
    df["avg_historical_order_value"] = (
        df["total_payment_last_50days"] / previous_orders)

    df["cancellation_rate"] = (
        df["num_cancelled_orders_last_50days"] / previous_orders)

    df["refund_request_rate"] = (
        df["num_refund_orders_last_50days"] / previous_orders)

    # Calculate average value per item in the current order
    df["order_value_per_item"] = (
        df["order_value"] / df["num_items_ordered"].where(
            df["num_items_ordered"] > 0))

    # Identify customers with limited order history
    df["limited_order_history"] = (
        df["num_orders_last_50days"] <= 1).astype(int)

    # Extract the month and day of the week from the order date
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.day_of_week

    # Identify whether the order was placed on a weekend
    df["is_weekend"] = df["order_dayofweek"].isin([5, 6]).astype(int)

    # Original features used for model training
    selected_features = [
        "country_code", "mobile_verified", "collect_type", "payment_method",
        "num_orders_last_50days", "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days", "total_payment_last_50days",
        "num_associated_customers", "order_value", "num_items_ordered"
    ]

    # Newly engineered features
    new_features = [
        "account_age_days", "account_age_missing", "account_age_invalid",
        "avg_historical_order_value", "cancellation_rate",
        "refund_request_rate", "order_value_per_item",
        "limited_order_history", "order_month", "order_dayofweek",
        "is_weekend"
    ]

    # Combine the original and newly engineered features
    feature_columns = selected_features + new_features

    # Store the input features used by the model
    X = df[feature_columns].copy()

    # Store the target variable that the model predicts
    y = df["is_fraud"].copy()

    # Standardise mobile verification values
    X["mobile_verified"] = (
        X["mobile_verified"].astype("string").str.strip().str.lower()
        .replace({"1": "Yes", "true": "Yes", "yes": "Yes",
                  "0": "No", "false": "No", "no": "No"})
        .fillna("Unknown"))

    # Return the input features and target variable
    return X, y


# Split data into training, validation and testing sets
def split_data(X, y):

    # Split 60% for training and 40% for validation and testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y)

    # Split the remaining 40% equally into validation and testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        random_state=42, stratify=y_temp)

    return X_train, X_val, X_test, y_train, y_val, y_test


# Create preprocessing pipeline for model training
def create_preprocessor(X, dense=False):

    # Identify numerical and categorical columns
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    # Preprocess numerical features
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Preprocess categorical features
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", sparse_output=not dense))
    ])

    # Combine both preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# Prepare training, validation and testing data
def prepare_training_data(X_train, X_val, dense=False):

    # Create the preprocessor once
    preprocessor = create_preprocessor(X_train, dense=dense)

    # Fit on training data and transform it
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation data using the same fitted preprocessor
    X_val_processed = preprocessor.transform(X_val)

    print("\nPreprocessing completed!")
    print("Training data:", X_train_processed.shape)
    print("Validation data:", X_val_processed.shape)

    return preprocessor, X_train_processed, X_val_processed


# Store all model versions used by our team
models = {
    # Wen Hui: Decision Tree
    "Decision Tree V1": DecisionTreeClassifier(
        random_state=42),

    # Wen Hui: XGBoost
    "XGBoost V1": XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="logloss"),

    # Wen Hui: XGBoost
    "XGBoost V2": XGBClassifier(
        n_estimators=200,
        random_state=42,
        eval_metric="logloss"),

    # Logistic Regression
    "Logistic Regression": LogisticRegression(
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42),

    # Random Forest
    "Random Forest V1": RandomForestClassifier(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1),

    "Random Forest V2": RandomForestClassifier(
        n_estimators=50,
        max_depth=12,
        min_samples_leaf=20,
        class_weight={0: 1, 1: 3},
        random_state=42,
        n_jobs=-1),

    # Decision Tree and Gaussian Naive Bayes
    "Decision Tree V2": DecisionTreeClassifier(
        max_depth=20,
        criterion="entropy",
        splitter="best",
        random_state=42),

    "Gaussian Naive Bayes": GaussianNB(var_smoothing=1e-9)
}


# Calculate model evaluation metrics
def metrics(y_true, predictions):

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1_score": f1_score(y_true, predictions, zero_division=0)
    }


# Train and evaluate an individual model
def fit_candidate(model_name, estimator, preprocessor,
                  X_train_processed, X_val_processed,
                  X_test_processed, y_train, y_val, y_test):

    # Create a new model using the original parameters
    model = clone(estimator)

    # Measure model training time separately
    with timed(f"{model_name}: fit"):
        model.fit(X_train_processed, y_train)

    # Measure model evaluation time separately
    with timed(f"{model_name}: evaluation"):

        # Make predictions using validation and testing data
        y_val_pred = model.predict(X_val_processed)
        y_test_pred = model.predict(X_test_processed)

        # Calculate validation and testing metrics
        validation = metrics(y_val, y_val_pred)
        testing = metrics(y_test, y_test_pred)

    # Create the preprocessing and model pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Display evaluation results
    print(f"\n{model_name} Results")
    print("Validation:", validation)
    print("Testing:", testing)

    return {
        "name": model_name,
        "pipeline": pipeline,
        "validation": validation,
        "test": testing
    }


# Log model parameters, metrics and artefacts in MLflow
def log_candidate(result, experiment_id, batch_id):

    model_name = result["name"]

    with timed(f"{model_name}: MLflow logging"):

        # Create a separate MLflow run for each model
        with mlflow.start_run(
                experiment_id=experiment_id,
                run_name=f"{model_name}_{batch_id}",
                tags={
                    "retraining_batch": batch_id,
                    "model_name": model_name
                }):

            # Log validation metrics
            mlflow.log_metrics(result["validation"])

            # Log testing metrics separately
            mlflow.log_metrics({
                f"test_{key}": value
                for key, value in result["test"].items()
            })

            # Log the model parameters
            mlflow.log_params(
                result["pipeline"].named_steps["model"].get_params())

            # Save the trained model in MLflow
            model_info = mlflow.sklearn.log_model(
                result["pipeline"],
                name="model",
                serialization_format="skops",
                pip_requirements=MODEL_REQUIREMENTS,
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                    "xgboost.core.Booster",
                    "xgboost.sklearn.XGBClassifier"])

            return {
                "name": model_name,
                "validation": result["validation"],
                "test": result["test"],
                "model_uri": model_info.model_uri
            }


# Sub-flow to organise the model training process
@flow(name="train-all-models")
def train_all_models(X_train, X_val, X_test,
                     y_train, y_val, y_test,
                     experiment_id, batch_id):

    trained_models = []

    with timed("Shared preprocessing"):

        # Preprocess the data once for all models
        preprocessor, X_train_processed, X_val_processed = (
            prepare_training_data(X_train, X_val))

        X_test_processed = preprocessor.transform(X_test)

        # Preprocess data once for Gaussian Naive Bayes using dense output
        dense_preprocessor, X_train_dense, X_val_dense = (
            prepare_training_data(X_train, X_val, dense=True))

        X_test_dense = dense_preprocessor.transform(X_test)

    # Store pending MLflow logging operations
    pending = deque()

    # Allow model logging to overlap with subsequent model training
    if UPLOAD_WORKERS > 0:

        with ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as executor:

            for model_name, model in models.items():

                print(f"\nStarting: {model_name}")

                # Select the appropriate preprocessed data
                if model_name == "Gaussian Naive Bayes":
                    selected_preprocessor = dense_preprocessor
                    selected_X_train = X_train_dense
                    selected_X_val = X_val_dense
                    selected_X_test = X_test_dense

                else:
                    selected_preprocessor = preprocessor
                    selected_X_train = X_train_processed
                    selected_X_val = X_val_processed
                    selected_X_test = X_test_processed

                # Train and evaluate the current model
                result = fit_candidate(
                    model_name, model, selected_preprocessor,
                    selected_X_train, selected_X_val,
                    selected_X_test, y_train, y_val, y_test)

                # Limit pending uploads to avoid excessive memory usage
                if len(pending) >= UPLOAD_WORKERS:
                    trained_models.append(pending.popleft().result())

                # Log model results while the next model is being trained
                pending.append(executor.submit(
                    log_candidate, result, experiment_id, batch_id))

            # Wait for all remaining MLflow logging operations to finish
            while pending:
                trained_models.append(pending.popleft().result())

    else:

        # Sequential model training and logging for runtime comparison
        for model_name, model in models.items():

            print(f"\nStarting: {model_name}")

            if model_name == "Gaussian Naive Bayes":
                selected_preprocessor = dense_preprocessor
                selected_X_train = X_train_dense
                selected_X_val = X_val_dense
                selected_X_test = X_test_dense

            else:
                selected_preprocessor = preprocessor
                selected_X_train = X_train_processed
                selected_X_val = X_val_processed
                selected_X_test = X_test_processed

            result = fit_candidate(
                model_name, model, selected_preprocessor,
                selected_X_train, selected_X_val,
                selected_X_test, y_train, y_val, y_test)

            trained_models.append(
                log_candidate(result, experiment_id, batch_id))

    return trained_models


# Identify the registered model and existing champion
def resolve_registry(client):

    registered_model_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME")
    champion_alias = os.getenv("MLFLOW_CHAMPION_ALIAS", "Champion")

    if not registered_model_name:
        raise ValueError("MLFLOW_REGISTERED_MODEL_NAME is missing from .env.")

    # Create the registered model if it does not exist
    try:
        registered_model = client.get_registered_model(
            registered_model_name)

    except mlflow.exceptions.MlflowException as error:

        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        registered_model = client.create_registered_model(
            registered_model_name)

        print(f"Created registered model: {registered_model_name}")

    # Check whether the champion alias exists
    champion_version = registered_model.aliases.get(champion_alias)

    if champion_version is None:

        champion = None
        print("No existing champion found.")

    else:

        champion = client.get_model_version(
            registered_model_name, champion_version)

    return registered_model_name, champion_alias, champion

# Compare retrained models and automatically register the top two models
def register_and_promote(trained_models, X_val, y_val,
                         X_test, y_test, experiment_id, batch_id):

    client = MlflowClient()

    # Retrieve the registered model and existing champion
    registered_model_name, champion_alias, champion = (
        resolve_registry(client))

    champion_validation = None
    champion_testing = None

    # Evaluate the existing champion if one is available
    if champion is not None:

        with timed("Evaluate existing champion"):

            champion_model = mlflow.sklearn.load_model(
                f"models:/{registered_model_name}/{champion.version}")

            champion_validation = metrics(
                y_val, champion_model.predict(X_val))

            champion_testing = metrics(
                y_test, champion_model.predict(X_test))

        print("\nExisting champion version:", champion.version)
        print("Existing champion validation:", champion_validation)
        print("Existing champion testing:", champion_testing)

    # Rank all retrained models using validation F1-score
    ranked_models = sorted(
        trained_models,
        key=lambda result: result["validation"]["f1_score"],
        reverse=True)

    # Display the ranking of retrained models
    print("\nModel Ranking")

    for rank, result in enumerate(ranked_models, start=1):

        print(f"{rank}. {result['name']}: "
              f"{result['validation']['f1_score']:.4f}")

    # Retrieve the top two retrained models
    top_models = ranked_models[:2]
    registered_versions = []

    # Record model comparison and registration results in MLflow
    with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=f"Model Comparison_{batch_id}",
            tags={
                "retraining_batch": batch_id,
                "run_type": "model_comparison"
            }):

        # Log existing champion metrics if available
        if champion is not None:

            mlflow.log_metrics({
                f"champion_val_{key}": value
                for key, value in champion_validation.items()
            })

            mlflow.log_metrics({
                f"champion_test_{key}": value
                for key, value in champion_testing.items()
            })

        # Automatically register the top two retrained models
        for rank, result in enumerate(top_models, start=1):

            with timed(f"Register top {rank}: {result['name']}"):

                model_version = mlflow.register_model(
                    result["model_uri"], registered_model_name)

                # Record registered model information
                client.set_model_version_tag(
                    registered_model_name, model_version.version,
                    "retraining_batch", batch_id)

                client.set_model_version_tag(
                    registered_model_name, model_version.version,
                    "model_name", result["name"])

                client.set_model_version_tag(
                    registered_model_name, model_version.version,
                    "validation_f1",
                    str(result["validation"]["f1_score"]))

                # Verify that the registered model can be retrieved
                loaded_model = mlflow.sklearn.load_model(
                    f"models:/{registered_model_name}/{model_version.version}")

                verified_metrics = metrics(
                    y_val, loaded_model.predict(X_val))

                # Verify the registered model's validation F1-score
                if not np.isclose(
                        verified_metrics["f1_score"],
                        result["validation"]["f1_score"]):

                    raise RuntimeError(
                        "Registered model evaluation differs "
                        "from the original model.")

                registered_versions.append((result, model_version))

                print(f"Registered {result['name']} "
                      f"as version {model_version.version}")

        # Retrieve the best retrained model
        best_model, best_version = registered_versions[0]

        best_f1 = best_model["validation"]["f1_score"]

        # Log the best candidate information
        mlflow.log_params({
            "registered_model_name": registered_model_name,
            "top_candidate_version": best_version.version,
            "top_candidate_name": best_model["name"]
        })

        mlflow.log_metric("candidate_validation_f1", best_f1)

        mlflow.log_metric(
            "candidate_test_f1", best_model["test"]["f1_score"])

        # Check whether automatic champion promotion is enabled
        allow_promotion = (
            os.getenv("RETRAIN_PROMOTE_CHAMPION", "false").lower() == "true")

        # Determine whether the best model qualifies for promotion
        if champion is None:

            improves = True
            print("\nNo existing champion is available.")

        else:

            champion_f1 = champion_validation["f1_score"]
            improves = best_f1 > champion_f1

            mlflow.log_param(
                "previous_champion_version", champion.version)

            print("\nExisting champion F1-score:", champion_f1)
            print("Best candidate F1-score:", best_f1)

        # Check whether the champion changed during retraining
        current_registered_model = client.get_registered_model(
            registered_model_name)

        current_champion_version = current_registered_model.aliases.get(
            champion_alias)

        if current_champion_version is None:
            current_champion = None

        else:
            current_champion = client.get_model_version(
                registered_model_name, current_champion_version)

        original_version = (
            str(champion.version) if champion is not None else None)

        current_version = (
            str(current_champion.version)
            if current_champion is not None else None)

        if current_version != original_version:
            raise RuntimeError(
                "Champion changed during retraining. "
                "Refusing to overwrite it.")

        # Promote the best model if promotion is enabled
        if improves and allow_promotion:

            client.set_registered_model_alias(
                registered_model_name,
                champion_alias,
                best_version.version)

            # Verify that the champion alias was updated
            promoted_model = client.get_model_version_by_alias(
                registered_model_name, champion_alias)

            if str(promoted_model.version) != str(best_version.version):
                raise RuntimeError("Champion alias verification failed.")

            print(f"\nNew champion: {best_model['name']}")
            print("Champion version:", best_version.version)
            print("Validation F1-score:", best_f1)

            mlflow.set_tag("promotion_result", "promoted")

        else:

            if not allow_promotion:
                reason = "promotion_disabled"

            else:
                reason = "no_validation_improvement"

            print("\nBest candidate:", best_model["name"])
            print("Best candidate version:", best_version.version)
            print("Validation F1-score:", best_f1)
            print("Promotion result:", reason)

            mlflow.set_tag("promotion_result", reason)


# Main flow to manage the retraining pipeline
@flow(name="fraud-model-retraining")
def retraining_pipeline():

    start_time = time.perf_counter()

    # Generate a unique ID for the current retraining batch
    batch_id = os.getenv("RETRAIN_BATCH_ID") or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-" + uuid4().hex[:8])

    # Connect to the MLflow tracking server
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is missing from .env")

    mlflow.set_tracking_uri(tracking_uri)

    # Set the experiment for fraud detection
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", "fraud_detection"
    )

    experiment = mlflow.set_experiment(experiment_name)

    print("Starting fraud model retraining...")
    print("Retraining batch:", batch_id)

    try:

        # Retrieve the three datasets from RDS
        with timed("All RDS retrieval"):

            customers, orders, labels = load_data_from_rds()

        # Merge the three datasets
        with timed("Pandas merging"):

            merged_df = merge_data(customers, orders, labels)

            # Release intermediate datasets to reduce memory usage
            del customers, orders, labels

        # Prepare the features and fraud labels
        with timed("Feature engineering"):

            X, y = engineer_features(merged_df)

            del merged_df

        # Split the data into training, validation and testing sets
        with timed("Data splitting"):

            X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

            del X, y

        # Display the size of each dataset
        print("\nData splitting successful!")
        print("Training data:", X_train.shape)
        print("Validation data:", X_val.shape)
        print("Testing data:", X_test.shape)

        # Train all team models and log their results
        with timed("All model operations"):

            trained_models = train_all_models(
                X_train, X_val, X_test,
                y_train, y_val, y_test,
                experiment.experiment_id, batch_id)

        # Ensure all contributed models were successfully logged
        if len(trained_models) != len(models):
            raise RuntimeError("Not all contributed models were logged.")

        # Compare models and automatically register the top two models
        with timed("Registry and champion comparison"):

            register_and_promote(
                trained_models, X_val, y_val,
                X_test, y_test,
                experiment.experiment_id, batch_id)

        print("\nModel retraining completed successfully!")

    finally:

        # Display total retraining execution time
        elapsed = time.perf_counter() - start_time

        print(f"[TIMING] TOTAL retraining: {elapsed:.2f}s")
        print(f"Total retraining time: {elapsed / 60:.2f} minutes")


if __name__ == "__main__":
    retraining_pipeline()