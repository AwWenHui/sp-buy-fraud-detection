# SP-Buy Fraud Detection

**Agile MLOps | CA1 Group Project | Diploma in Applied AI and Analytics, Singapore Polytechnic**

## Project Overview

A machine learning project that detects potentially fraudulent orders on SP-buy, an e-commerce platform. Developed collaboratively to identify suspicious refund activities that may result in financial losses for vendors and the platform.

The solution involves preparing transaction data, training machine learning models to predict fraudulent orders, tracking experiments using MLflow, and automating model retraining when new data becomes available.

## Tech Stack

Python, Pandas, Matplotlib, Seaborn, XGBoost, Decision Tree, MLflow, Prefect, SQL, MySQL (AWS RDS), AWS Elastic Beanstalk, AWS S3, Docker

## How It Works

1. Order, customer and label data is cleaned and prepared for modelling.
2. Machine learning models are trained and logged to an MLflow server hosted on AWS.
3. Models are compared and registered, with the selected model promoted as the Champion.
4. When new data becomes available, the pipeline processes the data, loads it into RDS and retrains the models.
5. Trust & Safety analysts can access insights generated from the latest data in RDS.

## Project Highlights

### MLflow Experiment Tracking

![MLflow experiment runs](deployment/screenshots/mlflow-experiments.png)

The three model versions were tracked and evaluated using MLflow, allowing their test performance to be compared.

### Fraud Analysis

| Fraud Rate by Payment Method | Fraud Rate by Collection Type |
|---|---|
| ![Fraud rate by payment method](reports/charts/fraud_rate_by_payment_method.png) | ![Fraud rate by collection type](reports/charts/fraud_rate_by_collection_type.png) |

These analyses help identify differences in observed fraud rates across payment methods and collection types.

Full analysis: `reports/fraud-pattern-analysis/fraud_pattern_analysis.ipynb`.

### Trust & Safety Insights (Prefect Pipeline)

![Fraud rate by order size](reports/charts/q3_fraud_rate_by_order_size.png)

This analysis runs through an automated Prefect flow that queries the latest data from AWS RDS. It examines fraud rates across order-size groups, highlighting a higher observed fraud rate among orders at or above 4× the average order size

Full analysis: `reports/fraud-insights/fraud_insights_trust_safety.ipynb`.

## My Contributions

- Cleaned and explored the labels dataset: fixed inconsistent country codes, checked that order IDs are unique within each country, and found the fraud imbalance (about 11% fraud) that guided my choice of precision, recall and F1-score.
- Analysed fraud patterns across payment methods, collection types, order values and monthly periods, using Python visualisations to identify higher-risk categories and trends.
- Trained a Decision Tree model (V1) and XGBoost models (V1 and V2), and logged experiments to MLflow for performance tracking.
- Developed an individual Trust & Safety fraud analysis using SQL queries on AWS RDS, Python visualisations and an automated Prefect flow, with charts on fraudulent customers, refund patterns and order-size-related fraud.
- Set up the MLflow tracking server on AWS using Docker on Elastic Beanstalk, with RDS for experiment metadata and S3 for model artifacts.
- Configured Nginx with a 200 MB upload limit to resolve the HTTP 413 error during model artifact uploads.
- Contributed to the automated model retraining pipeline, including data retrieval, feature engineering, preprocessing, model training and MLflow experiment logging.

## Team Contributions

Developed collaboratively with my teammates:

- Data cleaning and feature engineering
- ETL pipeline and automation
- Fraud prediction pipeline
- Group analytics and reports
- Model comparison, model registration and Champion promotion

## Project Structure

```text
sp-buy-fraud-detection/
├── notebooks/        Labels cleaning and model training notebooks
├── reports/          Fraud analysis notebooks and charts
├── src/              Source code, including the collaborative model retraining pipeline
├── deployment/       MLflow deployment on AWS
├── team/             Files written by my teammates (see team/README.md)
├── config.py         Reads settings from environment variables
├── .env.example      Template for environment variables
├── requirements.txt  Python packages
└── README.md
```

The files for the team's feature engineering, model comparison, model verification and ETL pipeline are in the `team/` folder, included with my teammates' permission.

## Setup

1. Install the packages: `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in your own environment-specific values for RDS, MLflow, model and ETL settings.
3. Configure your own AWS resources, including an RDS database, S3 bucket and Elastic Beanstalk environment, if you want to reproduce the full deployment.
4. Refer to `deployment/README.md` for details about the MLflow deployment.

This repository is a portfolio showcase of selected project work. Original datasets, credentials and some team project files are not included.


## What I Learned

- Using MLflow to track experiments and manage a model registry
- Deploying a service on AWS using Docker, RDS and S3
- Managing configuration settings using environment variables
- Automating data pipelines and analysis with Prefect
- Collaborating in a team using Scrum and GitHub