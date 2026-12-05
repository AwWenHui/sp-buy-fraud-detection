# SP-Buy Fraud Detection System

An end-to-end e-commerce fraud detection system developed as a team academic project using Machine Learning and Agile MLOps practices.

## 1. Project Overview

The SP-Buy Fraud Detection System aims to help Trust & Safety analysts identify potentially fraudulent e-commerce transactions and prioritise suspicious orders for further investigation.

The system integrates automated data processing, machine learning, model evaluation, experiment tracking, automated retraining and business analytics into an end-to-end workflow.

It also uses AWS cloud services to support data storage and MLflow deployment, allowing the team to manage model experiments and artefacts more reliably.

## 2. System Architecture

The overall system workflow consists of the following stages:

1. **Data Ingestion and Processing:** Historical and newly received customer, order and fraud label datasets are cleaned, validated and loaded into AWS RDS MySQL through an automated ETL pipeline.
2. **Model Training:** Multiple machine learning models are trained using prepared datasets and evaluated using suitable performance metrics.
3. **Experiment Tracking:** MLflow records model parameters, evaluation metrics and model artefacts for experiment comparison.
4. **Model Management:** The top-performing models are registered in MLflow, with a Champion model selected based on validation performance.
5. **Fraud Prediction:** The selected Champion model generates predictions and flags potentially fraudulent orders for further investigation.
6. **Automated Retraining:** The retraining workflow uses updated labelled data to retrain and evaluate candidate models.
7. **Business Analytics:** Prefect automates fraud analytics queries and refreshes visualisations to provide updated insights to Trust & Safety analysts.

## 3. Key System Components

### 3.1 Automated Data Processing and ETL
- Extracts customer, order and fraud label datasets from available data sources.
- Cleans and standardises data by handling missing values, duplicates and inconsistent formats.
- Validates records and relationships before loading data into AWS RDS MySQL.
- Uses staging tables and upsert operations to support incremental data loading and prevent duplicate records.

### 3.2 Machine Learning and Model Evaluation
- Trains multiple machine learning algorithms for fraud classification.
- Applies data preprocessing and feature engineering to prepare customer and order information.
- Evaluates model performance using accuracy, precision, recall and F1-score.
- Compares candidate models to identify suitable models for fraud detection.

### 3.3 MLflow Experiment Tracking and Model Management
- Tracks model training experiments, parameters and evaluation metrics using MLflow.
- Compares candidate model performance.
- Registers the top two performing models.
- Selects and promotes a Champion model based on validation performance.

### 3.4 Automated Model Retraining
- Retrieves updated customer, order and fraud label data from AWS RDS MySQL.
- Performs feature engineering and data preprocessing.
- Retrains multiple model configurations using updated labelled data.
- Records retraining experiments and evaluation results in MLflow.
- Evaluates candidate models against the existing Champion before promotion.

### 3.5 Fraud Prediction
- Loads the selected Champion model from MLflow.
- Generates fraud predictions for processed orders.
- Flags potentially fraudulent orders for further investigation by Trust & Safety analysts.

### 3.6 Automated Business Analytics
- Uses Prefect to organise and automate business analytics workflows.
- Retrieves updated fraud data from AWS RDS.
- Executes analytics queries and regenerates reports and visualisations.
- Supports scheduled execution and workflow monitoring.

## 4. MLflow Deployment and Cloud Infrastructure

The MLflow tracking server is deployed using Docker on AWS Elastic Beanstalk.

The deployment uses:
- **AWS RDS MySQL:** Stores MLflow experiment metadata.
- **Amazon S3:** Stores model artefacts.
- **Docker:** Containerises the MLflow tracking server.
- **AWS Elastic Beanstalk:** Hosts and manages the deployed MLflow service.
- **Nginx:** Configured with an increased upload size limit to support large model artefact uploads.

The storage architecture separates experiment metadata and model artefacts from the application container, improving data persistence.

## 5. My Contributions

### 5.1 Machine Learning Development
- Trained Decision Tree V1 and XGBoost V1 and V2 models.
- Worked on model preprocessing, training and performance evaluation.

### 5.2 Automated Model Retraining
- Worked on the automated model retraining pipeline, including retrieving data from AWS RDS, feature engineering, preprocessing and model evaluation.
- Implemented the training workflow for multiple machine learning models.
- Configured automatic experiment logging in MLflow to track model parameters and evaluation metrics.
- Collaborated with a teammate on MLflow model registration and Champion model promotion.

### 5.3 AWS and MLflow Deployment
- Deployed the MLflow tracking server using Docker on AWS Elastic Beanstalk.
- Configured AWS RDS MySQL as the MLflow backend metadata store and Amazon S3 for model artefact storage.
- Customised Nginx configuration to increase the upload limit and resolve large model artefact upload errors.

### 5.4 Fraud Business Analytics
- Developed an individual fraud analytics notebook for Trust & Safety analysts.
- Used SQL and Python to analyse fraudulent customers, refund patterns and order-size-related fraud trends.
- Created visualisations to communicate findings and highlight patterns that may require further investigation.

## 6. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Data Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| MLOps | MLflow, Prefect |
| Database | MySQL, AWS RDS |
| Cloud Storage | Amazon S3 |
| Cloud Deployment | AWS Elastic Beanstalk |
| Containerisation | Docker |
| Version Control | Git, GitHub |

## 7. Repository Structure

```text
sp-buy-fraud-detection/
├── notebooks/
│   └── model_training_wenhui.ipynb
├── src/
│   └── models/
│       └── model_retraining.py
├── reports/
│   ├── charts/
│   │   ├── q1_top_customers.png
│   │   ├── q2_refund_groups.png
│   │   ├── q3_fraud_rate_by_order_size.png
│   │   └── q3_fraud_value_by_order_size.png
│   └── fraud-insights/
│       └── fraud_insights_trust_safety.ipynb
├── .gitignore
└── README.md
```

## 8. Project Context

This project was developed collaboratively as part of an academic Agile MLOps CA1 assignment.

The system components were developed by the project team. This repository showcases selected project work, with the contributions section highlighting my individual work and collaborative contributions.