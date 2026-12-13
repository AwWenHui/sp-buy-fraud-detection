# MLflow Deployment on AWS

This folder contains the deployment configuration used to run our team's MLflow tracking server on AWS. I worked on setting up this deployment for the SP-buy fraud detection project (ST1519 Agile MLOps).

## What It Does

The MLflow server allows the team to log experiments, compare model performance, track model versions and register models. It runs in a Docker container hosted on AWS Elastic Beanstalk.

## Architecture

| Component | AWS Service | Purpose |
| --- | --- | --- |
| MLflow Server | Elastic Beanstalk (Docker) | Hosts the MLflow UI and API |
| Backend Store | Amazon RDS (MySQL) | Stores experiments, runs, parameters, metrics and model registry information |
| Artifact Store | Amazon S3 | Stores model files and other experiment artifacts |

The initial setup used SQLite and local folders inside the container. This meant that metadata and artifacts could be lost when the container was replaced or restarted.

To fix this, the backend store was moved to Amazon RDS MySQL and the model artifacts were moved to Amazon S3. This allows the team's experiment metadata and model artifacts to be kept independently of the application container.

## Folder Structure

```
deployment/
├── Dockerfile
├── README.md
├── screenshots/
└── .platform/
    └── nginx/
        └── conf.d/
            └── client_max_body_size.conf
```

## Key Files

**`Dockerfile`**
- Uses `python:3.12-slim` as the base image.
- Installs MLflow 3.18.0, `pymysql` and `boto3`.
- Downloads the official AWS RDS certificate bundle for SSL connections to RDS.
- Starts the MLflow server on port 5000 with `--serve-artifacts`, so clients upload artifacts through the MLflow server, which stores them in S3.
- Uses environment variables for the database URL, S3 location and other settings instead of hard-coding them.

**`.platform/nginx/conf.d/client_max_body_size.conf`**
- Contains the Nginx setting `client_max_body_size 200M;`.
- Elastic Beanstalk uses Nginx as a reverse proxy in front of the application container.
- The default upload limit caused model artifact uploads to fail with a `413 Request Entity Too Large` error.
- Raising the limit to 200 MB allows larger model artifacts to be uploaded.

## Environment Variables

These variables are set in the Elastic Beanstalk environment settings:

| Variable | Purpose |
| --- | --- |
| `MLFLOW_BACKEND_STORE_URI` | RDS MySQL connection string used for MLflow metadata |
| `MLFLOW_ARTIFACTS_DESTINATION` | S3 location for storing artifacts |
| `MLFLOW_ALLOWED_HOSTS` | Hosts allowed to access the MLflow server |
| `MLFLOW_CORS_ALLOWED_ORIGINS` | Origins allowed to make cross-origin requests |

The RDS certificate path (`MLFLOW_MYSQL_SSL_CA`) is set inside the Dockerfile.

The project's `.env.example` and `config.py` in the main folder show how the ETL and retraining code reads its settings (RDS, MLflow, model and ETL). Actual credentials and sensitive values are not included in this repository.

## Deployment Process

1. Create an Amazon RDS MySQL database and an Amazon S3 bucket.
2. Package the `Dockerfile` and the `.platform/` folder into a ZIP file, with the `Dockerfile` at the root of the ZIP.
3. Create an AWS Elastic Beanstalk environment using the Docker platform.
4. Upload the ZIP package.
5. Set the environment variables in Elastic Beanstalk.
6. Open the environment URL to check that the MLflow server is running.

This describes the setup process. To repeat it, you need your own AWS resources and environment variables.

## My Contributions

- Set up the MLflow tracking server using Docker on AWS Elastic Beanstalk.
- Connected MLflow to Amazon RDS MySQL for persistent experiment metadata.
- Set up Amazon S3 as the artifact store for model files.
- Added the Nginx 200 MB upload limit to fix the `413 Request Entity Too Large` error during model uploads.


## Screenshots

### 1. AWS Elastic Beanstalk
![Elastic Beanstalk deployment](screenshots/elastic-beanstalk.png)

### 2. MLflow Experiment Tracking
![MLflow experiment runs](screenshots/mlflow-experiments.png)

### 3. Amazon S3 Artifact Storage
![S3 model artifacts](screenshots/s3-artifacts.png)

### 4. MLflow Model Registry
![Model Registry](screenshots/model-registry.png)
