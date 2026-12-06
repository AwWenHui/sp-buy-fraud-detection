
FROM python:3.12-slim

ARG MLFLOW_VERSION=3.18.0

RUN pip install --no-cache-dir \
    "mlflow==${MLFLOW_VERSION}" pymysql boto3

WORKDIR /mlflow

ENV MLFLOW_MYSQL_SSL_CA=/mlflow/rds-ca.pem

# Download official AWS US East RDS certificate bundle
ADD https://truststore.pki.rds.amazonaws.com/us-east-1/us-east-1-bundle.pem /mlflow/rds-ca.pem

EXPOSE 5000

CMD ["sh", "-c", "exec mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri \"$MLFLOW_BACKEND_STORE_URI\" \
    --serve-artifacts \
    --artifacts-destination \"$MLFLOW_ARTIFACTS_DESTINATION\" \
    --allowed-hosts \"$MLFLOW_ALLOWED_HOSTS\" \
    --cors-allowed-origins \"$MLFLOW_CORS_ALLOWED_ORIGINS\""]