# Telco Customer Churn — End-to-End ML Project

An end-to-end machine learning application for predicting customer churn,
covering data preparation, model training, API serving, containerization,
and AWS deployment.

## Purpose

Identify customers at risk of leaving a telecom service and make
predictions accessible through a REST API and web interface.

## What I Implemented

- Data validation using Great Expectations.
- Data preprocessing and categorical feature engineering.
- Experiments with Random Forest, LightGBM, and XGBoost.
- Hyperparameter tuning using Optuna.
- Experiment tracking and model artifacts using MLflow.
- FastAPI prediction endpoint and Gradio interface.
- Docker packaging with the saved model and feature schema.
- GitHub Actions for image building, Docker Hub publishing,
  and container API checks.
- AWS ECS Fargate deployment behind an Application Load Balancer.
- CloudWatch logging for application output and errors.

## Model Results

The packaged XGBoost model was evaluated on 1,409 customers using
a classification threshold of 0.35.

| Metric | Value |
|---|---:|
| Churn precision | 0.490 |
| Churn recall | 0.821 |
| Churn F1 score | 0.614 |
| ROC AUC | 0.837 |
| Accuracy | 0.726 |

The model identified approximately 82% of churners, with a precision
of approximately 49%. This prioritizes detecting potential churners
while accepting more false positives.

These are development evaluation results. An untouched test set is
needed for a final independent assessment after model selection.

## Application Preview

![Prediction interface](screenshots/prediction-ui.png)

## Deployment

- Region: Europe (London), eu-west-2.
- Compute: ECS Fargate, Linux/X86_64.
- Task resources: 0.5 vCPU and 1 GB memory.
- Public entry point: Application Load Balancer on HTTP port 80.
- Application: FastAPI and Gradio on container port 8000.
- Health check: GET /.
- Prediction API: POST /predict.
- Web interface: /ui/.
- Logs: Amazon CloudWatch.

The load balancer accepts public HTTP requests. The task security group
allows application traffic on port 8000 from the load balancer's
security group.

![AWS ECS deployment](screenshots/aws-ecs-service.png)

## Build and Release Workflow

1. Push changes to main.
2. GitHub Actions builds and publishes the AMD64 Docker image.
3. The workflow checks application imports, API health, and predictions.
4. Update the ECS service manually to deploy the new image.

The current workflow publishes before running its container checks.
AWS deployment is not automated.

![GitHub Actions checks](screenshots/github-actions.png)

## Run with Docker

From the project root, build the image:

    docker build -f dockerfile -t telco-churn:local .

Start the application:

    docker run -d --name telco-churn-demo -p 127.0.0.1:8001:8000 telco-churn:local

Open:

- Interface: http://127.0.0.1:8001/ui/
- API documentation: http://127.0.0.1:8001/docs
- Health check: http://127.0.0.1:8001/

Stop and remove the container:

    docker stop telco-churn-demo
    docker rm telco-churn-demo

Published image:
[Docker Hub](https://hub.docker.com/r/botcode202301/telco-fastapi)

## Challenges Resolved

- Fixed incompatible Gradio and Gradio client versions.
- Corrected local and container model-loading paths.
- Aligned inference with the saved training feature schema.
- Fixed categorical encoding for single-customer requests.
- Applied the training decision threshold during inference.
- Included SeniorCitizen consistently in the API and interface.
- Diagnosed an AMD64-emulation crash on Apple Silicon and verified
  the image on a native AMD64 GitHub runner.

## Current Limitations

- The AWS deployment uses HTTP; HTTPS is not configured.
- Use synthetic customer details for demonstrations.
- Historical-data results do not guarantee future performance.
- Further work includes stronger input validation, complete feature
  parity tests, and independent model evaluation.
- AWS resources incur usage charges while running. Budget alerts
  are notifications, not spending caps.
- Live availability depends on whether the deployment is running.

