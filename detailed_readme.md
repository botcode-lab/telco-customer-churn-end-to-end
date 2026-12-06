# Telco Customer Churn Prediction

An end-to-end machine learning application that predicts whether a
telecom customer is likely to leave the service.

The project includes data validation, preprocessing, feature engineering,
model training, experiment tracking, API serving, Docker packaging,
automated container checks, and deployment on AWS ECS Fargate.

## Prediction Interface

![Customer churn prediction interface](screenshots/prediction-ui.png)

## Features

- Data quality validation using Great Expectations.
- Data cleaning and categorical feature encoding.
- Experiments with Random Forest, LightGBM, and XGBoost.
- Hyperparameter tuning using Optuna.
- Experiment tracking and model artifact storage using MLflow.
- Predictions through a FastAPI endpoint and Gradio interface.
- Saved feature names and ordering for inference.
- Probability-based classification using a 0.35 threshold.
- Docker packaging with model artifacts included.
- GitHub Actions for building and publishing the Docker image.
- Container import, API health, and prediction checks.
- Deployment using AWS ECS Fargate and an Application Load Balancer.
- Application logging through Amazon CloudWatch.

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data processing | pandas, NumPy |
| Data validation | Great Expectations |
| Modeling | scikit-learn, XGBoost, LightGBM |
| Hyperparameter tuning | Optuna |
| Experiment tracking | MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| User interface | Gradio |
| Containers | Docker, Docker Hub |
| Automation | GitHub Actions |
| Cloud deployment | AWS ECS Fargate, Application Load Balancer |
| Logging | Amazon CloudWatch |

## Workflow

### Training

1. Load the customer dataset.
2. Validate its schema and business constraints.
3. Clean the data and prepare the target.
4. Encode categorical features.
5. Split the data into training and evaluation sets.
6. Train and evaluate the model.
7. Log results and model artifacts to MLflow.
8. Package the selected model and feature schema for serving.

### Inference

1. Receive customer details through the API or interface.
2. Convert the input into a DataFrame.
3. Apply numeric and categorical transformations.
4. Align the features with the saved training schema.
5. Generate the churn probability.
6. Apply the 0.35 decision threshold.
7. Return a readable prediction.

### Deployed Request Flow

Requests reach an internet-facing Application Load Balancer on HTTP
port 80. The load balancer forwards them to the FastAPI application
inside the Fargate task on port 8000.

The application loads its model from `/app/model` inside the container.

## Model Results

The packaged XGBoost model's training-pipeline evaluation used
1,409 customers, including 374 customers who churned.

The classification threshold was 0.35.

| Metric | Value |
|---|---:|
| Churn precision | 0.490 |
| Churn recall | 0.821 |
| Churn F1 score | 0.614 |
| ROC AUC | 0.837 |
| Accuracy | 0.726 |

At this threshold, the model identified approximately 82% of customers
who churned. Approximately 49% of customers flagged as likely to churn
actually churned in the evaluation data.

This trade-off prioritizes detecting potential churners while accepting
more false positives. Its business value depends on the cost of
retention offers compared with the cost of losing a customer.

ROC AUC was calculated using predicted probabilities.

These figures belong to the packaged model. Separate notebook and
Optuna experiments produced other results and did not automatically
replace the serving model.

## Project Structure

| Path | Purpose |
|---|---|
| `notebooks/EDA.ipynb` | Exploratory analysis and modeling experiments |
| `src/data/` | Data loading and preprocessing |
| `src/features/` | Feature engineering |
| `src/models/` | Training, tuning, and evaluation |
| `src/utils/` | Utilities and data validation |
| `src/serving/inference.py` | Model loading, transformations, and predictions |
| `src/serving/model/` | Packaged model and supporting artifacts |
| `src/app/main.py` | FastAPI application and Gradio interface |
| `scripts/` | Pipeline commands and verification scripts |
| `.github/workflows/ci.yml` | Docker build, publishing, and API checks |
| `screenshots/` | Interface and deployment screenshots |
| `dockerfile` | Application image definition |
| `requirements.txt` | Python dependencies |

## Run Locally

Run the following commands from the project root.

### 1. Clone the repository

```bash
git clone https://github.com/botcode-lab/telco-customer-churn-end-to-end.git
cd telco-customer-churn-end-to-end
```

### 2. Create a Python environment

Use Python 3.12.

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
```

On macOS, LightGBM or XGBoost may require the OpenMP runtime:

```bash
brew install libomp
```

### 3. Provide the dataset

Place the Telco Customer Churn CSV at:

```text
data/raw/telco.csv
```

The dataset must contain the expected Telco customer columns,
including the `Churn` target. Data files are excluded from Git.

### 4. Run the training pipeline

```bash
python scripts/run_pipeline.py --input data/raw/telco.csv
```

The pipeline validates the data, prepares features, trains the model,
and records results and artifacts in the local MLflow store.

Local inference has a fallback that searches for model artifacts
under `mlruns`. Run commands from the project root so relative paths
resolve correctly.

### 5. Start the application

```bash
python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Health endpoint: http://127.0.0.1:8000/
- Prediction interface: http://127.0.0.1:8000/ui/
- API documentation: http://127.0.0.1:8000/docs

### 6. Test the API

Keep the application running. In another terminal, activate the
environment and run:

```bash
source .venv312/bin/activate
python scripts/test_fastapi.py
```

### 7. View MLflow experiments

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000.

The local MLflow interface is accessible on the machine running it;
it is not a public experiment dashboard.

## API Example

With the application running locally:

```bash
curl --fail --show-error \
  http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.35,
    "TotalCharges": 350.75
  }'
```

The response contains a prediction label:

```json
{
  "prediction": "Likely to churn"
}
```

The other possible label is `"Not likely to churn"`.

## Run with Docker

Docker includes the packaged model, feature columns, and supporting
artifacts. Running the container does not require retraining.

### Build locally

From the project root:

```bash
docker build -f dockerfile -t telco-churn:local .
```

### Start the container

```bash
docker run -d \
  --name telco-churn-demo \
  -p 127.0.0.1:8001:8000 \
  telco-churn:local
```

Open http://127.0.0.1:8001/ui/.

### View application logs

```bash
docker logs telco-churn-demo
```

### Stop and remove the container

```bash
docker stop telco-churn-demo
docker rm telco-churn-demo
```

### Published image

Docker Hub repository:

https://hub.docker.com/r/botcode202301/telco-fastapi

The GitHub workflow publishes a `linux/amd64` image:

```bash
docker pull --platform linux/amd64 botcode202301/telco-fastapi:latest
```

The published image was tested on a native AMD64 GitHub runner.
AMD64 emulation on Apple Silicon encountered a PyArrow segmentation
fault during testing. On Apple Silicon, build the image locally for
native execution.

## GitHub Actions

The workflow runs when changes are pushed to `main`.

It:

1. Checks out the repository.
2. Configures Docker Buildx.
3. Authenticates to Docker Hub.
4. Builds and publishes the AMD64 image.
5. Verifies application imports and model loading.
6. Starts a test container.
7. Checks the health endpoint.
8. Sends a sample prediction request and checks the response.
9. Displays logs and removes the test container.

Required GitHub repository secrets:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token with push permission |

The current workflow publishes the image before running its container
checks. These checks verify startup and API behavior, not predictive
accuracy.

AWS service updates are managed separately; publishing an image does
not automatically redeploy the running ECS service.

![Successful GitHub Actions checks](screenshots/github-actions.png)

## AWS Deployment

The application was deployed and manually tested in Europe (London),
`eu-west-2`.

| Component | Configuration |
|---|---|
| ECS cluster | `telco-churn-cluster` |
| ECS service | `telco-churn-service` |
| Task definition family | `telco-churn-task` |
| Compute | AWS Fargate |
| Operating system / architecture | Linux / X86_64 |
| Task resources | 0.5 vCPU, 1 GB memory |
| Desired tasks | 1 |
| Container port | 8000 |
| Load balancer | `telco-churn-alb` |
| Listener | HTTP, port 80 |
| Target group | `telco-churn-tg` |
| Health check | HTTP `/` |
| Logs | CloudWatch `/ecs/telco-churn-task` |

The load balancer security group accepts public HTTP traffic on
port 80. The task security group accepts port 8000 from the load
balancer security group.

Deployment verification included:

- An ECS service showing one running task and successful deployment.
- A public health response of `{"status":"ok"}`.
- Predictions generated through the deployed Gradio interface.

![Running ECS service](screenshots/aws-ecs-service.png)

The deployment uses HTTP. HTTPS and a custom domain have not been
configured. Use synthetic customer information for demonstrations.

Live availability depends on whether the AWS resources remain running.

## Serving Corrections

### Single-customer categorical encoding

Serving creates dummy columns without dropping the first observed
category, then aligns the result with the saved training feature list.

This avoids losing a customer's category when encoding a single row.
Training retains its existing reference-category encoding.

### Consistent decision threshold

Inference loads the classifier using the MLflow scikit-learn flavor,
obtains the churn probability with `predict_proba`, and applies the
same 0.35 decision threshold used in the training pipeline.

### SeniorCitizen input

The API and interface include the `SeniorCitizen` feature.
Checks verified that submitted values of 0 and 1 reach the model
input unchanged.

## Limitations and Future Improvements

- The dataset is historical; future customer populations may differ.
- Development experiments reused evaluation data for model or threshold
  selection. Reported results should not be treated as a fully
  independent final assessment.
- A separate untouched test set is needed for final model selection.
- The current checks do not establish probability calibration or
  business impact.
- Unknown or invalid categorical values need stronger handling.
- Full training-versus-serving feature parity tests would strengthen
  validation beyond the targeted checks already performed.
- Production use would require additional input validation, security,
  authentication where appropriate, and monitoring.
- HTTPS remains to be configured.
- A future workflow could validate the image before publishing and
  automate AWS deployment using immutable image references.

## Processed Data Note

The scripts currently reuse the same processed CSV path for different
stages:

- `run_pipeline.py` saves cleaned data before feature encoding.
- `prepare_processed_data.py` saves feature-encoded data.

Before running the Phase 2 modeling script, prepare the encoded file:

```bash
python scripts/prepare_processed_data.py
python scripts/test_pipeline_phase2_modeling.py
```

The Phase 2 tuning experiment does not automatically replace the model
packaged for serving.

## AWS Cost Management

Fargate tasks, the load balancer, public IPv4 addresses, logs, and
chargeable traffic can generate costs.

Closing the website or turning off a local computer does not stop AWS
resources.

Setting the ECS desired task count to zero stops task compute usage
once tasks terminate, but the load balancer continues generating costs
until deleted. Retained logs can also incur storage charges.

AWS budget alerts provide notifications; they are not a hard spending
cap. Credits apply only to eligible charges and are subject to expiry.

## Acknowledgements

Based on
[Telco-Customer-Churn-ML by anesriad](https://github.com/anesriad/Telco-Customer-Churn-ML),
with compatibility fixes, inference corrections, container verification,
and AWS deployment completed as part of this implementation.