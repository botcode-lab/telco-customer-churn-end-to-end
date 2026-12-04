"""
FASTAPI + GRADIO SERVING APPLICATION - Production-Ready ML Model Serving

This application provides a complete serving solution for the Telco Customer Churn model
with both programmatic API access and a user-friendly web interface.

Architecture:
- FastAPI: High-performance REST API with automatic OpenAPI documentation
- Gradio: User-friendly web UI for manual testing and demonstrations
- Pydantic: Data validation and automatic API documentation
"""

from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr
from src.serving.inference import predict
from typing import Literal


# Initialize FastAPI application
app = FastAPI(
    title = 'Telco Customer Churn Prediction API',
    description= 'ML API for predicting customer churn in telecom industry',
    version='1.0.0' 
)

# Health check endpoint
@app.get('/')
def root():
    """
    Health check endpoint for monitoring and load balancer health checks
    """
    return {'status': 'ok'}

class CustomerData(BaseModel):
    """
    Customer data schema for churn prediction.
    """

    # Demographics
    gender: str
    SeniorCitizen: Literal[0, 1]
    Partner: str
    Dependents: str

    # Phone services
    PhoneService: str
    MultipleLines: str

    # Internet services
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    # Account information
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    # Numeric Features
    tenure: int
    MonthlyCharges: float
    TotalCharges: float

@app.post('/predict')
def get_prediction(data: CustomerData):
    """
    Main prediction endpoint for customer churn prediction.
    
    This endpoint:
    1. Receives validated customer data via Pydantic model
    2. Calls the inference pipeline to transform features and predict
    3. Returns churn prediction in JSON format
    
    Expected Response:
    - {"prediction": "Likely to churn"} or {"prediction": "Not likely to churn"}
    - {"error": "error_message"} if prediction fails
    """
    try:
        result = predict(data.dict())
        return{'prediction': result}

    except Exception as e:
        return {'error': str(e)}

# Gradio Web interface
def gradio_interface(
        gender, SeniorCitizen, Partner, Dependents, PhoneService, MultipleLines, InternetService,
        OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV,  StreamingMovies, Contract, 
        PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
):
    """
    Gradio interface function that processes form inputs and returns prediction.
    
    This function:
    1. Takes individual form inputs from Gradio UI
    2. Constructs the data dictionary matching the API schema
    3. Calls the same inference pipeline used by the API
    4. Returns user-friendly prediction string
    """
    data = {
        'gender':gender,
        'SeniorCitizen': int(SeniorCitizen),
        'Partner': Partner,
        'Dependents': Dependents,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges), 
    }

    result = predict(data)
    return str(result)


# Gradio UI configuration
# Build comprehensive Gradio interface with all customer features
demo = gr.Interface(
    fn =gradio_interface,
    inputs=[
        # Demographics
        gr.Dropdown(['Male', 'Female'], label='Gender', value= 'Male'),
        gr.Dropdown([0, 1], label='Senior Citizen (0 = No, 1 = Yes)', value= 0),
        gr.Dropdown(['Yes', 'No'], label='Partner', value = 'No'),
        gr.Dropdown(['Yes', 'No'], label= 'Dependents', value= 'No'),

        # Phone Services
        gr.Dropdown(['Yes', 'No'], label= 'Phone Service', value= 'Yes'),
        gr.Dropdown(['Yes', 'No', 'No phone service'], label= 'Multiple Lines', value = 'No'),

        # Internet services
        gr.Dropdown(
            ['DSL', 'Fiber optic', 'No'],
            label = 'Internet Service',
            value = 'Fiber optic'
        ),
        gr.Dropdown(
            ['Yes', 'No', "No internet service"],
            label = 'Online Security',
            value = 'No'
        ),
        gr.Dropdown(
            ['Yes', 'No', 'No internet service'],
            label = 'Online Backup',
            value = 'No'
        ),
        gr.Dropdown(
            ['Yes', 'No', 'No internet service'],
            label= "Device protection",
            value = 'No'
        ),
        gr.Dropdown(
            ['Yes', 'No', 'No internet service'],
            label = 'Tech Support',
            value = 'No'
        ),
        gr.Dropdown(
            ['Yes', 'No', 'No internet service'],
            label = 'Streaming TV',
            value = 'Yes'
        ),
        gr.Dropdown(
            ['Yes', 'No', 'No internet service'],
            label = 'Streaming Movies',
            value = 'Yes'
        ),
        gr.Dropdown(
            ['Month-to-month', 'One year', 'Two year'],
            label= 'Contract',
            value= 'Month-to-month'
        ),
        gr.Dropdown(
            ['Yes', 'No'], 
            label = 'Paperless Billing',
            value = 'Yes'
        ),
        gr.Dropdown(
            [
                'Electronic check',
                'Mailed check',
                'Bank transfer (automatic)',
                'Credit card (automatic)'
            ],
            label= 'Payment Method',
            value = 'Electronic check'
        ),

        # Numeric Features
        gr.Number(
            label = 'Tenure (months)',
            value = 1,
            minimum= 0,
            maximum=100
        ),
        gr.Number(
            label= 'Monthly charges ($)',
            value= 85.0,
            minimum= 0,
            maximum= 200
        ),
        gr.Number(
            label='Total Charges ($)',
            value = 85.0,
            minimum=0,
            maximum=10000
        ),
    ],
    outputs = gr.Textbox(label = 'Churn Prediction', lines =2),
    title= 'Telco Customer Churn predictor',
    description= """
    **Predict customer churn probability using machine learning**
    
    Fill in the customer details below to get a churn prediction.
    The model uses XGBoost trained on historical telecom customer data to 
    identify customer's risk of churning.
    
    **Tips**: Month-to-month contracts with fiber optic internet and
    electronic check payments tend to have higher churn rates.
    """,
    examples=[
        # High churn risk example
        [
            'Female', 0, 'No', 'No', 'Yes', 'No', 'Fiber optic',
            'No', 'No','No', 'No', 'Yes', 'Yes',
            'Month-to-month', 'Yes', 'Electronic check', 
            1, 85.0, 85.0
        ],

        # Low churn Example
        [
            'Male', 0, 'Yes', 'Yes', 'Yes', 'Yes', 'DSL',
            'Yes', 'Yes', 'Yes', 'Yes', 'No', 'No',
            'Two year', 'No', 'Credit card (automatic)',
            60, 45.0, 2700.0 
        ]
    ],
    theme = gr.themes.Soft()
)
# Mount Gradio UI into fastAPI
app = gr.mount_gradio_app(
    app,
    demo,
    path = '/ui'
)  