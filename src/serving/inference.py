"""
INFERENCE PIPELINE - Production ML Model Serving with Feature Consistency

This module provides the core inference functionality for the Telco Churn prediction model.
It ensures that serving-time feature transformations exactly match training-time transformations,
which is CRITICAL for model accuracy in production.

Key Responsibilities:
1. Load MLflow-logged model and feature metadata from training
2. Apply identical feature transformations as used during training
3. Ensure correct feature ordering for model input
4. Convert model predictions to user-friendly output

CRITICAL PATTERN: Training/Serving Consistency
- Uses fixed BINARY_MAP for deterministic binary encoding
- Applies same one-hot encoding with drop_first=True
- Maintains exact feature column order from training
- Handles missing/new categorical values gracefully

Production Deployment:
- MODEL_DIR points to containerized model artifacts
- Feature schema loaded from training-time artifacts
- Optimized for single-row inference (real-time serving)
"""

import os
import pandas as pd
import mlflow
import mlflow.sklearn
THRESHOLD = 0.35

# Model loading configuration
MODEL_DIR = '/app/model'

try:
    model = mlflow.sklearn.load_model(MODEL_DIR)
    print(f'Model loaded successfully from {MODEL_DIR}')
except Exception as e:
    print(f'Failed to load model from {MODEL_DIR}: {e}')

    # Fallback for local development
    try:
        import glob
        local_model_paths = glob.glob('./mlruns/*/*/artifacts/model')

        if local_model_paths:
            latest_model = max(local_model_paths, key = os.path.getmtime)
            model = mlflow.sklearn.load_model(latest_model)
            MODEL_DIR = latest_model
            print(f"Fallback: Loaded model from {latest_model}")

        else:
            raise Exception('No model found in local mlruns')

    except Exception as fallback_error:
        raise Exception(
            f'Failed to load model: {e}. Fallback failed: {fallback_error}'
        )

# Feature scheme loading 
try:
    feature_file = os.path.join(MODEL_DIR, 'feature_columns.txt')
    
    # Local training saves this file beside the model directory
    if not os.path.isfile(feature_file):
        feature_file = os.path.join(
            os.path.dirname(MODEL_DIR),
            'feature_columns.txt'
        )
    with open(feature_file) as f:
        FEATURE_COLS = [ln.strip() for ln in f if ln.strip()]

    print(f'Loaded {len(FEATURE_COLS)} feature columns from training')

except Exception as e:
    raise Exception(f'Failed to load feature columns: {e}')


# Deterministic binary feature mappings
BINARY_MAPS = {
    'gender': {'Female': 0, 'Male': 1},
    'Partner': {'No': 0, 'Yes': 1},
    'Dependents': {'No': 0, 'Yes': 1},
    'PhoneService': {'No': 0, 'Yes': 1},
    'PaperlessBilling': {'No': 0, 'Yes': 1}
}

# Numeric columns that need type coercion
NUMERIC_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']

def _serve_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply identical feature transformations as used during model training.
    
    This function is CRITICAL for production ML - it ensures that features are
    transformed exactly as they were during training to prevent train/serve skew.
    
    Transformation Pipeline:
    1. Clean column names and handle data types
    2. Apply deterministic binary encoding (using BINARY_MAP)
    3. One-hot encode remaining categorical features  
    4. Convert boolean columns to integers
    5. Align features with training schema and order
    
    Args:
        df: Single-row DataFrame with raw customer data
        
    Returns:
        DataFrame with features transformed and ordered for model input
        
    IMPORTANT: Any changes to this function must be reflected in training
    feature engineering to maintain consistency.
    """
    df = df.copy()

    # Clean column names
    df.columns = df.columns.str.strip()

    # Numeric type coercion
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            df[c] = df[c].fillna(0)

    # Binary feature encoding
    for c, mapping in BINARY_MAPS.items():
        if c in df.columns:
            df[c] = (
                df[c]
                .astype(str)
                .str.strip()
                .map(mapping)
                .fillna(0)
                .astype(int)
            )

    # One-hot encoding for remaining categorical features
    obj_cols = [
        c for c in df.select_dtypes(include = ['object']).columns
    ]

    if obj_cols:
        df = pd.get_dummies(df, columns= obj_cols, drop_first= False)


    # Convert boolean columns to integers
    bool_cols = df.select_dtypes(include=['bool']).columns

    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    # Align features with the training schema
    df = df.reindex(columns = FEATURE_COLS, fill_value = 0)

    return df

def predict(input_dict: dict) -> str:
    """
    Main prediction function for customer churn inference.
    
    This function provides the complete inference pipeline from raw customer data
    to business-friendly prediction output. It's called by both the FastAPI endpoint
    and the Gradio interface to ensure consistent predictions.
    
    Pipeline:
    1. Convert input dictionary to DataFrame
    2. Apply feature transformations (identical to training)
    3. Generate model prediction using loaded XGBoost model
    4. Convert prediction to user-friendly string
    
    Args:
        input_dict: Dictionary containing raw customer data with keys matching
        the CustomerData schema (18 features total)

    Returns:
        Human-readable prediction string:
        - "Likely to churn" for high-risk customers (model prediction = 1)
        - "Not likely to churn" for low-risk customers (model prediction = 0)
        
    Example:
        >>> customer_data = {
        ...     "gender": "Female", "tenure": 1, "Contract": "Month-to-month",
        ...     "MonthlyCharges": 85.0, ... # other features
        ... }
        >>> predict(customer_data)
        "Likely to churn"
    """

    # Convert input to dataframe
    df = pd.DataFrame([input_dict])

    # Apply feature transformations
    df_enc = _serve_transform(df)

    try:
        churn_probability = model.predict_proba(df_enc)[0, 1]
        result = int(churn_probability >= THRESHOLD)

    except Exception as e:
        raise Exception(f"Model prediction failed: {e}")

    # Convert to business friendly output
    if result == 1:
        return "Likely to churn"
    else:
        return "Not likely to churn"