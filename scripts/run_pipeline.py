"""
Runs sequentially: load > validate > preprocess > feature engineering
"""

import os
import sys
import time
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from posthog import project_root
from sklearn.model_selection import train_test_split
from sklearn.metrics import(
    classification_report, precision_score, recall_score, f1_score, roc_auc_score
)
from xgboost import XGBClassifier


# Fix import path for local modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Local modules - core pipeline components
from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.utils.validate_data import validate_telco_data


def main(args):
    """
    Main training pipeline function that orchestrates the complete ML workflow
    """

    # MLflow setup
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')
    )
    mlruns_path = args.mlflow_uri or f"file://{project_root}/mlruns"
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment)

    # MLflow setup
    with mlflow.start_run():
        # Log hyperparameters and configuration
        mlflow.log_param('model', 'xgboost')
        mlflow.log_param('threshold', args.threshold)
        mlflow.log_param('test_size', args.test_size)

        # Stage 1: Data loading and validation
        print('Loading Data')
        df = load_data(args.input)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        # Critical: Data quality validation
        print('Validating data quality with great Expectations...')
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric('data_quality_pass', int(is_valid))

        if not is_valid:
            # Log validation failures for debugging
            import json
            mlflow.log_text(
                json.dumps(failed, indent = 2),
                artifact_file = 'failed_expectations.json'
            )
            raise ValueError(
                f"Data quality check failed. Issues: {failed}"
            )
        else:
            print('Data validation passed. Logged to MLflow')


        # stage 2: Data preprocessing
        print('Preprocessing Data')
        df = preprocess_data(df)

        # save processed dataset
        processed_path = os.path.join(
            project_root, 'data', 'processed', 'telco_churn_processed.csv'
        )
        os.makedirs(os.path.dirname(processed_path), exist_ok = True)
        df.to_csv(processed_path, index=False)
        print(
            f"Processed dataset saved to {processed_path} | shape: {df.shape}"
        )

        # Stage 3: Feature Engineering
        print('Building Features...')
        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")

        # Apply feature engineering transformations
        df_enc = build_features(df, target_col=target)

        # Convert Boolean columns to integers
        for c in df_enc.select_dtypes(include=['bool']).columns:
            df_enc[c] = df_enc[c].astype(int)

        print(f"Feature engineering completed: {df_enc.shape[1]} features")

        # Critical = Save feature metadata for serving consistency
        import json, joblib
        artifacts_dir = os.path.join(project_root, 'artifacts')
        os.makedirs(artifacts_dir, exist_ok=True)

        # Get feature columns (exclude target)
        feature_cols = list(df_enc.drop(columns=[target]).columns)

        # Save locally for development serving
        with open(os.path.join(artifacts_dir, 'feature-columns.json'), 'w') as f:
            json.dump(feature_cols, f)

        # Log to MLflow for production serving
        mlflow.log_text('\n'.join(feature_cols), artifact_file='feature_columns.txt')

        # save preprocessing artifacts for serving pipeline
        preprocessing_artifact = {
            'feature_columns': feature_cols,
            'target': target
        }

        joblib.dump(
            preprocessing_artifact,
            os.path.join(artifacts_dir, 'preprocessing.pkl')
        )

        mlflow.log_artifact(
            os.path.join(artifacts_dir, 'preprocessing.pkl')
        )

        print(f'Saved {len(feature_cols)} feature columns for serving consistency')

        # Stage 4: Train/Test split
        print('Splitting data...')
        X = df_enc.drop(columns=[target])
        y = df_enc[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=args.test_size,
            stratify= y,
            random_state= 42
        )
        print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

        # Critical = Handle class imbalance
        scale_pos_weight = (y_train == 0).sum() /(y_train == 1).sum()
        print(f" Class imbalance ratio: {scale_pos_weight:.2f} (applied to positive class)")

        # Stage 5: Model training with optimized hyperparameters
        print('Training XGBoost model...')

        model = XGBClassifier(
            # Tree structure parameter
            n_estimators = 301,
            learning_rate = 0.034,
            max_depth = 7,

            # Regularization parameters
            subsample = 0.95,
            colsample_bytree = 0.98,

            # Performance parameters
            n_jobs = -1,
            random_state = 42,
            eval_metric = 'logloss',

            # Handle class imbalance
            scale_pos_weight = scale_pos_weight
        )

        # Train model track training time
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        mlflow.log_metric('train_time', train_time)
        print(f"Model trained in {train_time:.2f} seconds")

        # Stage 6: Model evaluation
        print('Evaluating model performance...')

        # Generate predictions and track inference time
        t1 = time.time()
        proba = model.predict_proba(X_test)[:, 1]

        # Apply classification threshold
        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric('pred_time', pred_time)

        # Calculate evaluation metrics
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba)

        # Log metrics
        mlflow.log_metric('Precision', precision)
        mlflow.log_metric('recall', recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric('roc_auc', roc_auc)

        print(f"Model Performance")
        print(f"Precision: {precision:.3f} | Recall: {recall:.3f}")
        print(f" F1 score: {f1:.3f} | ROC AUC: {roc_auc:.3f}")

        # Stage: 7 Model serialization and logging
        print('Saving model to MLFLOW...')

        mlflow.sklearn.log_model(
            model,
            artifact_path='model'
        )
        print('Model saved to mlflow for serving pipeline')

        # Final performance summary
        print(f"\nPerformance Summary:")
        print(f"Training time: {train_time:.2f}s")
        print(f"Inference time: {pred_time:.4f}s")
        print(f"Samples per second: {len(X_test)/pred_time:.0f}")

        print(f"\n Detailed Classification Report:")
        print(classification_report(y_test, y_pred, digits=3))

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Run churn pipeline with XGBoost + MLflow'
    )

    p.add_argument(
        '--input', type = str, required=True,
        help = 'path to csv (e.g., data/raw/telco-customer-churn.csv)'
    )
    p.add_argument('--target', type= str, default= 'Churn')
    p.add_argument('--threshold', type= float, default= 0.35)
    p.add_argument('--test_size', type= float, default= 0.2)
    p.add_argument('--experiment', type = str, default= 'Telco churn')
    p.add_argument(
        '--mlflow_uri', type= str, default= None,
        help = 'override MLflow tracking URI, else uses project_root/mlruns'
    )

    args = p.parse_args()
    main(args)

