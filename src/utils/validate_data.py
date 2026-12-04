import great_expectations as ge
from typing import Tuple, List
import pandas as pd

def validate_telco_data(df) -> Tuple[bool, List[str]]:
    """
    Comprenensive data validate for Telco customer churn
    dataset using Great Expectations.
    
    This function implements critical data quality checks that must pass before
    model training.
    It validates data integrity, business logic constraints, and statistical
    properties that the ML model expects
    """

    print('Starting data validation with Great Expect...')

    # convert pandas DataFrame to Great Expectations Dataset
    validation_df = df.copy()
    validation_df["TotalCharges"] = pd.to_numeric(
        validation_df["TotalCharges"], errors="coerce"
    )
    ge_df = ge.dataset.PandasDataset(validation_df)

    # schema validation - essential columns
    print("Validating schema and required columns...")

    # Customer identifier
    ge_df.expect_column_to_exist('customerID')
    ge_df.expect_column_values_to_not_be_null('customerID')

    # Core demographic features
    ge_df.expect_column_to_exist('gender')
    ge_df.expect_column_to_exist('Partner')
    ge_df.expect_column_to_exist('Dependents')

    # Service features
    ge_df.expect_column_to_exist('PhoneService')
    ge_df.expect_column_to_exist('InternetService')
    ge_df.expect_column_to_exist('Contract')

    # Financial features
    ge_df.expect_column_to_exist('tenure')
    ge_df.expect_column_to_exist('MonthlyCharges')
    ge_df.expect_column_to_exist('TotalCharges')

    # Business logic validation
    print('Validating business logic constraints...')

    # Gender must be one the expected values 
    ge_df.expect_column_values_to_be_in_set('gender', ['Male', 'Female'])

    # Yes/No fields
    ge_df.expect_column_values_to_be_in_set('Partner', ['Yes', 'No'])
    ge_df.expect_column_values_to_be_in_set('Dependents', ['Yes', 'No'])
    ge_df.expect_column_values_to_be_in_set('PhoneService', ['Yes', 'No'])

    # Contract type
    ge_df.expect_column_values_to_be_in_set(
        'Contract',
        ['Month-to-month', 'One year', 'Two year']
    )

    # Internet service types
    ge_df.expect_column_values_to_be_in_set(
        'InternetService',
        ['DSL', 'Fiber optic', 'No']
    )

    # Numeric range validation
    print('Validating numeric range and business constraints...')

    # Tenure must be non-negative
    ge_df.expect_column_values_to_be_between('tenure', min_value = 0)

    # Monthly charges must be positive
    ge_df.expect_column_values_to_be_between('MonthlyCharges', min_value = 0)

    # Total charges should be non-negative
    ge_df.expect_column_values_to_be_between('TotalCharges', min_value = 0)

    # Statistical validation
    print('Validating statistical properties...')

    # Tenure should be reasonable
    ge_df.expect_column_values_to_be_between(
        'tenure', min_value = 0, max_value = 120
    )

    # Monthly charges should be within a reasonable range
    ge_df.expect_column_values_to_be_between(
        'MonthlyCharges', min_value = 0, max_value = 200
    )

    # No missing values in critical numeric features
    ge_df.expect_column_values_to_not_be_null('tenure')
    ge_df.expect_column_values_to_not_be_null('MonthlyCharges')

    # Data consistency checks
    print('Validating data consistency...')

    ge_df.expect_column_pair_values_A_to_be_greater_than_B(
        column_A = 'TotalCharges',
        column_B = 'MonthlyCharges',
        or_equal = True,
        mostly = 0.95
    )

    # Run validation suite
    print('Running complete validation...')
    results = ge_df.validate()

    # Extract failed expectations
    failed_expectations = []
    for r in results['results']:
        if not r['success']:
            expectation_type = r['expectation_config']['expectation_type']
            failed_expectations.append(expectation_type)

    # Print validation summary
    total_checks = len(results['results'])
    passed_checks = sum(1 for r in results['results'] if r['success'])
    failed_checks = total_checks - passed_checks

    if results['success']:
        print(f"Data validation PASSED: {passed_checks}/{total_checks} checks successful")

    else:
        print(f"Data validation FAILED: {failed_checks}/{total_checks} checks failed")
        print(f"Failed expections: {failed_expectations}")

    return results['success'], failed_expectations
