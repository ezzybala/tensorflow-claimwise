
# Initial Data Exploration – ClaimWise

## 1. Dataset Overview

The project uses the French Motor Third-Party
Liability dataset (freMTPL2).

| Dataset | Records | Columns |
|---|---:|---:|
| Frequency | 678,013 | 12 |
| Severity | 26,639 | 2 |

The frequency dataset contains policy-level
information, while the severity dataset contains
individual claim amounts.

## 2. Target Variable Analysis

The target variable is ClaimAmount.

Initial observations:

- Mean: 2,278.54
- Median: 1,172.00
- Standard deviation: 29,297.48
- Minimum: 1.00
- Maximum: 4,075,400.56

The difference between the mean and median,
alongside the large standard deviation, suggests
a heavily right-skewed target distribution.

This requires further investigation before selecting
the model's loss function and training strategy.

## 3. Data Quality Findings

A comparison between ClaimNb and the number of
individual severity records identified 9,117
policies with discrepancies.

Further investigation is required to understand
the source of these differences.

## 4. Initial Engineering Considerations

- Investigate extreme numerical values.
- Analyse the target distribution.
- Examine categorical feature distributions.
- Investigate policy-level claim-count discrepancies.
- Prevent target leakage.
- Apply appropriate numerical scaling.
- Use policy-grouped data splitting.

## 5. Next Steps

Complete data quality analysis, feature engineering
and preprocessing before developing the TensorFlow
neural network.
