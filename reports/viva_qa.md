# Viva / Instructor Q&A Guide

- **What is Customer Churn Prediction?** Predicting whether a customer will cancel/leave a service or stay.
- **Why Binary Classification?** The target outcome has two states: Stay (`0`) or Churn (`1`).
- **Why use Pipelines and ColumnTransformer?** They prevent data leakage, keep preprocessing reproducible across train/test/inference, and handle numeric and categorical columns cleanly.
- **Why is Recall critical in churn prediction?** Missing an actual churner (`False Negative`) means losing revenue without attempting retention; balancing Recall, Precision, F1, and ROC-AUC is essential.
- **What is the difference between Training and Testing data?** Training data fits model parameters; unseen testing data evaluates generalization.
