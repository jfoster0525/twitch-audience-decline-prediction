import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from split_data import load_modeling_data, chronological_split

from preprocessing import (
    create_preprocessor,
    feature_columns,
    target_column
)


def evaluate_model(model, X, y, model_name):
    """Evaluate classification performance using multiple metrics."""

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Assess performance beyond accuracy due to class imbalance
    results = {
        "model": model_name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "average_precision": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities)
    }

    print(f"\n{model_name} confusion matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    return results


if __name__ == "__main__":

    # Load and chronologically split the modeling dataset
    features = load_modeling_data()
    train, validation, test = chronological_split(features)

    X_train = train[feature_columns]
    y_train = train[target_column]

    X_validation = validation[feature_columns]
    y_validation = validation[target_column]

    # Verify that both datasets contain both target classes
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError(
            "Training and validation must contain both target classes."
        )

    # Establish a majority-class performance benchmark
    dummy_model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior"))
    ])

    # Use balanced class weights to address rare decline events
    logistic_model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    # Fit models exclusively on training observations
    dummy_model.fit(X_train, y_train)
    logistic_model.fit(X_train, y_train)

    # Compare models using the chronological validation dataset
    results = [
        evaluate_model(
            dummy_model,
            X_validation,
            y_validation,
            "Dummy Classifier"
        ),
        evaluate_model(
            logistic_model,
            X_validation,
            y_validation,
            "Logistic Regression"
        )
    ]

    print("\nValidation performance:")
    print(pd.DataFrame(results).round(4).to_string(index=False))

# Findings:
# Logistic regression achieved a ROC-AUC of 0.7824 and average
# precision of 0.2492, outperforming the majority-class baseline.
# The model detected 56.25% of actual decline events, although
# low precision indicated a substantial false-positive rate.
# Results are preliminary due to the limited validation period.