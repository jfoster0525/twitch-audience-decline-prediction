import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

from split_data import (
    load_modeling_data,
    chronological_split,
    project_root
)

from preprocessing import feature_columns, target_column
from select_model import select_best_model


if __name__ == "__main__":

    # Load the finalized dataset and reproduce chronological splits
    features = load_modeling_data()
    train, validation, test = chronological_split(features)

    # Select the model and threshold without accessing testing labels
    best_model, best_result, comparison = select_best_model(
        train,
        validation
    )

    threshold = float(best_result["threshold"])

    X_test = test[feature_columns]
    y_test = test[target_column]

    if y_test.nunique() != 2:
        raise ValueError("Testing data must contain both target classes.")

    # Apply the classification threshold selected during validation
    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Evaluate generalization to unseen chronological observations
    test_results = {
        "model": best_result["model"],
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "average_precision": average_precision_score(
            y_test,
            probabilities
        ),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    print("\nFinal testing performance:")
    print(pd.DataFrame([test_results]).round(4).to_string(index=False))

    print("\nTesting confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nTesting target prevalence:")
    print(round(y_test.mean(), 4))

    # Preserve test predictions for subsequent visualizations
    test_predictions = test[[
        "streamer_id",
        "stream_id",
        "snapshot_time",
        "viewer_group",
        "audience_decline"
    ]].copy()

    test_predictions["predicted_score"] = probabilities
    test_predictions["predicted_decline"] = predictions

    predictions_path = (
        project_root / "data" / "processed" / "test_predictions.csv"
    )

    test_predictions.to_csv(predictions_path, index=False)

    # Save the fitted model with its selected threshold and feature schema
    model_path = project_root / "models" / "final_model.joblib"

    joblib.dump({
        "model": best_model,
        "model_name": best_result["model"],
        "threshold": threshold,
        "feature_columns": feature_columns
    }, model_path)

    print(f"\nModel saved to: {model_path}")
    print(f"Test predictions saved to: {predictions_path}")

# Findings:
# Random Forest achieved a test ROC-AUC of 0.7349 and average
# precision of 0.1747 across 3,798 testing observations.
# Average precision exceeded the test prevalence by approximately 3.27 times.
# The model detected 81 of 203 actual decline events while generating 461 false positives.
# Expanded chronological testing demonstrated predictive signal,
# but also highlighted limited precision and recall.