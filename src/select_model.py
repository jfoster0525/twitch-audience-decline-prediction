import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_auc_score
)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from split_data import load_modeling_data, chronological_split

from preprocessing import (
    create_preprocessor,
    feature_columns,
    target_column
)

from train_tree_models import create_tree_models


def optimize_threshold(y_true, probabilities):
    """Select the validation threshold maximizing F1-score."""

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # Align precision and recall values with available thresholds
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate F1-score safely across all candidate thresholds
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )

    threshold_results = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_scores
    })

    # Prioritize precision when multiple thresholds share an F1-score
    best_result = threshold_results.sort_values(
        ["f1_score", "precision"],
        ascending=False
    ).iloc[0]

    return best_result


def select_best_model(train, validation):
    """Compare models and select a threshold using validation data."""

    X_train = train[feature_columns]
    y_train = train[target_column]

    X_validation = validation[feature_columns]
    y_validation = validation[target_column]

    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both datasets must contain both target classes.")

    logistic_model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    random_forest, gradient_boosting = create_tree_models()

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest,
        "Gradient Boosting": gradient_boosting
    }

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    results = []

    for model_name, model in models.items():

        # Apply model-specific class imbalance handling
        if model_name == "Gradient Boosting":
            model.fit(
                X_train,
                y_train,
                classifier__sample_weight=sample_weights
            )
        else:
            model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_validation)[:, 1]

        # Optimize the classification threshold on validation data
        threshold_result = optimize_threshold(
            y_validation,
            probabilities
        )

        results.append({
            "model": model_name,
            "average_precision": average_precision_score(
                y_validation,
                probabilities
            ),
            "roc_auc": roc_auc_score(
                y_validation,
                probabilities
            ),
            **threshold_result.to_dict()
        })

    # Rank models using threshold-independent average precision
    comparison = pd.DataFrame(results).sort_values(
        "average_precision",
        ascending=False
    )

    best_result = comparison.iloc[0]
    best_model = models[best_result["model"]]

    return best_model, best_result, comparison


if __name__ == "__main__":

    features = load_modeling_data()
    train, validation, test = chronological_split(features)

    best_model, best_result, comparison = select_best_model(
        train,
        validation
    )

    print("\nOptimized model comparison:")
    print(comparison.round(4).to_string(index=False))

    print("\nSelected model:")
    print(best_result["model"])

    print("\nSelected classification threshold:")
    print(round(best_result["threshold"], 4))