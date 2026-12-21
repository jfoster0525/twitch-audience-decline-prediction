import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from split_data import load_modeling_data, chronological_split

from preprocessing import (
    create_preprocessor,
    feature_columns,
    target_column
)

from train_baseline import evaluate_model


def create_tree_models():
    """Construct tree-based classification pipelines."""

    # Restrict tree complexity to reduce overfitting
    random_forest = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Use shallow trees and a conservative learning rate
    gradient_boosting = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=10,
            random_state=42
        ))
    ])

    return random_forest, gradient_boosting


if __name__ == "__main__":

    # Preserve the same chronological split used by the baseline models
    features = load_modeling_data()
    train, validation, test = chronological_split(features)

    X_train = train[feature_columns]
    y_train = train[target_column]

    X_validation = validation[feature_columns]
    y_validation = validation[target_column]

    random_forest, gradient_boosting = create_tree_models()

    # Calculate sample weights to address target class imbalance
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    # Train both models exclusively on training observations
    random_forest.fit(X_train, y_train)

    gradient_boosting.fit(
        X_train,
        y_train,
        classifier__sample_weight=sample_weights
    )

    # Evaluate both models on the same validation dataset
    results = [
        evaluate_model(
            random_forest,
            X_validation,
            y_validation,
            "Random Forest"
        ),
        evaluate_model(
            gradient_boosting,
            X_validation,
            y_validation,
            "Gradient Boosting"
        )
    ]

    print("\nValidation performance:")
    print(pd.DataFrame(results).round(4).to_string(index=False))

# Findings:
# Random forest achieved the highest validation average precision
# at 0.1742, compared with 0.1212 for gradient boosting.
# At the default threshold, random forest achieved higher precision
# but low recall, motivating classification threshold optimization.