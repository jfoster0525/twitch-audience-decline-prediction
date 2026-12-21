from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from split_data import load_modeling_data, chronological_split


# Define numeric predictors
numeric_features = [
    "viewer_count",
    "stream_duration_minutes",
    "viewers_5m_ago",
    "viewers_15m_ago",
    "viewer_change_5m_pct",
    "viewer_change_15m_pct",
    "rolling_avg_viewers",
    "rolling_viewer_volatility",
    "hour_utc",
    "day_of_week"
]

# Define categorical predictors
categorical_features = [
    "viewer_group",
    "game_name",
    "language"
]

feature_columns = numeric_features + categorical_features

target_column = "audience_decline"


def create_preprocessor():
    """Construct reusable numeric and categorical preprocessing pipelines."""

    # Impute missing numeric values and standardize feature scales
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Impute missing categories and encode categorical predictors
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=5
        ))
    ])

    # Apply the appropriate transformations to each feature type
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


if __name__ == "__main__":

    features = load_modeling_data()

    train, validation, test = chronological_split(features)

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]

    preprocessor = create_preprocessor()

    # Learn preprocessing parameters exclusively from training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the same learned transformations to validation data
    X_validation_processed = preprocessor.transform(X_validation)

    print("\nOriginal training dimensions:")
    print(X_train.shape)

    print("\nProcessed training dimensions:")
    print(X_train_processed.shape)

    print("\nProcessed validation dimensions:")
    print(X_validation_processed.shape)

    print("\nEncoded feature names:")
    print(preprocessor.get_feature_names_out())