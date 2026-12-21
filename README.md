
# Twitch Audience Decline Prediction

## Project Overview

This project develops an end-to-end data science pipeline for predicting short-term audience decline in Twitch livestreams.

Using the Twitch Helix API, the pipeline automatically collects
longitudinal viewership data, validates observations, stores them
in DuckDB, engineers time-series features, and trains machine
learning classification models.

## Research Question

Can historical and current livestream characteristics predict a
decline of at least 15% in concurrent viewership within the next
15 minutes?

## Technologies

- Python
- SQL
- DuckDB
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- REST APIs
- Git and GitHub

## Data Collection

A fixed cohort of 161 Twitch streamers was selected using
stratified sampling based on initial concurrent viewership.

| Viewer Group | Streamers |
|---|---:|
| Small | 50 |
| Medium | 50 |
| Large | 50 |
| Major | 11 |
| Total | 161 |

The automated pipeline collects observations every five minutes
and preserves all cohort members, including streamers whose
live streams are not returned by the API.

Missing stream observations are distinguished from genuine
zero-viewer observations.

## Project Pipeline

1. Twitch API authentication and batch data retrieval
2. Stratified streamer sampling
3. Automated longitudinal data collection
4. Data validation and DuckDB storage
5. SQL exploratory analysis
6. Time-series feature and target engineering
7. Chronological dataset splitting
8. Machine learning preprocessing
9. Model training and comparison
10. Classification threshold optimization
11. Final testing and model interpretation

## Feature Engineering

Predictors include:

- Current viewer count
- Stream duration
- Historical viewer counts
- Five-minute viewership percentage change
- Fifteen-minute viewership percentage change
- Rolling average viewership
- Rolling viewership volatility
- Baseline viewer group
- Streaming category
- Language
- Temporal characteristics

The binary prediction target identifies whether concurrent
viewership declines by at least 15% during the following
approximately 15 minutes of the same broadcast.

## Modeling Dataset

The evaluated dataset contained 2,893 observations across
approximately four hours and ten minutes of prediction timestamps.

| Dataset | Observations |
|---|---:|
| Training | 1,839 |
| Validation | 342 |
| Testing | 427 |
| Excluded to prevent target leakage | 285 |

Chronological splitting was used instead of random splitting.
Observations whose target horizons crossed dataset boundaries
were excluded to reduce information leakage.

## Model Comparison

The following results were obtained using the validation dataset
before classification threshold optimization.

| Model | Precision | Recall | F1 | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.0000 | 0.0000 | 0.0000 | 0.0468 | 0.5000 |
| Logistic Regression | 0.0978 | 0.5625 | 0.1667 | 0.2492 | 0.7824 |
| Random Forest | 0.1818 | 0.3750 | 0.2449 | 0.3687 | 0.8729 |
| Gradient Boosting | 0.1644 | 0.7500 | 0.2697 | 0.2761 | 0.8779 |

Random Forest was selected based on its highest validation
average precision.

Classification threshold optimization increased its validation
F1-score from 0.2449 to 0.3548.

## Final Testing Results

| Metric | Result |
|---|---:|
| Selected Threshold | 0.4505 |
| Accuracy | 81.73% |
| Precision | 12.94% |
| Recall | 73.33% |
| F1-Score | 0.2200 |
| Average Precision | 0.1389 |
| ROC-AUC | 0.8426 |

The final model detected 11 of 15 audience decline events in
the chronological testing dataset.

Average precision was approximately 3.96 times the test-set
positive-class prevalence.

However, the model produced 74 false positives, demonstrating
the need for improved precision and additional evaluation.

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

### Precision-Recall Curve

![Precision Recall Curve](figures/precision_recall_curve.png)

### ROC Curve

![ROC Curve](figures/roc_curve.png)

## Model Interpretability

Permutation feature importance was evaluated on the validation
dataset using average precision.

Five-minute viewership percentage change was the most influential
predictor, followed by language and historical viewership features.

![Feature Importance](figures/feature_importance.png)

## Exploratory Analysis

![Audience Decline by Group](figures/decline_by_group.png)

![Viewership Momentum](figures/viewer_momentum.png)

## Repository Structure

```text
Twitch Viewer Churn Prediction/
├── data/
│   ├── raw/
│   └── processed/
├── figures/
├── models/
├── notebooks/
├── sql/
├── src/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Reproduction

Create a Python virtual environment and install dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the required local data and model directories.

```powershell
New-Item -ItemType Directory -Force -Path data/raw,data/processed,models
```

Create a `.env` file containing your Twitch API credentials.

```dotenv
TWITCH_CLIENT_ID=your_client_id
TWITCH_CLIENT_SECRET=your_client_secret
```

Initialize the cohort once and start automated data collection.

```powershell
python src/collect_data.py
python src/run_collector.py
```

After collecting sufficient data, stop the collector and execute
the modeling pipeline.

```powershell
python src/prepare_model_data.py
python src/split_data.py
python src/train_baseline.py
python src/train_tree_models.py
python src/select_model.py
python src/evaluate_final_model.py
python src/visualize_results.py
python src/feature_importance.py
python src/visualize_data.py
```

Collected datasets, API credentials, and serialized models are
excluded from the repository.

## Limitations and Future Improvements

- The collection period was relatively short.
- Target classes were substantially imbalanced.
- Repeated observations within broadcasts are not independent.
- Enrollment from active streams introduces sampling bias.
- Broadcasts without valid future observations are excluded.
- Prediction concerns aggregate audience decline rather than
  individual viewer churn.
- Additional out-of-time testing is required to assess generalization.

Future improvements may include longer collection periods,
additional historical data sources, probability calibration,
and more advanced time-series modeling techniques.

## Author

Jake Foster | Villanova University
