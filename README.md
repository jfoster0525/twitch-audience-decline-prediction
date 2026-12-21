
## Modeling Dataset

The automated collection pipeline accumulated 53,774 observations
across 334 snapshots of a fixed 161-streamer cohort.

After time-series feature engineering and target validation,
the final modeling dataset contained 15,079 eligible observations
across approximately 27 hours of prediction timestamps.

Of these observations, 767 represented audience decline events,
resulting in a positive-class prevalence of 5.09%.

| Dataset | Observations | Decline Events |
|---|---:|---:|
| Training | 6,827 | 373 |
| Validation | 4,093 | 171 |
| Testing | 3,798 | 203 |
| Excluded to prevent target leakage | 361 | — |

Chronological splitting and target-horizon purging were used to
reduce information leakage.

## Model Comparison

Validation results before classification threshold optimization:

| Model | Precision | Recall | F1 | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.0000 | 0.0000 | 0.0000 | 0.0418 | 0.5000 |
| Logistic Regression | 0.0631 | 0.1170 | 0.0820 | 0.0599 | 0.6585 |
| Random Forest | 0.4074 | 0.0643 | 0.1111 | 0.1742 | 0.7597 |
| Gradient Boosting | 0.2400 | 0.0702 | 0.1086 | 0.1212 | 0.7355 |

Random Forest was selected based on its highest validation
average precision.

Classification threshold optimization increased its validation
F1-score from 0.1111 to 0.2714.

## Final Testing Results

| Metric | Result |
|---|---:|
| Selected Threshold | 0.4351 |
| Accuracy | 84.65% |
| Precision | 14.94% |
| Recall | 39.90% |
| F1-Score | 0.2174 |
| Average Precision | 0.1747 |
| ROC-AUC | 0.7349 |

The final model detected 81 of 203 actual audience decline events
during the held-out chronological testing period.

Average precision was approximately 3.27 times the test-set
positive-class prevalence.

Although the model demonstrated predictive ability, its limited
precision and recall indicate that further improvements are
required before practical deployment.

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

### Precision-Recall Curve

![Precision Recall Curve](figures/precision_recall_curve.png)

### ROC Curve

![ROC Curve](figures/roc_curve.png)

## Model Interpretability

Permutation feature importance identified short-term viewership
momentum, stream duration, and language as the strongest
predictors in the expanded validation dataset.

| Predictor | Mean Decrease in Average Precision |
|---|---:|
| Five-minute viewership change | 0.0386 |
| Stream duration | 0.0355 |
| Language | 0.0289 |
| Fifteen-minute viewership change | 0.0240 |
| Baseline viewer group | 0.0213 |

These results describe predictive contributions rather than
causal relationships.

![Feature Importance](figures/feature_importance.png)
