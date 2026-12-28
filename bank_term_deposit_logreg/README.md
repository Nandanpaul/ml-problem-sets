# Term Deposit Subscription Prediction (Logistic Regression)

## Problem
Predict whether a bank customer will subscribe to a term deposit (`yes`/`no`), so that calls can be aimed at likely subscribers.

## Data
Bank Marketing Data Set, `bank-full.csv`: 16 input attributes plus the target `y`, semicolon-separated.
Assignment copy: <https://drive.google.com/file/d/18KwSR9aVTZRNaOVF76VE9USSEkqnYzzQ/view?usp=sharing>

The CSV is **excluded from this repository** . The notebook uses a local copy or downloads it.

- Rows: 45,211 (17 columns)
- Missing values: 0. Duplicate rows: 0
- `unknown` entries: `poutcome` 36,959; `contact` 13,020; `education` 1,857; `job` 288
- Never contacted before (`pdays = -1`): 81.7%
- Class balance: 88.3% `no`, 11.7% `yes`

## Approach
- `unknown` is kept as its own category.
- `pdays = -1` becomes a `contacted_before` flag plus a non-negative day count.
- Stratified 80/20 split. Scaling and one-hot encoding are inside a `Pipeline`, so they are fitted on training data only.
- Four variants compared with 5-fold cross-validation: with/without `duration`, with/without `class_weight='balanced'`.
- A decision threshold is tuned on out-of-fold training predictions.

## The `duration` leakage check
Call length is only known after a call, so it cannot be used to decide whom to call.

- `duration` alone gives ROC-AUC 0.808.
- The subscription rate rises steadily with call length, to about 41% for the longest calls.
- Test ROC-AUC is 0.906 with `duration` and 0.772 without it.

The final model therefore **excludes `duration`**.

## Test results
|             Model                        | Threshold | Accuracy | Precision | Recall | F1    | ROC-AUC |
| With duration (reference only)           | 0.5       | 0.901    | 0.646     | 0.348  | 0.452 | 0.906   |
| With duration, balanced (reference only) | 0.5       | 0.846    | 0.418     | 0.814  | 0.553 | 0.908   |
| No duration                              | 0.5       | 0.893    | 0.664     | 0.180  | 0.283 | 0.772   |
| No duration, balanced                    | 0.5       | 0.756    | 0.267     | 0.624  | 0.374 | 0.772   |
| **No duration, tuned threshold**         | 0.192     | 0.870    | 0.447     | 0.452  | 0.449 | 0.772   |
| Always "no"                              | -         | 0.883    | 0.000     | 0.000  | 0.000 | 0.500   |

![Confusion matrices](outputs/confusion_matrices.png)
![ROC and PR curves](outputs/roc_pr_curves.png)

## Findings
- **Accuracy alone misleads.** Always predicting "no" scores 0.883.
- **Class weighting** raises recall from 0.18 to 0.62 but lowers precision from 0.66 to 0.27. ROC-AUC barely changes, so it mainly shifts the decision point rather than improving the ranking.
- **Threshold tuning** gives the best F1 among the models without `duration`. It finds 478 of 1,058 subscribers with 592 false alarms.
- **Targeting:** calling the top 10%, 20% and 30% of ranked customers reaches 42.1%, 55.6% and 65.0% of subscribers.

The final choice is the model without `duration` at threshold 0.192. If missing a subscriber costs much more than an extra call, the balanced model is a reasonable alternative.

## What drives the prediction
![Coefficients](outputs/coefficients.png)

- **Higher odds:** a successful previous campaign (strongest), contact in March, September, October or December, being retired or a student, and cellular contact.
- **Lower odds:** contact in January, November, August or July, unknown contact type, a failed previous campaign, and having a housing or personal loan.

## Chronological check
Training on the first 80% of rows and testing on the last 20% lowers ROC-AUC from 0.772 to **0.683**. The subscription rate is 6.7% in the earlier rows and 31.6% in the later ones. Performance on future campaigns is likely to be weaker than the random split suggests, so the model should be retrained and monitored.

## Limitations
- Coefficients show association, not cause. Month effects may reflect how campaigns were scheduled.
- `campaign` counts include the last contact, so it may not be fully known in advance.
- The threshold maximises F1, not profit; real call costs were not available.

## How to run
Open `bank_term_deposit_logreg.ipynb` in Google Colab and choose *Run all* (no GPU needed).
