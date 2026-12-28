# Problem Set 01: Chest X-ray Classification (PyTorch)

## Objective
Classify paediatric chest X-rays as NORMAL or PNEUMONIA using a CNN.

## Data
- Source: (https://drive.google.com/file/d/1219EeGE1XTJVXYaulynJSa3BXGsbNCLx/view?usp=sharing) (5,863 paediatric chest X-ray JPEGs organized into `train`, `val` and `test`, each with `NORMAL` and `PNEUMONIA` subfolders).
- Images are not included in this repository.
- To reproduce in Google Colab: download/copy the dataset into your Google Drive at `MyDrive/Archive` (or update the dataset path variable in the notebook) before running.

## Approach and methodology
- Merged `train` + `val` and re-split about 80/20, grouped by patient ID from the file name. `test` is untouched.
- Padded to square, resized to 224x224, ImageNet normalisation.
- Augmentation: small rotation, shift, scale, brightness and contrast. No horizontal flip.
- Weighted binary cross-entropy for class imbalance.
- Models: a 4-block CNN from scratch, and pretrained DenseNet121 (head first, then last block).
- AdamW, learning-rate reduction and early stopping on validation AUC.
- Model and threshold chosen on validation data.

## Results
| Model       | Val accuracy | Test accuracy | Sensitivity | Specificity | Test AUC |
| Custom CNN  |    0.9800    |    0.8397     |    0.9949   |    0.5812   |  0.9506  |
| DenseNet121 |    0.9734    |    0.8734     |    0.9923   |    0.6752   |  0.9531  |

Saved raw evaluation metrics are available in [`xray_results.csv`](xray_results.csv).

![Custom CNN Confusion Matrix](assets/custom_cnn_confusion_matrix.png)
![DenseNet121 Confusion Matrix](assets/densenet121_confusion_matrix.png)


## Findings
DenseNet121 performed better overall on the test set, with higher accuracy (0.8734 vs. 0.8397), higher specificity (0.6752 vs. 0.5812) and slightly higher ROC-AUC (0.9531 vs. 0.9506), even though the Custom CNN edged it out slightly on validation metrics. Both models had very high sensitivity (>0.99) but lower specificity, meaning false positives (normal X-rays flagged as pneumonia) were much more common than missed pneumonia cases—for instance, the Custom CNN test confusion matrix shows 136 true negatives and 98 false positives on NORMAL scans. Both models also dropped from ~0.97-0.98 validation accuracy to ~0.84-0.87 test accuracy, pointing to a domain or threshold gap on the untouched test split.

## Limitations
One source hospital, young children only, patient IDs inferred from file names. Not for clinical use.

## How to run
Open `chest_xray_pytorch.ipynb` in Colab, select a T4 GPU and choose Run all.
