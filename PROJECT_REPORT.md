# Project Report: Multi-Model Classification & Comparative Analysis
## Web Phishing Detection

> Complete the result-dependent sections after running `python main.py`. Do not insert guessed accuracy values.

## 1. Problem statement
The task is binary classification of website records into legitimate (`0`) and phishing (`1`) classes. The aim is to compare four required model families using the same training/testing split.

## 2. Dataset
The course project brief describes the selected Web Page Phishing Detection dataset as 11,430 URL records with 87 engineered features and an equal number of legitimate and phishing examples. The expected target column is `status`.

## 3. Data inspection and preparation
The program uses Pandas to inspect data types, shape, missing values, duplicate records, and class distribution. Exact duplicate rows are removed. The raw `url` column is removed from the feature matrix because it is an identifier rather than one of the engineered tabular features.

The dataset is split into 80% training and 20% testing data using `random_state=42` and stratification. Imputation, categorical encoding, and scaling are placed inside scikit-learn pipelines. Therefore, transformers are fitted on the training partition and then applied to the test partition, reducing data leakage.

## 4. Exploratory data analysis
The program saves:
1. `01_class_distribution.png`
2. `02_correlation_heatmap.png`
3. `03_feature_distribution.png`
4. `outlier_summary.csv`

Outliers are reported using the IQR rule. They are not automatically removed because unusual URL-related feature values may be meaningful signals.

## 5. Models
- Logistic Regression (scaled)
- Logistic Regression (unscaled)
- K-Nearest Neighbors (`k=5`)
- K-Nearest Neighbors (`k=9`)
- Decision Tree
- Random Forest

The extra Logistic Regression and KNN runs are used to compare the effect of scaling and the choice of `k`.

## 6. Evaluation
All models use the same test set. The program calculates:
- Accuracy
- Precision
- Recall
- F1-score
- Training accuracy
- Confusion matrix

For this project, phishing is the positive class. Recall measures the proportion of actual phishing records detected. A false negative is a phishing record predicted as legitimate. Precision measures the proportion of records predicted as phishing that are actually phishing.

## 7. Results table
After running the project, copy the values from `outputs/model_comparison.csv` into this section.

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Scaled) | — | — | — | — | — |
| Logistic Regression (Unscaled) | — | — | — | — | — |
| KNN (k=5) | — | — | — | — | — |
| KNN (k=9) | — | — | — | — | — |
| Decision Tree | — | — | — | — | — |
| Random Forest | — | — | — | — | — |

## 8. Comparative analysis — complete from actual outputs
1. **Best overall model:** State which model has the highest test F1-score and quote its actual score.
2. **Recall priority:** If the aim is to miss fewer phishing websites, compare the recall values. Explain the false-negative trade-off.
3. **Precision priority:** If the aim is to reduce legitimate websites being incorrectly blocked, compare precision values.
4. **Overfitting:** Compare each model's training accuracy with test accuracy. A large gap can indicate overfitting.
5. **Scaling:** Compare scaled and unscaled Logistic Regression. Explain whether scaling changed the results. KNN uses scaling because it relies on distances.
6. **Tree vs. ensemble:** Compare Decision Tree and Random Forest. Discuss whether the forest improves test performance and whether the single tree has a larger train/test gap.

## 9. Conclusion
Write a short conclusion only after examining the generated table and confusion matrices. Mention the best model for the chosen metric and acknowledge that this dataset-based comparison is not a live security guarantee.
