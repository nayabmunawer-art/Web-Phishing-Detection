# Multi-Model Classification & Comparative Analysis
## Web Phishing Detection

### Problem
This project compares machine-learning classifiers that label a website record as:
- `0` = Legitimate
- `1` = Phishing

The selected Web Page Phishing Detection dataset is described in the course project brief as containing 11,430 records, 87 engineered features, and an evenly split target class distribution. The expected CSV is `dataset_phishing.csv`, with target column `status`.

### Project structure
```text
PAI_Phishing_Classification_Project/
├── data/
│   └── dataset_phishing.csv   # add the downloaded dataset here
├── outputs/                   # generated plots and result files
├── dataset_manager.py
├── visualizer.py
├── model_benchmark.py
├── main.py
├── PAI_Project.ipynb
├── requirements.txt
└── README.md
```

### Setup
Use Python 3.10 or later.

```bash
python -m venv .venv
```

Activate the environment, then install packages:

```bash
pip install -r requirements.txt
```

### Dataset setup
Download the **Web Page Phishing Detection Dataset** selected for this project from the course-approved Kaggle dataset page:

https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset

Place the CSV named `dataset_phishing.csv` inside the `data` folder. The expected target column is `status` with labels `legitimate` and `phishing` (or numeric 0 and 1). If the downloaded file uses a different filename or target column, update the path or `target_column` in `main.py` after checking the CSV headers.

### Run
From the project root:

```bash
python main.py
```

Or open `PAI_Project.ipynb` in Jupyter and run the cells from top to bottom.

### What the program does
1. Loads the CSV with Pandas and inspects shape, data types, missing values, duplicates, and class distribution.
2. Removes exact duplicate records and drops the raw `url` identifier from model features.
3. Splits the data once using `test_size=0.20`, `random_state=42`, and stratification.
4. Builds preprocessing pipelines. Imputation, encoding, and scaling are fitted only on training data because preprocessing is inside each scikit-learn Pipeline.
5. Trains and compares:
   - Logistic Regression with scaling
   - Logistic Regression without scaling
   - KNN with k=5
   - KNN with k=9
   - Decision Tree
   - Random Forest
6. Reports accuracy, precision, recall, F1-score, and training accuracy.
7. Saves EDA plots, confusion matrices, comparison charts, outlier summary, model comparison CSV, and Random Forest feature importance in `outputs/`.

### Important interpretation
Phishing is treated as the positive class (`1`). In this context, recall is especially important because a false negative means a phishing website was classified as legitimate. Precision is also important because a false positive means a legitimate website was flagged as phishing.

Do not claim a model is best before running the code on the selected dataset. Use the generated `outputs/model_comparison.csv` and confusion matrices to write the final evidence-based conclusion.

### Academic note
This is a coursework model using pre-extracted dataset features. It is not a live browser protection tool and should not be treated as a guarantee that a website is safe.
