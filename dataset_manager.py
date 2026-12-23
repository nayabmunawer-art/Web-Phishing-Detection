from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DataSetManager:
    """Loads, inspects, splits, and prepares the phishing dataset."""

    def __init__(self, file_path="data/dataset_phishing.csv", target_column="status",
                 test_size=0.20, random_state=42):
        self.file_path = Path(file_path)
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.numeric_features = []
        self.categorical_features = []

    def load_data(self):
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}\n"
                "Download the selected Web Page Phishing Detection dataset and place "
                "dataset_phishing.csv inside the project's data folder."
            )

        self.data = pd.read_csv(self.file_path)

        if self.target_column not in self.data.columns:
            raise ValueError(
                f"Target column '{self.target_column}' was not found. "
                f"Available columns: {list(self.data.columns)}"
            )

        before = len(self.data)
        self.data = self.data.drop_duplicates().reset_index(drop=True)
        removed = before - len(self.data)
        print(f"Loaded shape: {self.data.shape}")
        print(f"Exact duplicate rows removed: {removed}")
        return self.data

    def inspect_data(self):
        if self.data is None:
            raise ValueError("Load the dataset before inspection.")

        print("\n--- Dataset information ---")
        print(self.data.info())
        print("\n--- First five rows ---")
        print(self.data.head())
        print("\n--- Missing values (top 20) ---")
        print(self.data.isnull().sum().sort_values(ascending=False).head(20))
        print("\n--- Class distribution ---")
        print(self.data[self.target_column].value_counts(dropna=False))
        print("\n--- Duplicate rows remaining ---")
        print(self.data.duplicated().sum())

    def _encode_target(self, target):
        if target.isna().any():
            raise ValueError("Target column contains missing values. Resolve them first.")

        if pd.api.types.is_numeric_dtype(target):
            values = set(target.unique())
            if values.issubset({0, 1, 0.0, 1.0}):
                return target.astype(int)
            raise ValueError(f"Numeric target must contain only 0 and 1. Found: {values}")

        labels = target.astype(str).str.strip().str.lower()
        mapping = {
            "legitimate": 0, "legit": 0, "benign": 0, "safe": 0,
            "phishing": 1, "phish": 1, "malicious": 1
        }
        unknown = sorted(set(labels.unique()) - set(mapping))
        if unknown:
            raise ValueError(
                f"Unknown target labels: {unknown}. Expected legitimate/phishing "
                "or numeric 0/1. Update _encode_target only after checking the dataset."
            )
        return labels.map(mapping).astype(int)

    def split_data(self):
        if self.data is None:
            self.load_data()

        y = self._encode_target(self.data[self.target_column])
        X = self.data.drop(columns=[self.target_column])

        # URL is an identifier in this dataset, not one of the engineered input features.
        url_columns = [c for c in X.columns if c.strip().lower() == "url"]
        X = X.drop(columns=url_columns, errors="ignore")

        # Remove empty export-index columns, if the CSV contains them.
        index_columns = [c for c in X.columns if c.strip().lower().startswith("unnamed:")]
        X = X.drop(columns=index_columns, errors="ignore")

        if X.shape[1] == 0:
            raise ValueError("No feature columns remain after removing target/identifier columns.")

        self.numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        self.categorical_features = [c for c in X.columns if c not in self.numeric_features]

        self.X = X
        self.y = y

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        print("\n--- Split information ---")
        print("Training shape:", self.X_train.shape)
        print("Testing shape:", self.X_test.shape)
        print("Training class distribution:")
        print(self.y_train.value_counts(normalize=True).sort_index())
        print("Testing class distribution:")
        print(self.y_test.value_counts(normalize=True).sort_index())

        return self.X_train, self.X_test, self.y_train, self.y_test

    def make_preprocessor(self, scale_numeric=True):
        """Create a transformer. It is fitted only inside each model's training pipeline."""
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))

        numeric_pipeline = Pipeline(steps=numeric_steps)

        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers = []
        if self.numeric_features:
            transformers.append(("numeric", numeric_pipeline, self.numeric_features))
        if self.categorical_features:
            transformers.append(("categorical", categorical_pipeline, self.categorical_features))

        return ColumnTransformer(transformers=transformers, remainder="drop")
