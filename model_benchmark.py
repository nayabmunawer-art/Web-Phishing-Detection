from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class ModelBenchmark:
    """Trains required classifiers and compares train/test performance."""

    def __init__(self, dataset_manager, visualizer, output_dir="outputs", random_state=42):
        self.dataset_manager = dataset_manager
        self.visualizer = visualizer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.results = []
        self.predictions = {}

    def build_models(self):
        dm = self.dataset_manager

        self.models = {
            "Logistic Regression (Scaled)": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=True)),
                ("classifier", LogisticRegression(max_iter=2000, random_state=self.random_state))
            ]),
            "Logistic Regression (Unscaled)": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=False)),
                ("classifier", LogisticRegression(max_iter=2000, random_state=self.random_state))
            ]),
            "KNN (k=5)": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=True)),
                ("classifier", KNeighborsClassifier(n_neighbors=5))
            ]),
            "KNN (k=9)": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=True)),
                ("classifier", KNeighborsClassifier(n_neighbors=9))
            ]),
            "Decision Tree": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=False)),
                ("classifier", DecisionTreeClassifier(random_state=self.random_state))
            ]),
            "Random Forest": Pipeline([
                ("preprocessor", dm.make_preprocessor(scale_numeric=False)),
                ("classifier", RandomForestClassifier(
                    n_estimators=200, random_state=self.random_state,
                    n_jobs=-1, class_weight=None
                ))
            ])
        }
        return self.models

    def train_and_evaluate(self):
        dm = self.dataset_manager
        if dm.X_train is None:
            dm.split_data()
        if not self.models:
            self.build_models()

        for name, model in self.models.items():
            print(f"\nTraining: {name}")
            model.fit(dm.X_train, dm.y_train)

            train_pred = model.predict(dm.X_train)
            test_pred = model.predict(dm.X_test)

            row = {
                "model": name,
                "train_accuracy": accuracy_score(dm.y_train, train_pred),
                "accuracy": accuracy_score(dm.y_test, test_pred),
                "precision": precision_score(dm.y_test, test_pred, pos_label=1, zero_division=0),
                "recall": recall_score(dm.y_test, test_pred, pos_label=1, zero_division=0),
                "f1_score": f1_score(dm.y_test, test_pred, pos_label=1, zero_division=0)
            }

            self.trained_models[name] = model
            self.predictions[name] = test_pred
            self.results.append(row)

            self.visualizer.plot_confusion_matrix(dm.y_test, test_pred, name)

            print(
                f"Test accuracy={row['accuracy']:.4f}, "
                f"precision={row['precision']:.4f}, "
                f"recall={row['recall']:.4f}, "
                f"F1={row['f1_score']:.4f}"
            )

        self.results = sorted(self.results, key=lambda item: item["f1_score"], reverse=True)
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(self.output_dir / "model_comparison.csv", index=False)
        self.visualizer.plot_model_comparison(self.results)
        self._save_feature_importance()
        self._save_text_summary()
        return results_df

    def _save_feature_importance(self):
        model = self.trained_models.get("Random Forest")
        if model is None:
            return

        classifier = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]
        try:
            names = preprocessor.get_feature_names_out()
            importance = classifier.feature_importances_
            df = pd.DataFrame({"feature": names, "importance": importance})
            df = df.sort_values("importance", ascending=False)
            df.head(20).to_csv(self.output_dir / "random_forest_top_features.csv", index=False)
        except Exception as error:
            print("Feature-importance export skipped:", error)

    def _save_text_summary(self):
        if not self.results:
            return
        best = self.results[0]
        lines = [
            "PHISHING CLASSIFICATION - AUTOMATED RESULTS",
            "Positive class: Phishing (1)",
            "",
            "Best model by test F1-score: " + best["model"],
            f"Accuracy:  {best['accuracy']:.4f}",
            f"Precision: {best['precision']:.4f}",
            f"Recall:    {best['recall']:.4f}",
            f"F1-score:  {best['f1_score']:.4f}",
            "",
            "Interpretation:",
            "- Recall measures how many actual phishing websites were detected.",
            "- False negatives are phishing websites incorrectly classified as legitimate.",
            "- Precision measures how many websites flagged as phishing were actually phishing.",
            "- Compare train_accuracy with test accuracy to inspect possible overfitting.",
            "- Use the saved comparison table and confusion matrices for the final discussion."
        ]
        (self.output_dir / "metrics_summary.txt").write_text("\n".join(lines), encoding="utf-8")
