from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class Visualizer:
    """Creates and saves EDA plots, confusion matrices, and comparison charts."""

    def __init__(self, output_dir="outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def create_eda_plots(self, data, target_column="status"):
        # 1. Class distribution
        plt.figure(figsize=(7, 5))
        sns.countplot(data=data, x=target_column, hue=target_column, legend=False)
        plt.title("Phishing Dataset: Class Distribution")
        plt.xlabel("Website class")
        plt.ylabel("Number of records")
        plt.tight_layout()
        plt.savefig(self.output_dir / "01_class_distribution.png", dpi=300)
        plt.close()

        numeric = data.select_dtypes(include=["number", "bool"])
        numeric = numeric.drop(columns=[target_column], errors="ignore")

        # 2. Correlation heatmap (top 20 variable numeric features for readability)
        if numeric.shape[1] >= 2:
            variances = numeric.var(numeric_only=True).sort_values(ascending=False)
            selected = variances.head(min(20, len(variances))).index
            corr = numeric[selected].corr()
            plt.figure(figsize=(13, 10))
            sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2)
            plt.title("Correlation Heatmap (Top 20 Numeric Features by Variance)")
            plt.tight_layout()
            plt.savefig(self.output_dir / "02_correlation_heatmap.png", dpi=300)
            plt.close()

        # 3. Distribution of one useful numeric feature by class
        preferred = "length_url" if "length_url" in numeric.columns else (
            numeric.columns[0] if len(numeric.columns) else None
        )
        if preferred:
            plot_data = data[[preferred, target_column]].copy()
            plt.figure(figsize=(8, 5))
            sns.histplot(data=plot_data, x=preferred, hue=target_column,
                         kde=True, element="step", stat="density", common_norm=False)
            plt.title(f"{preferred} Distribution by Website Class")
            plt.tight_layout()
            plt.savefig(self.output_dir / "03_feature_distribution.png", dpi=300)
            plt.close()

        # Outlier summary is descriptive only; values are not automatically deleted.
        outlier_rows = []
        for column in numeric.columns:
            series = pd.to_numeric(numeric[column], errors="coerce").dropna()
            if len(series) == 0:
                continue
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((series < lower) | (series > upper)).sum())
            outlier_rows.append({
                "feature": column, "outlier_count_IQR": count,
                "outlier_percentage": round(count / len(series) * 100, 3)
            })
        pd.DataFrame(outlier_rows).sort_values(
            "outlier_count_IQR", ascending=False
        ).to_csv(self.output_dir / "outlier_summary.csv", index=False)

    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Legitimate", "Phishing"],
                    yticklabels=["Legitimate", "Phishing"])
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.title(f"Confusion Matrix: {model_name}")
        plt.tight_layout()
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in model_name)
        plt.savefig(self.output_dir / f"confusion_{safe_name}.png", dpi=300)
        plt.close()

    def plot_model_comparison(self, results):
        df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
        for metric in ["accuracy", "precision", "recall", "f1_score"]:
            plt.figure(figsize=(10, 5))
            sns.barplot(data=df, x="model", y=metric, hue="model", legend=False)
            plt.ylim(0, 1)
            plt.xticks(rotation=25, ha="right")
            plt.title(f"Model Comparison: {metric.replace('_', ' ').title()}")
            plt.tight_layout()
            plt.savefig(self.output_dir / f"comparison_{metric}.png", dpi=300)
            plt.close()
