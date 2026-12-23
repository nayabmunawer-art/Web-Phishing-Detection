from dataset_manager import DataSetManager
from visualizer import Visualizer
from model_benchmark import ModelBenchmark


def main():
    dataset = DataSetManager(
        file_path="data/dataset_phishing.csv",
        target_column="status",
        test_size=0.20,
        random_state=42
    )

    data = dataset.load_data()
    dataset.inspect_data()

    visualizer = Visualizer(output_dir="outputs")
    visualizer.create_eda_plots(data, target_column="status")

    dataset.split_data()

    benchmark = ModelBenchmark(
        dataset_manager=dataset,
        visualizer=visualizer,
        output_dir="outputs",
        random_state=42
    )

    results = benchmark.train_and_evaluate()

    print("\n========== FINAL MODEL COMPARISON ==========")
    print(results.to_string(index=False))
    print("\nSaved tables, plots, and summary in the outputs folder.")


if __name__ == "__main__":
    main()
