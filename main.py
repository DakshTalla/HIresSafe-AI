"""
main.py

CLI entry point for the HireSafe AI training pipeline.

Usage:
    python main.py

Runs the full offline pipeline (load -> validate -> clean -> feature
engineer -> vectorize -> train -> evaluate -> save) and prints a
summary of the resulting model's performance. The Streamlit dashboard
(app/app.py) consumes the artifacts this script produces.
"""

from src.pipeline import TrainingPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Run the training pipeline and report final metrics."""
    pipeline = TrainingPipeline()
    metrics = pipeline.run()

    print("\n========== TRAINING SUMMARY ==========")
    print(f"Model type   : {metrics['model_type']}")
    print(f"Rows trained : {metrics['training_rows']}")
    print(f"Accuracy     : {metrics['accuracy']}")
    print(f"Precision    : {metrics['precision']}")
    print(f"Recall       : {metrics['recall']}")
    print(f"F1 Score     : {metrics['f1_score']}")
    print(f"ROC AUC      : {metrics['roc_auc']}")
    print("=======================================\n")
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
