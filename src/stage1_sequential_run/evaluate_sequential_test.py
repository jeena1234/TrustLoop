
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from src.data.prepare_data import prepare_evaluation_data
from src.pipeline.stage1_sequential_pipeline import (
    run_stage1_sequential_pipeline,
)


def evaluate():
    test = prepare_evaluation_data()

    print("Test responses:", len(test))
    print("Running sequential Stage 1...")

    results, stage2 = run_stage1_sequential_pipeline(test)

    finalized = results[
        results["stage1_route"] != "SEND_TO_STAGE2"
    ].copy()

    actual = finalized["hallucination_label"]
    predicted = finalized["stage1_route"].str.replace(
        "FINAL_", "", regex=False
    )

    print("\nSEQUENTIAL STAGE 1 TEST EVALUATION")
    print("Total:", len(results))
    print("Stage 1 finalized:", len(finalized))
    print("Stage 2 deferred:", len(stage2))
    print("Coverage:", round(len(finalized) / len(results), 4))
    print("LettuceDetect calls:", results["lettuce_label"].notna().sum())

    if not finalized.empty:
        print("Accuracy:", round(accuracy_score(actual, predicted), 4))
        print("Precision:", round(precision_score(
            actual, predicted,
            pos_label="HALLUCINATED", zero_division=0
        ), 4))
        print("Recall:", round(recall_score(
            actual, predicted,
            pos_label="HALLUCINATED", zero_division=0
        ), 4))
        print("F1:", round(f1_score(
            actual, predicted,
            pos_label="HALLUCINATED", zero_division=0
        ), 4))
        print("Confusion matrix:")
        print(confusion_matrix(
            actual, predicted,
            labels=["GROUNDED", "HALLUCINATED"]
        ))

    output = Path("results/stage1_sequential")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "sequential_hybrid_test_results.csv",
        index=False,
    )

    print("\nSaved: results/stage1_sequential/sequential_hybrid_test_results.csv")


if __name__ == "__main__":
    evaluate()
