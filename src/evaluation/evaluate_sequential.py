from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.data.prepare_data import prepare_master_data
from src.pipeline.stage1_sequential_pipeline import (
    run_stage1_sequential_pipeline,
)


def load_validation_data():
    df = prepare_master_data()
    ids = pd.read_csv("data/sequential_validation_ids.csv")

    validation = df[
        df["response_id"].isin(ids["response_id"])
    ].copy()

    return validation.reset_index(drop=True)


def evaluate():
    validation = load_validation_data()

    print("Validation responses:", len(validation))
    print("Running sequential Stage 1...")

    results, stage2 = run_stage1_sequential_pipeline(validation)

    finalized = results[
        results["stage1_route"] != "SEND_TO_STAGE2"
    ].copy()

    predictions = finalized["stage1_route"].str.replace(
        "FINAL_", "", regex=False
    )

    actual = finalized["hallucination_label"]

    print("\nSEQUENTIAL STAGE 1 EVALUATION")
    print("Total responses:", len(results))
    print("Finalized responses:", len(finalized))
    print("Stage 2 escalations:", len(stage2))
    print("LettuceDetect calls:", results["lettuce_label"].notna().sum())

    print("Coverage:", round(len(finalized) / len(results), 4))

    if not finalized.empty:
        print("Accuracy:", round(accuracy_score(actual, predictions), 4))
        print(
            "Precision:",
            round(
                precision_score(
                    actual,
                    predictions,
                    pos_label="HALLUCINATED",
                    zero_division=0,
                ),
                4,
            ),
        )
        print(
            "Recall:",
            round(
                recall_score(
                    actual,
                    predictions,
                    pos_label="HALLUCINATED",
                    zero_division=0,
                ),
                4,
            ),
        )
        print(
            "F1:",
            round(
                f1_score(
                    actual,
                    predictions,
                    pos_label="HALLUCINATED",
                    zero_division=0,
                ),
                4,
            ),
        )

    output = Path("results")
    output.mkdir(exist_ok=True)

    results.to_csv(
        output / "sequential_validation_results.csv",
        index=False,
    )

    print("\nResults saved to results/sequential_validation_results.csv")


if __name__ == "__main__":
    evaluate()