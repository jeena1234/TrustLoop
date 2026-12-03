
import pandas as pd

from src.pipeline.hhem_pipeline import run_hhem_pipeline
from src.pipeline.lettuce_pipeline import run_lettuce_pipeline


def run_stage1_sequential_pipeline(
    df_input,
    grounded_threshold=0.90,
    hallucination_threshold=0.40,
):
    """
    Run HHEM on every response, then run LettuceDetect
    only on HHEM grey-zone responses.
    """

    if not 0 <= hallucination_threshold < grounded_threshold <= 1:
        raise ValueError("Invalid HHEM thresholds")

    df_stage1 = run_hhem_pipeline(
        df_input,
        grounded_threshold=grounded_threshold,
        hallucination_threshold=hallucination_threshold,
    ).copy()

    df_stage1["lettuce_spans"] = None
    df_stage1["lettuce_span_count"] = pd.NA
    df_stage1["lettuce_label"] = None
    df_stage1["lettuce_latency"] = 0.0

    grey_mask = df_stage1["hhem_label"] == "GREY ZONE"
    df_grey = df_stage1.loc[grey_mask].copy()

    if not df_grey.empty:
        df_lettuce = run_lettuce_pipeline(df_grey)

        for column in (
            "lettuce_spans",
            "lettuce_span_count",
            "lettuce_label",
            "lettuce_latency",
        ):
            df_stage1.loc[df_lettuce.index, column] = (
                df_lettuce[column]
            )
    
    def assign_route(row):
        score = row["hhem_score"]

        if score < 0.20:
            return "FINAL_HALLUCINATED"

        if score >= 0.90:
            return "FINAL_GROUNDED"

        if score < 0.40:
            return "SEND_TO_STAGE2"

        guess = "GROUNDED" if score >= 0.65 else "HALLUCINATED"

        if row["lettuce_label"] == guess:
            return "FINAL_" + guess

        return "SEND_TO_STAGE2"


    df_stage1["stage1_route"] = df_stage1.apply(
        assign_route, axis=1
    )

    df_stage2_input = (
        df_stage1[
            df_stage1["stage1_route"] == "SEND_TO_STAGE2"
        ]
        .copy()
        .reset_index(drop=True)
    )

    return df_stage1, df_stage2_input
