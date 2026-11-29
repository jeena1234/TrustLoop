from src.pipeline.hhem_pipeline import run_hhem_pipeline
from src.pipeline.lettuce_pipeline import run_lettuce_pipeline

def run_stage1_parallel_pipeline(df_input):
    # Run HHEM pipeline
    df_hhem = run_hhem_pipeline(df_input)

    # Run LettuceDetect pipeline
    df_lettuce = run_lettuce_pipeline(df_input)

    # Ensure both model outputs contain the same responses in the same order before combining their predictions for Stage 1 routing.
    assert df_hhem["response_id"].equals(df_lettuce["response_id"]), \
    "HHEM and LettuceDetect results are not aligned."

    df_stage1 = df_hhem.copy()

    df_stage1["lettuce_spans"] = df_lettuce["lettuce_spans"]
    df_stage1["lettuce_span_count"] = df_lettuce["lettuce_span_count"]
    df_stage1["lettuce_label"] = df_lettuce["lettuce_label"]
    df_stage1["lettuce_latency"] = df_lettuce["lettuce_latency"]

    # Combine decisions
    def assign_stage1_route(row):

        if (
            row["hhem_label"] == "GROUNDED"
            and row["lettuce_label"] == "GROUNDED"
        ):
            return "FINAL_GROUNDED"

        if (
            row["hhem_label"] == "HALLUCINATED"
            and row["lettuce_label"] == "HALLUCINATED"
        ):
            return "FINAL_HALLUCINATED"

        return "SEND_TO_STAGE2"

    df_stage1["stage1_route"] = df_stage1.apply(
        assign_stage1_route,
        axis=1
    )

    df_stage2_input = df_stage1[df_stage1["stage1_route"] == "SEND_TO_STAGE2"].copy().reset_index(drop=True)

    return df_stage1, df_stage2_input