import time

from src.models.stage2_llm_model import (
    verify_with_llm,
    load_stage2_client
)

def run_stage2_pipeline(df_input, model="gpt-4o",):

    df_stage2 = df_input.copy().reset_index(drop=True)
    client = load_stage2_client()
    suspect_claims = []
    context_evidence = []
    verdicts = []
    reasons = []
    latencies = []

    # capture token usage
    input_tokens = []
    output_tokens = []
    total_tokens = []
    cached_tokens = []

    for i, row in df_stage2.iterrows():
        context = row["passages"]
        question = row["question"]
        generated_answer = row["response"]

        start_time = time.perf_counter()

        result = verify_with_llm(
            client, context, question, generated_answer, model
        )

        latency = time.perf_counter() - start_time

        suspect_claims.append(result["suspect_claim"])
        context_evidence.append(result["closest_context_evidence"])
        verdicts.append(result["verdict"])
        reasons.append(result["reason"])
        latencies.append(latency)

        input_tokens.append(result["input_tokens"])
        output_tokens.append(result["output_tokens"])
        total_tokens.append(result["total_tokens"])
        cached_tokens.append(result["cached_tokens"])

        print(
            f"Processed {i + 1}/{len(df_stage2)} | "
            f"{result['verdict']} | "
            f"{latency:.2f}s"
        )

    df_stage2["stage2_suspect_claim"] = suspect_claims
    df_stage2["stage2_closest_context_evidence"] = context_evidence
    df_stage2["stage2_reasons"] = reasons
    df_stage2["stage2_verdict"] = verdicts
    df_stage2["stage2_latency"] = latencies
    df_stage2["llm_model"] = model

    df_stage2["stage2_input_tokens"] = input_tokens
    df_stage2["stage2_output_tokens"] = output_tokens
    df_stage2["stage2_total_tokens"] = total_tokens
    df_stage2["stage2_cached_tokens"] = cached_tokens

    df_stage2["stage2_label"] = df_stage2["stage2_verdict"].map({
        "ANSWER_VERIFIED": "GROUNDED",
        "FAILURE_CONFIRMED": "HALLUCINATED"
    })

    return df_stage2