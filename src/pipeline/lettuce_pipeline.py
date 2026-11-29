from src.models.lettuce_model import (
    load_lettuce_model,
    get_lettuce_spans
)
import time
def run_lettuce_pipeline(df_input):

    # Load LettuceDetect model
    detector = load_lettuce_model()

    all_spans = []
    latencies = []

    # Run span-level hallucination detection
    for _, row in df_input.iterrows():

        start_time = time.perf_counter()

        spans = get_lettuce_spans(
            detector,
            context=row["passages"],
            question=row["question"],
            response=row["response"]
        )
        latency = time.perf_counter() - start_time

        all_spans.append(spans)
        latencies.append(latency)

    # Add LettuceDetect results
    df_lettuce_scored = df_input.copy()
    df_lettuce_scored["lettuce_spans"] = all_spans
    df_lettuce_scored["lettuce_latency"] = latencies

    df_lettuce_scored["lettuce_span_count"] = (
        df_lettuce_scored["lettuce_spans"].apply(len)
    )

    df_lettuce_scored["lettuce_label"] = (
        df_lettuce_scored["lettuce_span_count"].apply(
            lambda x: "HALLUCINATED" if x > 0 else "GROUNDED"
        )
    )
    
    return df_lettuce_scored