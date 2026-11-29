from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
def prepare_master_data():
    source_path = PROJECT_ROOT / "data" / "ragtruth" / "raw" / "source_info.jsonl"
    response_path = PROJECT_ROOT / "data" / "ragtruth" / "raw" / "response.jsonl"

    ## Read source_info.jsonl
    df_source_info = pd.read_json(source_path, lines=True)

    ## Read response.jsonl
    df_response_info = pd.read_json(response_path, lines=True)

    ## filter only the QA datset form source_info.jsonl

    df_source_info = df_source_info[df_source_info["task_type"] == "QA"]
    # print(df_source_info.shape)

    ## preserve source_id
    df_source_id = df_source_info["source_id"]

    ## Get passage and Question form source_info
    source_info = df_source_info["source_info"].to_dict()
    df_source = pd.DataFrame(source_info)
    df_source = df_source.transpose()
    df_source["source_id"] = df_source_id
    df_source.reset_index(drop=True, inplace= True)

    df_response = df_response_info.rename(columns={"id": "response_id"}).copy()
    df_response["hallucination_label"] = df_response["labels"].apply(lambda x: "GROUNDED" if len(x) == 0 else "HALLUCINATED")
    df_response = df_response.rename(columns={"labels": "hallucination_span"})

    df_subfinal = df_source.merge(df_response, on = "source_id", how="inner")
    return df_subfinal

def prepare_evaluation_data():
    df_final = prepare_master_data()
    df_eval = df_final.drop(columns=["model", "temperature", "hallucination_span", "quality"])
    df_test = df_eval[df_eval["split"] == "test"].copy()
    df_test = df_test.drop(columns=["split"])
    return df_test.reset_index(drop=True)

