from src.models.hhem_model import load_hhem_model, get_hhem_score
import time

def run_hhem_pipeline(df_input,batch_size = 32, grounded_threshold=0.90, hallucination_threshold=0.50):
  
  ####  Load HHEM Model
  model = load_hhem_model()

  #### create batches for full data processing

  scores = []
  latencies = []
  for start in range(0, len(df_input), batch_size):
    end = start + batch_size
    batch = df_input.iloc[start:end]

    start_time = time.perf_counter()
    
    score = get_hhem_score(
                  model, 
                  batch["passages"].tolist(), 
                  batch["response"].tolist()
                  )
    batch_latency = time.perf_counter() - start_time
    avg_latency = batch_latency / len(batch)
    scores.extend(score)
    latencies.extend([avg_latency] * len(batch))


  ### Add scores to the new datafame 
  df_hhem_scored = df_input.copy()
  df_hhem_scored["hhem_score"] = scores
  df_hhem_scored["hhem_latency"] = latencies

  df_hhem_scored["hhem_label"] = df_hhem_scored["hhem_score"].apply(lambda x: 
                                                                    "GROUNDED" if x >= grounded_threshold
                                                                    else "GREY ZONE" if x >= hallucination_threshold
                                                                    else "HALLUCINATED")
  return df_hhem_scored