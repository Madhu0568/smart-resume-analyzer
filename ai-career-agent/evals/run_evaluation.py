import json
from pathlib import Path
from app.ranking import rank_jobs
DATA=Path(__file__).resolve().parent/"relevance.json"

def evaluate(k=5):
    cases=json.loads(DATA.read_text(encoding="utf-8")); recalls=[]; rrs=[]
    for case in cases:
        ids=[r["job_id"] for r in rank_jobs(case["query"],top_k=k)]
        relevant=set(case["relevant_job_ids"])
        recalls.append(len(set(ids)&relevant)/len(relevant) if relevant else 0.0)
        rank=next((i+1 for i,x in enumerate(ids) if x in relevant),None)
        rrs.append(1/rank if rank else 0.0)
    return {"evaluation_cases":len(cases),"k":k,"recall_at_k":round(sum(recalls)/len(recalls),4),"mean_reciprocal_rank":round(sum(rrs)/len(rrs),4),"note":"Small synthetic evaluation set; not a production benchmark."}

if __name__=="__main__": print(json.dumps(evaluate(),indent=2))
