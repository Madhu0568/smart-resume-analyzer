import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from app import database
from app.config import ROOT_DIR, OPENAI_API_KEY
from app.schemas import CandidateProfileIn, JobIn, JobSearchIn, AgentChatIn
from app.ranking import ingest_job, rank_jobs

@asynccontextmanager
async def lifespan(app):
    database.init_db()
    if not database.list_jobs():
        for job in json.loads((ROOT_DIR/"data"/"sample_jobs.json").read_text(encoding="utf-8")):
            ingest_job(job)
    yield

app=FastAPI(title="AI Career Agent API",version="1.0.0",lifespan=lifespan)

@app.get("/health")
def health():
    return {"status":"ok","llm_enabled":bool(OPENAI_API_KEY),"embedding_model":"loaded on demand"}

@app.post("/profiles")
def save_profile(p:CandidateProfileIn):
    database.upsert_profile(p.model_dump()); return {"saved":True,"candidate_id":p.candidate_id}

@app.get("/profiles/{candidate_id}")
def read_profile(candidate_id:str):
    p=database.get_profile(candidate_id)
    if not p: raise HTTPException(404,"Candidate profile not found")
    return p

@app.post("/jobs")
def add_job(j:JobIn):
    ingest_job(j.model_dump()); return {"indexed":True,"job_id":j.job_id}

@app.get("/jobs")
def jobs():
    values=database.list_jobs()
    for j in values: j.pop("embedding",None)
    return {"count":len(values),"jobs":values}

@app.post("/jobs/search")
def search(p:JobSearchIn):
    try: return {"query":p.query,"results":rank_jobs(p.query,p.candidate_id,p.top_k)}
    except Exception as exc: raise HTTPException(500,f"Search failed: {exc}") from exc

@app.delete("/jobs/{job_id}")
def remove_job(job_id:str):
    if not database.delete_job(job_id): raise HTTPException(404,"Job not found")
    return {"deleted":True,"job_id":job_id}

@app.post("/agent/chat")
def agent_chat(p:AgentChatIn):
    try:
        from app.agent import chat
        return chat(p.candidate_id,p.message)
    except RuntimeError as exc: raise HTTPException(503,str(exc)) from exc
    except Exception as exc: raise HTTPException(502,f"Agent request failed: {exc}") from exc

@app.post("/eval/run")
def eval_run():
    from evals.run_evaluation import evaluate
    return evaluate()
