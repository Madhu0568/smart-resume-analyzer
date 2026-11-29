from app import database
from app.retrieval import embed, similarity, job_document

def ingest_job(job):
    database.upsert_job(job, embed(job_document(job)))

def rank_jobs(query, candidate_id=None, top_k=5):
    q=embed(query)
    profile=database.get_profile(candidate_id) if candidate_id else None
    skills={s.casefold() for s in (profile or {}).get("skills",[])}
    output=[]
    for job in database.list_jobs():
        sem=max(0.0,similarity(q,job["embedding"]))
        job_skills={s.casefold() for s in job["required_skills"]+job["preferred_skills"]}
        matched=sorted(skills & job_skills)
        coverage=len(matched)/len(skills) if skills else 0.0
        score=0.7*sem+0.3*coverage if profile else sem
        output.append({"job_id":job["job_id"],"title":job["title"],"company":job["company"],"location":job["location"],"semantic_similarity":round(sem,4),"skill_coverage":round(coverage,4),"final_score":round(score,4),"matched_skills":matched,"source_url":job["source_url"],"description":job["description"]})
    return sorted(output,key=lambda x:x["final_score"],reverse=True)[:top_k]
