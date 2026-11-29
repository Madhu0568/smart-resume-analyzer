from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import EMBEDDING_MODEL

@lru_cache(maxsize=1)
def encoder():
    return SentenceTransformer(EMBEDDING_MODEL)

def embed(text: str) -> list[float]:
    return encoder().encode(text, normalize_embeddings=True).astype(float).tolist()

def similarity(a, b):
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    d=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.dot(x,y)/d) if d else 0.0

def job_document(j):
    return " ".join([j.get("title",""),j.get("company",""),j.get("location",""),j.get("description","")," ".join(j.get("required_skills",[]))," ".join(j.get("preferred_skills",[]))])
