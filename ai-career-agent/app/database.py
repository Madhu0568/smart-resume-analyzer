import json, sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from app.config import DATABASE_PATH

def now():
    return datetime.now(timezone.utc).isoformat()

@contextmanager
def connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    with connection() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS profiles(candidate_id TEXT PRIMARY KEY, skills TEXT NOT NULL, locations TEXT NOT NULL, roles TEXT NOT NULL, level TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY, title TEXT NOT NULL, company TEXT NOT NULL, location TEXT NOT NULL, description TEXT NOT NULL, required_skills TEXT NOT NULL, preferred_skills TEXT NOT NULL, employment_type TEXT NOT NULL, source_url TEXT, embedding TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS memories(id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL, memory TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS conversations(id INTEGER PRIMARY KEY AUTOINCREMENT, candidate_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
        """)

def upsert_profile(p):
    with connection() as c:
        c.execute("""INSERT INTO profiles VALUES(?,?,?,?,?,?) ON CONFLICT(candidate_id) DO UPDATE SET skills=excluded.skills, locations=excluded.locations, roles=excluded.roles, level=excluded.level, updated_at=excluded.updated_at""",
          (p["candidate_id"],json.dumps(p["skills"]),json.dumps(p["preferred_locations"]),json.dumps(p["preferred_roles"]),p["experience_level"],now()))

def get_profile(cid):
    with connection() as c:
        r=c.execute("SELECT * FROM profiles WHERE candidate_id=?",(cid,)).fetchone()
    if not r: return None
    return {"candidate_id":r["candidate_id"],"skills":json.loads(r["skills"]),"preferred_locations":json.loads(r["locations"]),"preferred_roles":json.loads(r["roles"]),"experience_level":r["level"],"preferences":get_memories(cid)}

def save_memory(cid, memory):
    with connection() as c: c.execute("INSERT INTO memories(candidate_id,memory,created_at) VALUES(?,?,?)",(cid,memory,now()))

def get_memories(cid, limit=20):
    with connection() as c: rows=c.execute("SELECT memory FROM memories WHERE candidate_id=? ORDER BY id DESC LIMIT ?",(cid,limit)).fetchall()
    return [r["memory"] for r in rows]

def save_turn(cid, role, content):
    with connection() as c: c.execute("INSERT INTO conversations(candidate_id,role,content,created_at) VALUES(?,?,?,?)",(cid,role,content,now()))

def get_turns(cid, limit=8):
    with connection() as c: rows=c.execute("SELECT role,content FROM conversations WHERE candidate_id=? ORDER BY id DESC LIMIT ?",(cid,limit)).fetchall()
    return [dict(r) for r in reversed(rows)]

def upsert_job(j, vector):
    with connection() as c:
        c.execute("""INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET title=excluded.title, company=excluded.company, location=excluded.location, description=excluded.description, required_skills=excluded.required_skills, preferred_skills=excluded.preferred_skills, employment_type=excluded.employment_type, source_url=excluded.source_url, embedding=excluded.embedding, updated_at=excluded.updated_at""",
          (j["job_id"],j["title"],j["company"],j["location"],j["description"],json.dumps(j["required_skills"]),json.dumps(j["preferred_skills"]),j["employment_type"],j.get("source_url"),json.dumps(vector),now()))

def _job(r):
    if not r: return None
    return {"job_id":r["job_id"],"title":r["title"],"company":r["company"],"location":r["location"],"description":r["description"],"required_skills":json.loads(r["required_skills"]),"preferred_skills":json.loads(r["preferred_skills"]),"employment_type":r["employment_type"],"source_url":r["source_url"],"embedding":json.loads(r["embedding"]),"updated_at":r["updated_at"]}

def list_jobs():
    with connection() as c: rows=c.execute("SELECT * FROM jobs ORDER BY updated_at DESC").fetchall()
    return [_job(r) for r in rows]

def delete_job(job_id):
    with connection() as c: cur=c.execute("DELETE FROM jobs WHERE job_id=?",(job_id,))
    return cur.rowcount > 0
