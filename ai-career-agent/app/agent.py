import json
from openai import OpenAI
from app.config import OPENAI_API_KEY, OPENAI_MODEL
from app import database
from app.ranking import rank_jobs

TOOLS=[
 {"type":"function","function":{"name":"search_jobs","description":"Search jobs using semantic retrieval and the candidate profile.","parameters":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer"}},"required":["query"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"get_candidate_profile","description":"Read the candidate's saved skills and preferences.","parameters":{"type":"object","properties":{},"additionalProperties":False}}},
 {"type":"function","function":{"name":"save_preference","description":"Save a preference explicitly stated by the candidate.","parameters":{"type":"object","properties":{"preference":{"type":"string"}},"required":["preference"],"additionalProperties":False}}}
]

def run_tool(name,args,cid):
    if name=="search_jobs": return rank_jobs(args["query"],cid,min(int(args.get("top_k",5)),10))
    if name=="get_candidate_profile": return database.get_profile(cid) or {"error":"Profile not found"}
    if name=="save_preference":
        value=args["preference"].strip()
        if not value or len(value)>500: return {"error":"Preference must be 1-500 characters"}
        database.save_memory(cid,value)
        return {"saved":True,"preference":value}
    return {"error":"Unknown tool"}

def chat(cid,message):
    if not OPENAI_API_KEY: raise RuntimeError("OPENAI_API_KEY is not configured.")
    client=OpenAI(api_key=OPENAI_API_KEY)
    profile=database.get_profile(cid) or {}
    memories=database.get_memories(cid)
    messages=[{"role":"system","content":"You are a grounded career-search assistant. Use tools for job facts and candidate context. Never invent vacancies, salaries, or hiring outcomes. Explain evidence and uncertainty. Save only durable preferences explicitly stated by the user. Candidate profile: "+json.dumps(profile)+" Saved preferences: "+json.dumps(memories)}]
    messages += database.get_turns(cid)
    messages.append({"role":"user","content":message})
    response=client.chat.completions.create(model=OPENAI_MODEL,messages=messages,tools=TOOLS,tool_choice="auto",temperature=0.2)
    msg=response.choices[0].message
    if msg.tool_calls:
        messages.append(msg)
        for call in msg.tool_calls:
            result=run_tool(call.function.name,json.loads(call.function.arguments or "{}"),cid)
            messages.append({"role":"tool","tool_call_id":call.id,"content":json.dumps(result)})
        response=client.chat.completions.create(model=OPENAI_MODEL,messages=messages,tools=TOOLS,tool_choice="auto",temperature=0.2)
    answer=response.choices[0].message.content or "No response was generated."
    database.save_turn(cid,"user",message); database.save_turn(cid,"assistant",answer)
    return {"candidate_id":cid,"answer":answer}
