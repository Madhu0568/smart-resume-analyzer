from pydantic import BaseModel, Field
from typing import Optional

class CandidateProfileIn(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=80)
    skills: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    preferred_roles: list[str] = Field(default_factory=list)
    experience_level: str = "Entry-level"

class JobIn(BaseModel):
    job_id: str = Field(min_length=1, max_length=100)
    title: str
    company: str
    location: str = "Not specified"
    description: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    employment_type: str = "Full-time"
    source_url: Optional[str] = None

class JobSearchIn(BaseModel):
    query: str = Field(min_length=2)
    candidate_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)

class AgentChatIn(BaseModel):
    candidate_id: str
    message: str = Field(min_length=1, max_length=4000)
