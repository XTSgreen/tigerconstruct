"""Data schemas shared across pipeline stages."""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: int
    title: str = ""
    level: int = 1
    text: str
    char_count: int = 0
    score: Optional[int] = None


class SFTItem(BaseModel):
    question_type: str
    question: str
    answer: str
    options: Optional[Dict[str, str]] = None
    reasoning: str = ""
    source_file: str = ""
    chunk_id: int
    context: str = ""


class ReasoningItem(BaseModel):
    question: str
    reasoning_steps: List[str]
    answer: str
    chunk_id: int
    context: str = ""


class DialogueTurn(BaseModel):
    role: str
    content: str


class DialogueItem(BaseModel):
    turns: List[DialogueTurn]
    chunk_id: int
    context: str = ""


class PreferencePair(BaseModel):
    question: str
    preferred: str
    rejected: str
    rationale: str = ""
    chunk_id: int


class DimensionScores(BaseModel):
    domain_relevance: int = Field(ge=1, le=5)
    accuracy: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    logical_rigor: int = Field(ge=1, le=5)
    harmlessness: int = Field(ge=1, le=5)
    score: int = Field(ge=1, le=5)


class Labels(BaseModel):
    content: str
    system: str
    disease: str
