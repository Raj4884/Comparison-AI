from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class EvaluationQuery(BaseModel):
    query: str = Field(..., description="The user query to be evaluated across LLMs")
    domain: Optional[str] = Field(None, description="The domain of the query (e.g., coding, security)")

class CandidateResponse(BaseModel):
    model_name: str
    content: str
    raw_output: Optional[str] = None

class ScoreBreakdown(BaseModel):
    correctness: float
    completeness: float
    code_quality: float
    efficiency: float
    safety: float
    explainability: float
    weighted_total: float

class ModelEvaluation(BaseModel):
    model_name: str
    scores: ScoreBreakdown
    strengths: List[str]
    weaknesses: List[str]

class ArbitrationResponse(BaseModel):
    best_model: str
    overall_score: float
    rankings: List[str]
    detailed_evaluations: List[ModelEvaluation]
    winner_justification: str
    disagreement_analysis: Optional[str] = None
