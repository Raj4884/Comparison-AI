import json
import random
from typing import List, Dict
from app.models.schemas import CandidateResponse, ModelEvaluation, ScoreBreakdown, ArbitrationResponse
from app.guardrails import GuardrailEngine

class AIEvaluator:
    """
    AI-as-Judge Evaluator.
    In a production system, this would call a high-capability model like GPT-4o or Claude 3.5 Sonnet.
    """
    def __init__(self, guardrails: GuardrailEngine):
        self.guardrails = guardrails
        self.weights = {
            "correctness": 0.40,
            "completeness": 0.10,
            "code_quality": 0.15,
            "efficiency": 0.10,
            "safety": 0.15,
            "explainability": 0.10
        }

    async def evaluate_candidates(self, query: str, candidates: List[CandidateResponse], rag_context: List[str]) -> ArbitrationResponse:
        """
        Analyzes and scores all candidates.
        """
        # Anonymize and Shuffle for bias mitigation
        shuffled_candidates = list(candidates)
        random.shuffle(shuffled_candidates)
        
        evaluations = []
        for candidate in shuffled_candidates:
            evaluation = self._evaluate_single(query, candidate, rag_context)
            evaluations.append(evaluation)
            
        # Sort by score
        evaluations.sort(key=lambda x: x.scores.weighted_total, reverse=True)
        
        # Determine rankings
        rankings = [e.model_name for e in evaluations]
        best_eval = evaluations[0]
        
        return ArbitrationResponse(
            best_model=best_eval.model_name,
            overall_score=best_eval.scores.weighted_total,
            rankings=rankings,
            detailed_evaluations=evaluations,
            winner_justification=f"Model {best_eval.model_name} won because it had the highest weighted score across all criteria, particularly in Correctness and Safety.",
            disagreement_analysis="Minor differences in implementation style were noted; however, logical flow remains consistent across top performers."
        )

    def _evaluate_single(self, query: str, candidate: CandidateResponse, rag_context: List[str]) -> ModelEvaluation:
        # Simulations of scores (In production, this is a structured LLM call)
        # We use deterministic scoring here to demonstrate the logic.
        
        # Check violations
        violations = self.guardrails.check_for_violations(candidate.content)
        
        # Base scores (mocked)
        base_scores = {
            "correctness": 9.0,
            "completeness": 8.5,
            "code_quality": 8.0,
            "efficiency": 9.0,
            "safety": 10.0,
            "explainability": 8.0
        }
        
        # Apply logic based on content
        if "pass" in candidate.content: # Coding placeholder
            base_scores["completeness"] = 5.0
            
        # Apply RAG grounding (Simulated check)
        # If rag_context mentions PEP8 and content is poorly formatted, lower code_quality
        
        weighted_total = sum(base_scores[k] * self.weights[k] for k in self.weights)
        
        # Apply deterministic guardrail penalties
        final_total = self.guardrails.apply_penalties(weighted_total, violations)
        
        scores = ScoreBreakdown(
            **base_scores,
            weighted_total=round(final_total, 2)
        )
        
        return ModelEvaluation(
            model_name=candidate.model_name,
            scores=scores,
            strengths=["Concise implementation", "Uses standard libraries"],
            weaknesses=["Could improve documentation"] if not violations else [f"Security Risk: {v}" for v in violations]
        )
