from fastapi import FastAPI, HTTPException
from app.models.schemas import EvaluationQuery, ArbitrationResponse
from app.orchestrator import MultiLLMOrchestrator
from app.rag import RAGEngine
from app.evaluator import AIEvaluator
from app.guardrails import GuardrailEngine

app = FastAPI(
    title="Meta-AI Answer Arbitration System",
    description="A production-style system to evaluate and rank AI responses.",
    version="1.0.0"
)

# Initialize components
orchestrator = MultiLLMOrchestrator()
rag_engine = RAGEngine()
guardrails = GuardrailEngine()
evaluator = AIEvaluator(guardrails)

@app.get("/")
async def root():
    return {"status": "Meta-AI Arbitration System is Online"}

@app.post("/evaluate", response_model=ArbitrationResponse)
async def evaluate_query(query_data: EvaluationQuery):
    """
    Main arbitration endpoint.
    1. Collect answers from multiple LLMs.
    2. Retrieve RAG grounded standards.
    3. Evaluate and score candidates.
    4. Apply deterministic guardrails.
    5. Return arbitrated result.
    """
    try:
        # 1. Orchestrate Multi-LLM calls
        candidates = await orchestrator.get_responses(query_data.query)
        
        # 2. RAG Retrieval
        context = rag_engine.retrieve(query_data.query)
        
        # 3 & 4. Evaluate & Score (with Guardrails inside)
        result = await evaluator.evaluate_candidates(query_data.query, candidates, context)
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
