# Meta-AI Answer Arbitration System

## Overview
A production-grade system designed to evaluate, rank, and arbitrate between multiple LLM outputs. Instead of generating answers, this system acts as a high-precision Judge, using RAG-grounded standards and deterministic safety guardrails.

## Key Features
- **Multi-LLM Orchestration**: Parallel async calls to GPT-4, Claude 3.5, Gemini 1.5, and Grok.
- **AI-as-Judge Evaluator**: Comprehensive side-by-side analysis using weighted scoring.
- **RAG-Grounded Metrics**: Evaluation against retrieved coding standards and security best practices.
- **Deterministic Guardrails**: Real-time penalty system for security vulnerabilities (e.g., `eval()`) and hallucinations.
- **Bias Mitigation**: Blind evaluation and randomized ordering of candidates.

## System Components
1. **FastAPI Backend**: Asynchronous request handling and orchestration.
2. **FAISS Vector DB**: Stores and retrieves evaluation rubrics.
3. **Guardrail Engine**: Regex-based failure detection.
4. **Scoring Logic**: Weighted aggregation: Correctness (40%) > Safety (15%) = Code Quality (15%) > others.

## Setup & Usage
1. Install dependencies: `pip install -r requirements.txt`
2. Run the application: `uvicorn app.main:app --reload`
3. Endpoint: `POST /evaluate`
