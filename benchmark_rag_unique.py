import time
import numpy as np
from app.rag import RAGEngine

def benchmark_rag_unique():
    print("Initializing RAG Engine...")
    engine = RAGEngine()
    
    # Warm up
    print("Warming up...")
    engine.retrieve("warmup query")
        
    print("Starting benchmark (50 iterations with unique queries)...")
    latencies = []
    for i in range(50):
        # Unique query each time to bypass LRU cache
        query = f"Unique query number {i} for latency testing {time.time()}"
        
        start_time = time.perf_counter()
        engine.retrieve(query)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)
        
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    
    print(f"\nResults (Unique Queries - Inference only):")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"P95 Latency: {p95_latency:.2f} ms")

if __name__ == "__main__":
    benchmark_rag_unique()
