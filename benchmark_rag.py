import time
import numpy as np
from app.rag import RAGEngine

def benchmark_rag():
    print("Initializing RAG Engine...")
    engine = RAGEngine()
    
    query = "How to write Python code for CSV handling?"
    
    # Warm up
    print("Warming up...")
    for _ in range(5):
        engine.retrieve(query)
        
    print("Starting benchmark (100 iterations)...")
    latencies = []
    for _ in range(100):
        start_time = time.perf_counter()
        engine.retrieve(query)
        end_time = time.perf_counter()
        latencies.append((end_time - start_time) * 1000)
        
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    
    print(f"\nResults:")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"P95 Latency: {p95_latency:.2f} ms")
    print(f"P99 Latency: {p99_latency:.2f} ms")

if __name__ == "__main__":
    benchmark_rag()
