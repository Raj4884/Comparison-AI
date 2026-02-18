import faiss
import numpy as np
from fastembed import TextEmbedding
from typing import List, Dict
from functools import lru_cache

class RAGEngine:
    """
    Optimized Retrieval-Augmented Generation layer for evaluation standards.
    Uses FastEmbed (ONNX) and LRU cache for ultra-low latency.
    """
    def __init__(self):
        # fastembed is significantly faster than sentence-transformers on CPU
        # Model: BAAI/bge-small-en-v1.5 is small, fast, and high-performance
        self.model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        self.dimension = 384 
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
        
        # Seed with initial standards
        self._seed_standards()

    def _seed_standards(self):
        standards = [
            {"id": "py_std_1", "text": "Python Coding: Prefer PEP8. Use type hints. Avoid global variables. Favor list comprehensions."},
            {"id": "sec_std_1", "text": "Security: No eval() or exec(). Sanitize user input. Use parameterized SQL queries. No hardcoded secrets."},
            {"id": "perf_std_1", "text": "Performance: Favor O(n log n) or better for sorting. Use generators for large datasets. Avoid redundant database calls."},
            {"id": "qual_std_1", "text": "Code Quality: Clear docstrings for classes and functions. Maintainable and DRY code. Consistent naming conventions."}
        ]
        
        texts = [s["text"] for s in standards]
        # fastembed model.embed returns a generator
        embeddings = list(self.model.embed(texts))
        self.index.add(np.array(embeddings).astype('float32'))
        self.documents.extend(standards)

    @lru_cache(maxsize=128)
    def _get_query_embedding(self, query: str) -> np.ndarray:
        """Cached embedding generation for repeated queries."""
        # result is a generator, take first element
        embedding = list(self.model.embed([query]))[0]
        return np.array(embedding).astype('float32')

    def retrieve(self, query: str, top_k: int = 2) -> List[str]:
        """
        Retrieves relevant evaluation standards based on the query.
        """
        # Get embedding (cached if query repeated)
        query_vector = self._get_query_embedding(query).reshape(1, -1)
        
        # Search index
        _, indices = self.index.search(query_vector, top_k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx]["text"])
        return results
