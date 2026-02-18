import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict

class RAGEngine:
    """
    Retrieval-Augmented Generation layer for evaluation standards.
    """
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = 384  # Dimension of MiniLM-L6-v2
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
        embeddings = self.model.encode(texts)
        self.index.add(np.array(embeddings).astype('float32'))
        self.documents.extend(standards)

    def retrieve(self, query: str, top_k: int = 2) -> List[str]:
        """
        Retrieves relevant evaluation standards based on the query.
        """
        query_vector = self.model.encode([query])
        _, indices = self.index.search(np.array(query_vector).astype('float32'), top_k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx]["text"])
        return results
