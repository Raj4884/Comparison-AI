import re
from typing import List, Dict

class GuardrailEngine:
    """
    Deterministic rules to detect common failures or safety issues.
    """
    def __init__(self):
        self.penalties = {
            "security_vulnerability": 5.0,
            "hallucination_pattern": 4.0,
            "incompleteness": 2.0
        }

    def check_for_violations(self, content: str) -> List[str]:
        violations = []
        
        # Security checks
        if "eval(" in content or "exec(" in content:
            violations.append("security_vulnerability")
        
        # Hardcoded secrets mock check
        if re.search(r"password\s*=\s*['\"].+['\"]", content, re.I):
             violations.append("security_vulnerability")

        # Hallucination indicators (mocked)
        if "import nonexistent_lib" in content:
            violations.append("hallucination_pattern")
            
        # Incompleteness check
        if len(content.split()) < 20:
            violations.append("incompleteness")
            
        return violations

    def apply_penalties(self, base_score: float, violations: List[str]) -> float:
        total_penalty = sum(self.penalties.get(v, 0) for v in violations)
        return max(0.0, base_score - total_penalty)
