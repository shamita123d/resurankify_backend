# utils.py
import io
from typing import List
import PyPDF2

# Skills database (expandable)
SKILLS_DB: List[str] = [
    "python", "java", "c++", "c#", "javascript", "typescript", "react", "node",
    "django", "flask", "spring", "sql", "mysql", "postgresql", "mongodb",
    "docker", "kubernetes", "aws", "azure", "gcp", "nlp", "machine learning",
    "deep learning", "tensorflow", "pytorch", "rest api", "html", "css",
    "git", "ci/cd", "linux", "redis"
]

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text safely from PDF bytes."""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        texts = []
        for page in reader.pages:
            txt = page.extract_text()
            if txt:
                texts.append(txt)
        return "\n".join(texts).strip()
    except Exception:
        return ""

def basic_skill_extract(text: str, skills_db: List[str] = None) -> List[str]:
    """Simple keyword-based skill extractor."""
    if skills_db is None:
        skills_db = SKILLS_DB

    text_low = text.lower()
    found = [skill for skill in skills_db if skill in text_low]

    # Remove duplicates preserving order
    seen = set()
    unique_skills = []
    for s in found:
        if s not in seen:
            seen.add(s)
            unique_skills.append(s)
    return unique_skills
