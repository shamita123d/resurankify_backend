# ranker.py
import re
import numpy as np
import redis
import spacy
from sentence_transformers import SentenceTransformer, util
from utils import basic_skill_extract

class ResumeRanker:
    def __init__(self, model_name="all-MiniLM-L6-v2", redis_url="redis://localhost:6379/0"):
        self.model_name = model_name
        self.redis_url = redis_url
        self.model = None
        self.nlp = None
        self.redis_client = None
        self.model_loaded = False
        self._load_resources()

    def _load_resources(self):
        self.model = SentenceTransformer(self.model_name)
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            self.nlp = None
        try:
            self.redis_client = redis.from_url(self.redis_url)
            self.redis_client.ping()
        except Exception:
            self.redis_client = None
        self.model_loaded = True

    def _embed_text(self, text: str, cache_key: str = None):
        if self.redis_client and cache_key:
            cached = self.redis_client.get(cache_key)
            if cached:
                return np.frombuffer(cached, dtype=np.float32)
        emb = self.model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        if self.redis_client and cache_key:
            self.redis_client.set(cache_key, emb.tobytes(), ex=86400)
        return emb

    def _cosine_pct(self, a: np.ndarray, b: np.ndarray):
        sim = util.cos_sim(a, b)
        try:
            val = float(sim.cpu().numpy())
        except Exception:
            val = float(sim)
        pct = max(0.0, (val + 1.0) / 2.0) * 100
        return pct

    def rank_resumes(self, job_description, resumes, preferred_skills=None, weights=None):
        if weights is None:
            weights = {"semantic": 0.6, "skill": 0.3, "length": 0.1}

        job_emb = self._embed_text(job_description.strip(), cache_key=f"emb:job:{abs(hash(job_description))}")
        results = []

        for idx, r in enumerate(resumes):
            name = r.get("name") or f"Resume_{idx+1}"
            text = (r.get("text") or "").strip()
            snippet = re.sub(r"\s+", " ", text)[:300]

            res_emb = self._embed_text(text if text else " ", cache_key=f"emb:resume:{abs(hash(text))}")
            semantic_pct = self._cosine_pct(job_emb, res_emb)

            # Skill extraction
            try:
                if self.nlp:
                    doc = self.nlp(text.lower())
                    tokens = set([t.lemma_ for t in doc if (t.pos_ in ("NOUN", "PROPN")) and len(t.text) > 2])
                    detected_skills = list(tokens)
                else:
                    detected_skills = basic_skill_extract(text)
            except Exception:
                detected_skills = basic_skill_extract(text)

            # Skill score
            if preferred_skills:
                pref = [p.lower() for p in preferred_skills]
                match_count = len([p for p in pref if any(p in s for s in detected_skills)])
                skill_pct = (match_count / max(1, len(pref))) * 100
            else:
                skill_pct = min(100, (len(detected_skills) / 6) * 100)

            # Length score
            wc = len(re.findall(r"\w+", text))
            length_pct = min(100, (wc / 1500) * 100)

            final_score = (
                weights['semantic'] * semantic_pct
                + weights['skill'] * skill_pct
                + weights['length'] * length_pct
            )

            results.append({
                "name": name,
                "semantic_score": round(semantic_pct, 2),
                "skill_score": round(skill_pct, 2),
                "length_score": round(length_pct, 2),
                "match_score": round(final_score, 2),
                "keywords_matched": detected_skills,
                "snippet": snippet
            })

        results_sorted = sorted(results, key=lambda x: x["match_score"], reverse=True)
        for i, r in enumerate(results_sorted, start=1):
            r["rank"] = i
        return results_sorted
