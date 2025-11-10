# app.py
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from ranker import ResumeRanker
from utils import extract_text_from_pdf_bytes

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
MODEL_NAME = os.environ.get("MODEL_NAME", "all-MiniLM-L6-v2")

app = Flask(__name__)

# ✅ CORS setup: allow local dev + deployed frontend
CORS(
    app,
    resources={r"/api/*": {"origins": [
        "http://localhost:5173",                     # local frontend
        "https://resurankify-frontend.onrender.com" # deployed frontend
    ]}},
    supports_credentials=True,
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"]
)

ranker = ResumeRanker(model_name=MODEL_NAME, redis_url=REDIS_URL)

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": ranker.model_loaded}), 200

@app.route("/api/rank", methods=["POST"])
def rank():
    """
    Expects JSON or multipart/form-data:
    - job_description: string
    - preferred_skills: optional list of strings
    - resumes: optional array of objects { "name": "...", "text": "..." }
    - Or upload PDF files with key 'files' (multipart)
    """
    if request.content_type and "multipart/form-data" in request.content_type:
        job_description = request.form.get("job_description", "")
        pref_skills_raw = request.form.get("preferred_skills", "")
        preferred_skills = [s.strip().lower() for s in pref_skills_raw.split(",")] if pref_skills_raw else []
        resumes = []
        if 'files' in request.files:
            files = request.files.getlist('files')
            for f in files:
                try:
                    text = extract_text_from_pdf_bytes(f.read())
                except Exception:
                    text = ""
                resumes.append({"name": f.filename, "text": text})
    else:
        data = request.get_json(force=True)
        job_description = data.get("job_description", "")
        preferred_skills = [s.strip().lower() for s in (data.get("preferred_skills") or [])]
        resumes = data.get("resumes", [])

    if not job_description or not resumes:
        return jsonify({"error": "job_description and resumes are required"}), 400

    try:
        results = ranker.rank_resumes(
            job_description=job_description,
            resumes=resumes,
            preferred_skills=preferred_skills
        )
        return jsonify({"results": results}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
