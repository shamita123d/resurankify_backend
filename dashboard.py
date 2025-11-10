import pandas as pd
import requests
import streamlit as st
import mammoth
from pdfminer.high_level import extract_text as extract_pdf_text
import io

# Backend API endpoint
BACKEND_URL = "http://localhost:5000/api/rank"

# Page setup
st.set_page_config(page_title="ResuRankify Dashboard", layout="centered")
st.title("🧠 ResuRankify – AI Resume Ranking Dashboard")

st.markdown("""
This dashboard uses **BERT + spaCy + NLP** to rank resumes by analyzing both
**semantic similarity** and **skill match** with the job description.
""")

# ------------------- Text Extraction Helper -------------------
def extract_text_from_file(uploaded_file):
    """Extract readable text from uploaded PDF, DOCX, or TXT."""
    text = ""
    try:
        if uploaded_file.name.endswith(".pdf"):
            # Use pdfminer for better PDF text extraction
            text = extract_pdf_text(uploaded_file)
        elif uploaded_file.name.endswith(".docx"):
            # Use mammoth for DOCX files
            result = mammoth.extract_raw_text(uploaded_file)
            text = result.value
        else:
            # Plain text
            text = uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        st.warning(f"⚠️ Could not extract text from {uploaded_file.name}: {e}")
    return text.strip()

# ------------------- UI Inputs -------------------
job_description = st.text_area(
    "📝 Job Description",
    height=150,
    placeholder="Paste the job description here..."
)

skills_input = st.text_input(
    "💡 Preferred Skills (comma-separated)",
    placeholder="e.g., python, flask, nlp"
)

uploaded_files = st.file_uploader(
    "📂 Upload Resumes (PDF, DOCX, or TXT)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)

# ------------------- Rank Button -------------------
if st.button("🚀 Rank Resumes"):
    if not job_description or not skills_input or not uploaded_files:
        st.warning("⚠️ Please fill all fields and upload at least one resume.")
    else:
        resumes_data = []
        for file in uploaded_files:
            text = extract_text_from_file(file)
            if text:
                resumes_data.append({"name": file.name, "text": text})
            else:
                st.error(f"❌ Failed to extract text from {file.name}")

        if not resumes_data:
            st.error("No valid resumes found. Try again with readable files.")
        else:
            payload = {
                "job_description": job_description,
                "preferred_skills": [s.strip().lower() for s in skills_input.split(",")],
                "resumes": resumes_data
            }

            with st.spinner("⏳ Ranking resumes..."):
                try:
                    response = requests.post(BACKEND_URL, json=payload)
                    response.raise_for_status()
                    data = response.json().get("results", [])

                    if not data:
                        st.error("No results received. Check backend connection.")
                    else:
                        df = pd.DataFrame(data)
                        st.success("✅ Ranking Completed!")

                        # Display nicely formatted DataFrame
                        st.dataframe(
                            df[["rank", "name", "match_score", "semantic_score", "skill_score", "length_score"]],
                            use_container_width=True
                        )

                        # Highlight top candidate
                        best = df.iloc[0]
                        score = best['match_score']
                        color = "green" if score >= 80 else "orange" if score >= 60 else "red"
                        st.markdown(
                            f"🏆 **Top Candidate:** <span style='color:{color}'>{best['name']}</span> "
                            f"with <b>{score:.1f}%</b> match",
                            unsafe_allow_html=True
                        )

                except Exception as e:
                    st.error(f"Error connecting to backend: {e}")
