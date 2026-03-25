import streamlit as st
import pdfplumber
import spacy
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import text

# --- 1. Database & NLP Setup ---
st.set_page_config(page_title="AI Resume Ranker", layout="wide")
conn = st.connection("postgresql", type="sql")  # Streamlit SQL Connection

def init_db():
    with conn.session as s:
        s.execute(text("""
            CREATE TABLE IF NOT EXISTS rankings (
                id SERIAL PRIMARY KEY,
                candidate_name TEXT,
                email TEXT,
                phone TEXT,
                score FLOAT,
                matched_skills TEXT,
                missing_skills TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """))
        s.commit()


init_db()
nlp = spacy.load("en_core_web_sm")

# --- 2. Logic Functions ---
def extract_text(file):
    with pdfplumber.open(file) as pdf:
        return "".join([p.extract_text() for p in pdf.pages if p.extract_text()])

def extract_contact(text):
    # 1. Email Extraction
    emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)

    # 2. Advanced Phone Extraction for +91-XXXXXXXXXX
    # This non-capturing pattern specifically looks for:
    # Optional '+' -> 1-3 digits -> optional '-' or ' ' -> 10 digits
    phone_pattern = r'(?:\+?\d{1,3}[-.\s]?)?\d{10}'

    # We use re.finditer to avoid "tuple" issues caused by parentheses in findall
    phones = [match.group() for match in re.finditer(phone_pattern, text)]

    # 3. Clean up formatting (removes any leading/trailing whitespace)
    cleaned_phones = [p.strip() for p in phones]

    return {
        "Email": emails[0] if emails else "N/A",
        "Phone": cleaned_phones[0] if cleaned_phones else "N/A"
    }

# --- 3. UI & Processing ---
st.title("🚀 AI Resume Ranker with PostgreSQL")

jd_input = st.text_area("Paste Job Description:")
uploaded_files = st.file_uploader("Upload Resumes", type="pdf", accept_multiple_files=True)

if st.button("Rank & Save to DB") and jd_input and uploaded_files:
    results = []
    # (Simple skill list for demo; expand as needed)
    target_skills = ["python", "sql", "aws", "docker", "react", "machine learning"]
    jd_skills = [s for s in target_skills if s in jd_input.lower()]

    for file in uploaded_files:
        raw_text = extract_text(file)
        contact = extract_contact(raw_text)
        found_skills = [s for s in target_skills if s in raw_text.lower()]

        # Scoring & Gap Analysis
        matched = set(jd_skills).intersection(set(found_skills))
        missing = set(jd_skills).difference(set(found_skills))

        # TF-IDF Score
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform([jd_input.lower(), raw_text.lower()])
        score = float(round(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0] * 100, 2))

        # Save to PostgreSQL
        with conn.session as s:
            query = text("""
                INSERT INTO rankings (candidate_name, email, phone, score, matched_skills, missing_skills)
                VALUES (:name, :email, :phone, :score, :matched, :missing)
            """)
            s.execute(query, {
                "name": file.name, "email": contact["Email"], "phone": contact["Phone"],
                "score": score, "matched": ", ".join(matched), "missing": ", ".join(missing)
            })
            s.commit()

    st.success("Analysis complete! Data saved to PostgreSQL.")

# --- 4. Historical View with Search & Delete ---
st.divider()
st.subheader("📜 Candidate Database Management")

# Search Filters (From previous step)
search_name = st.text_input("Search by Name to Delete/View")

# Fetch Data
query = "SELECT * FROM rankings"
params = {}
if search_name:
    query += " WHERE candidate_name ILIKE :name"
    params["name"] = f"%{search_name}%"
query += " ORDER BY created_at DESC"

history_df = conn.query(query, params=params, ttl=0)

if not history_df.empty:
    # Header Row
    cols = st.columns([2, 2, 1, 1, 1])
    cols[0].write("**Candidate**")
    cols[1].write("**Email**")
    cols[2].write("**Score**")
    cols[3].write("**Date**")
    cols[4].write("**Action**")

    # Data Rows
    for index, row in history_df.iterrows():
        cols = st.columns([2, 2, 1, 1, 1])
        cols[0].write(row['candidate_name'])
        cols[1].write(row['email'])
        cols[2].write(f"{row['score']}%")
        cols[3].write(row['created_at'].strftime("%Y-%m-%d"))

        # Unique key for each button using the database ID
        if cols[4].button("🗑️ Delete", key=f"del_{row['id']}"):
            with conn.session as s:
                s.execute(text("DELETE FROM rankings WHERE id = :id"), {"id": row['id']})
                s.commit()
            st.success(f"Deleted {row['candidate_name']}")
            st.rerun()  # Refresh the page to update the list
else:
    st.info("No records found in the database.")

# HR Download Option
#csv = history_df.to_csv(index=False).encode('utf-8')
#st.download_button("📩 Download Full DB Report", csv, "HR_History_Report.csv", "text/csv")
