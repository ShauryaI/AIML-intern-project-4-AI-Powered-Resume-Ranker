import os
from datetime import datetime
import re
import pdfplumber
import spacy
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_file, send_from_directory
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy.orm import sessionmaker, Session
from werkzeug.utils import secure_filename
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

# Load environment variables
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")  # format: postgresql://user:pass@localhost:5432/resume_db

app = Flask(__name__)
app.secret_key = 'your_secret_key_here' # Flask-Login requires a secret key for sessions
app.config['UPLOAD_FOLDER'] = 'uploads'
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
nlp = spacy.load("en_core_web_sm")

# --- Auth Setup ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id, username):
        self.id = id
        self.username = username

@login_manager.user_loader
def load_user(user_id):
    with engine.connect() as conn:
        res = conn.execute(text("SELECT id, username FROM users WHERE id = :id"), {"id": user_id}).mappings().first()
        return User(res['id'], res['username']) if res else None

# --- Auth Routes ---
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        user = request.form.get('username')
        # Hash the password for security
        hashed_pw = generate_password_hash(request.form.get('password'))
        with SessionLocal() as session:
            session.execute(text("INSERT INTO users (username, password) VALUES (:u, :p)"), {"u": user, "p": hashed_pw})
            session.commit()
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = request.form.get('username')
        pw = request.form.get('password')
        with engine.connect() as conn:
            res = conn.execute(text("SELECT * FROM users WHERE username = :u"), {"u": user}).mappings().first()
            if res and check_password_hash(res['password'], pw):
                login_user(User(res['id'], res['username']))
                return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

def extract_text_from_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = "".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    return text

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

def preprocess(text):
    """
    Cleans the text for NLP analysis:
    1. Converts to lowercase
    2. Removes punctuation and stopwords
    3. Lemmatizes words to their base form
    """
    # Create a SpaCy document
    doc = nlp(text.lower())

    # Filter tokens: keep only alphabetic words and ignore stopwords
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]

    return " ".join(tokens)

def extract_skills_dynamically(text):
    doc = nlp(text)
    skills = []

    # Extract Proper Nouns (PROPN) and Nouns (NOUN)
    # This captures words like 'Python', 'AWS', 'React', 'Management'
    for token in doc:
        if token.pos_ in ["PROPN", "NOUN"] and not token.is_stop:
            skills.append(token.text.lower())

    # Extract Multi-word skills (Noun Chunks)
    # This captures 'Machine Learning', 'Data Analysis', etc.
    blacklist = ["years", "experience", "candidate", "job"] # Because this is "unsupervised," it might occasionally pick up non-skill nouns (like "years" or "experience").
    for chunk in doc.noun_chunks:
        clean_chunk = chunk.text.lower().strip()
        if not any(stop in clean_chunk for stop in ["the", "a", "an"]):
            if clean_chunk not in blacklist:
                skills.append(clean_chunk)

    # Return unique skills, filtered for length to avoid noise
    return list(set([s for s in skills if len(s) > 1]))

@app.route('/')
@login_required
def index():
    # Fetch history from DB for display
    with engine.connect() as conn:
        query = text("SELECT * FROM rankings ORDER BY created_at DESC")
        history = conn.execute(query).mappings().all()
    return render_template('index.html', history=history)


@app.route('/rank', methods=['POST'])
@login_required
def rank():
    jd_input = request.form.get('jd')
    uploaded_files = request.files.getlist('resumes')

    results = []
    # Logic to process files, calculate TF-IDF, and insert into PostgreSQL
    # (Simple skill list for demo; expand as needed)
    # target_skills = ["python", "sql", "aws", "docker", "react", "machine learning"]
    # jd_skills = [s for s in target_skills if s in jd_input.lower()]

    # Dynamically identify skills from the JD
    jd_skills = extract_skills_dynamically(jd_input)

    for resume_file in uploaded_files:
        # Secure the filename (removes special characters/paths)
        original_name = secure_filename(resume_file.filename)

        # Define the full save path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_filename = f"{timestamp}_{original_name}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)

        # Save the file to the 'uploads' folder
        resume_file.save(save_path)

        # raw_text = extract_text(resume_file)
        raw_text = extract_text_from_pdf(save_path)
        contact = extract_contact(raw_text)
        clean_resume = preprocess(raw_text)
        clean_jd = preprocess(jd_input)
        # found_skills = [s for s in target_skills if s in raw_text.lower()]

        # Dynamically identify skills from the Resume
        found_skills = extract_skills_dynamically(raw_text)

        # Scoring & Gap Analysis
        matched = set(jd_skills).intersection(set(found_skills))
        missing = set(jd_skills).difference(set(found_skills))

        # TF-IDF Score
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform([jd_input.lower(), raw_text.lower()])
        score = float(round(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0] * 100, 2))

        # Save to PostgreSQL
        with SessionLocal() as session:
            query = text("""
                    INSERT INTO rankings (candidate_name, filename, email, phone, score, matched_skills, missing_skills)
                    VALUES (:name, :fname, :email, :phone, :score, :matched, :missing)
                """)
            session.execute(query, {
                "name": original_name, "fname": unique_filename, "email": contact["Email"], "phone": contact["Phone"],
                "score": score, "matched": ", ".join(matched), "missing": ", ".join(missing)
            })
            session.commit()

    return redirect(url_for('index'))


# Route to delete a candidate
@app.route('/delete/<int:id>', methods=['POST'])
@login_required
def delete_candidate(id):
    with SessionLocal() as session:
        session.execute(text("DELETE FROM rankings WHERE id = :id"), {"id": id})
        session.commit()
    return redirect(url_for('index'))

# Route to export CSV
@app.route('/export')
@login_required
def export_csv():
    with engine.connect() as conn:
        df = pd.read_sql("SELECT * FROM rankings ORDER BY score DESC", conn)

    filename = "HR_Rankings.csv"
    df.to_csv(filename, index=False)
    return send_file(filename, as_attachment=True)

@app.route('/view_resume/<filename>')
@login_required
def view_resume(filename):
    # This looks for the file in the 'uploads' folder defined in your app config
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)