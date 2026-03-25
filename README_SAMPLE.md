## How the Readme should be ##

# 🚀 AI-Powered Resume Ranker

An automated recruitment tool that ranks PDF resumes against a Job Description using NLP (Natural Language Processing) and TF-IDF scoring.

## ✨ Features
- **PDF Text Extraction**: Parses resumes using `pdfplumber`.
- **NLP Preprocessing**: Lemmatization and stop-word removal via `SpaCy`.
- **Contact Parser**: Automatically extracts Emails and Phone Numbers using Regex.
- **Skill-Gap Analysis**: Highlights matched and missing technical skills.
- **Ranking Engine**: Calculates similarity scores using `TF-IDF` and `Cosine Similarity`.
- **Database Integration**: Saves all rankings and candidate info into **PostgreSQL**.
- **HR Dashboard**: Built with `Streamlit`, featuring CSV export functionality.

## 🛠️ Tech Stack
- **Language**: Python 3.x
- **NLP**: SpaCy, Scikit-Learn
- **Database**: PostgreSQL (SQLAlchemy)
- **Frontend**: Streamlit

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd AI-Powered-Resume-Ranker

## Install dependencies

pip install -r requirements.txt
python -m spacy download en_core_web_sm

## Configure Database:
Create a .streamlit/secrets.toml file and add your PostgreSQL credentials:

[connections.postgresql]
dialect = "postgresql"
host = "localhost"
database = "resume_db"
username = "postgres"
password = "your_password"

## Run the Application
streamlit run app.py

## Usage

1. Paste the Job Description in the sidebar.
2. Upload one or multiple PDF Resumes.
3. Click "Analyze & Rank".
4. View the ranking table and download the HR Report.