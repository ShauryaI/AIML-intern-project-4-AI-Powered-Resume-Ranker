# AIML-intern-project-4-AI-Powered-Resume-Ranker
Rank resumes for a job profile using NLP techniques.

## Actions Performed ##
1. Extract text from PDF resumes
2. Preprocess text using SpaCy
3. Vectorize using TF-IDF
4. Create a scoring algorithm based on job description keywords
5. Rank candidates
6. Build a web UI to upload resumes and show ranks
7. Add download option for HR reports

## File Description ##
AI-Powered-Resume-Ranker/
├── app.py             # Main Flask logic
├── app_streamlit.py   # Main logic with Streamlit
├── templates/         # HTML files
│   └── index.html
│   └── login.html
│   └── signup.html
├── static/            # CSS and JS
├── uploads/           # Temporary storage for PDFs, files deleted in GIT
├── .env               # Database credentials
├── .gitignore         # Ignore .env and uploads/
└── requirements.txt
└── HR_Rankings.csv    # Exported file
└── deliverables       # Screenshots

## Deliverables ##
1. Flask app: This is a Flask app, not deployed on server. Run with cmd >>> python app.py
2. Scoring algorithm: Explained in project report (AI-Powered-Resume-Ranker.pdf)
3. UI: login.png, signup.png, tracker.png
4. sample outputs: tracker.png