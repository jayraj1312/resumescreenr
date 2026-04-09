from flask import Flask, render_template, request, jsonify, redirect, session, send_file
import sqlite3
import hashlib
import fitz
import numpy as np
import re
import os
import pickle
import base64
import io
from functools import wraps
from email.mime.text import MIMEText

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from google.auth.transport.requests import Request
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-change-me")

KNOWN_SKILLS = {
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "go", "rust",
    "sql", "mysql", "postgresql", "mongodb", "sqlite", "html", "css", "react",
    "flask", "django", "fastapi", "node", "node.js", "express", "spring", "aws",
    "azure", "gcp", "docker", "kubernetes", "git", "github", "linux", "rest api",
    "api", "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
    "pandas", "numpy", "scikit-learn", "data analysis", "power bi", "tableau",
    "excel", "communication", "leadership", "problem solving", "agile", "scrum",
}

COURSE_LIBRARY = {
    "docker": ["Docker for Beginners", "Containerization Fundamentals"],
    "kubernetes": ["Kubernetes Fundamentals", "K8s for Developers"],
    "aws": ["AWS Cloud Practitioner Essentials", "AWS for Developers"],
    "react": ["React Foundations", "Frontend Development with React"],
    "sql": ["SQL Basics", "Database Querying Essentials"],
    "machine learning": ["Machine Learning Foundations", "Applied ML Projects"],
    "python": ["Python Programming Essentials", "Python for Data and Web Apps"],
    "communication": ["Professional Communication", "Interview Communication Skills"],
}

ROLE_LIBRARY = [
    {
        "title": "Backend Developer",
        "skills": {"python", "java", "sql", "flask", "django", "fastapi", "api", "rest api", "mongodb", "postgresql"},
        "keywords": {"backend", "server", "database", "api", "microservice"},
    },
    {
        "title": "Frontend Developer",
        "skills": {"javascript", "typescript", "html", "css", "react", "node"},
        "keywords": {"frontend", "ui", "ux", "responsive", "web"},
    },
    {
        "title": "Full Stack Developer",
        "skills": {"javascript", "react", "node", "python", "sql", "html", "css", "api"},
        "keywords": {"full stack", "end-to-end", "frontend", "backend", "web"},
    },
    {
        "title": "Data Analyst",
        "skills": {"python", "sql", "excel", "power bi", "tableau", "pandas", "data analysis"},
        "keywords": {"analytics", "dashboard", "reporting", "business", "insight"},
    },
    {
        "title": "Machine Learning Engineer",
        "skills": {"python", "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn", "nlp"},
        "keywords": {"model", "ml", "training", "prediction", "ai"},
    },
    {
        "title": "DevOps Engineer",
        "skills": {"docker", "kubernetes", "aws", "azure", "gcp", "linux", "git"},
        "keywords": {"deployment", "cloud", "infrastructure", "ci/cd", "automation"},
    },
]

INTERVIEW_TEMPLATES = {
    "Backend Developer": [
        "Walk me through a backend project you built and explain the API design decisions you made.",
        "How would you optimize a slow database-backed endpoint in production?",
        "Tell me about a bug you debugged in a server-side application and how you fixed it.",
    ],
    "Frontend Developer": [
        "Describe a frontend project you built and how you handled state, UI structure, and responsiveness.",
        "How do you improve performance in a React or JavaScript-heavy interface?",
        "Tell me about a time you improved usability or fixed a frustrating UI issue.",
    ],
    "Full Stack Developer": [
        "Explain a project where you worked on both frontend and backend responsibilities.",
        "How would you design a feature from database schema to user interface?",
        "Tell me about a time you coordinated API and UI changes together.",
    ],
    "Data Analyst": [
        "Describe an analytics project where you turned raw data into a useful decision or dashboard.",
        "How do you validate data quality before presenting insights?",
        "Tell me about a time your analysis changed a recommendation or business decision.",
    ],
    "Machine Learning Engineer": [
        "Explain an ML project you worked on, including the problem, data, model choice, and evaluation.",
        "How would you improve a model that performs well in training but poorly in real use?",
        "Tell me about a challenge you faced while preparing data or evaluating a model.",
    ],
    "DevOps Engineer": [
        "Describe a deployment or automation workflow you built and why it improved reliability.",
        "How would you investigate and recover from a broken production deployment?",
        "Tell me about a time you used cloud or container tools to simplify operations.",
    ],
}


class OfflineSentenceEncoder:
    def __init__(self):
        self.dimensions = sorted(KNOWN_SKILLS.union({
            "backend", "frontend", "developer", "analysis", "cloud", "deployment",
            "project", "experience", "education", "database", "api", "design",
            "machine", "learning", "communication", "leadership"
        }))

    def _encode_single(self, text):
        lowered = normalize_text(text)
        vector = np.zeros(len(self.dimensions), dtype=np.float32)
        for index, token in enumerate(self.dimensions):
            if re.search(r"\b" + re.escape(token) + r"\b", lowered):
                vector[index] = 1.0
        if np.linalg.norm(vector) == 0:
            vector[0] = 1.0
        return vector

    def encode(self, texts):
        if isinstance(texts, str):
            return self._encode_single(texts)
        return np.array([self._encode_single(text) for text in texts], dtype=np.float32)


def load_embedding_model():
    try:
        return SentenceTransformer("paraphrase-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        print("Using offline fallback encoder for semantic matching.")
        return OfflineSentenceEncoder()


model = load_embedding_model()

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]
DEFAULT_DATABASE_PATH = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
    "BhorAIHiring",
    "app.db",
)
DATABASE_PATH = os.environ.get("APP_DB_PATH", DEFAULT_DATABASE_PATH)
DATABASE_IS_URI = DATABASE_PATH.startswith("file:")
MEMORY_DB_KEEPALIVE = None


def get_db():
    if not DATABASE_IS_URI:
        os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    return sqlite3.connect(DATABASE_PATH, uri=DATABASE_IS_URI, check_same_thread=False)


def init_db():
    global MEMORY_DB_KEEPALIVE

    if DATABASE_IS_URI and "mode=memory" in DATABASE_PATH and MEMORY_DB_KEEPALIVE is None:
        MEMORY_DB_KEEPALIVE = sqlite3.connect(DATABASE_PATH, uri=True, check_same_thread=False)

    conn = MEMORY_DB_KEEPALIVE or get_db()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY,
            username TEXT UNIQUE,
            password TEXT,
            role TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS resumes(
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            name TEXT,
            email TEXT,
            text TEXT,
            embedding BLOB
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS shortlist(
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            resume TEXT,
            score REAL,
            source TEXT,
            domain TEXT
        )
        """
    )

    conn.commit()
    if conn is not MEMORY_DB_KEEPALIVE:
        conn.close()


def seed_demo_data():
    conn = MEMORY_DB_KEEPALIVE or get_db()
    cur = conn.cursor()

    demo_users = [
        ("admin", "admin123", "admin"),
        ("candidate", "demo123", "candidate"),
    ]

    for username, password, role in demo_users:
        cur.execute("SELECT id FROM users WHERE username=?", (username,))
        if not cur.fetchone():
            cur.execute(
                "INSERT INTO users(username,password,role) VALUES(?,?,?)",
                (username, generate_password_hash(password), role),
            )

    conn.commit()
    if conn is not MEMORY_DB_KEEPALIVE:
        conn.close()


init_db()
seed_demo_data()


def hash_password(password):
    return generate_password_hash(password)


def legacy_hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(stored_password, provided_password):
    if not stored_password:
        return False

    if stored_password.startswith("pbkdf2:") or stored_password.startswith("scrypt:"):
        return check_password_hash(stored_password, provided_password)

    return stored_password == legacy_hash_password(provided_password)


def extract_email(text):
    match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text or "")
    return match.group(0) if match else None


def require_login(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "login required"}), 401
        return view(*args, **kwargs)

    return wrapped


def require_admin(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "login required"}), 401
        if session.get("role") != "admin":
            return jsonify({"error": "admin access required"}), 403
        return view(*args, **kwargs)

    return wrapped


def normalize_text(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def find_known_skills(text):
    lowered = normalize_text(text)
    found = set()

    for skill in KNOWN_SKILLS:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, lowered):
            found.add(skill)

    return sorted(found)


def extract_bullets(text):
    lines = [line.strip() for line in (text or "").splitlines()]
    bullets = []
    for line in lines:
        if len(line) >= 4 and line.startswith(("-", "*", "•")):
            bullets.append(line)
    return bullets


def extract_section(text, section_name, stop_sections):
    if not text:
        return ""

    pattern = re.compile(
        rf"{section_name}\s*(.*?)(?=\b(?:{'|'.join(stop_sections)})\b|$)",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        return ""
    return match.group(1).strip()


def extract_education_items(text):
    matches = re.findall(
        r"\b(B\.?Tech|M\.?Tech|B\.?E|M\.?E|BCA|MCA|BSc|MSc|MBA|Bachelor|Master|Diploma)\b[^,\n.]*",
        text or "",
        re.IGNORECASE,
    )
    return list(dict.fromkeys(match.strip() for match in matches))[:4]


def extract_project_lines(text):
    lines = [line.strip("-* \t") for line in (text or "").splitlines()]
    project_lines = [line for line in lines if len(line.split()) >= 3 and "project" in line.lower()]
    return project_lines[:4]


def estimate_experience_years(text):
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)", text or "", re.IGNORECASE)
    if not matches:
        return None
    return max(float(value) for value in matches)


def parse_resume_profile(resume_text):
    resume_text = resume_text or ""
    stop_sections = ["education", "experience", "skills", "projects", "certifications", "summary", "internships"]

    skills = find_known_skills(resume_text)
    education = extract_education_items(extract_section(resume_text, "education", stop_sections) or resume_text)
    projects = extract_project_lines(extract_section(resume_text, "projects", stop_sections) or resume_text)
    certifications = re.findall(r"\b(certified|certification|certificate)\b[^.\n]*", resume_text, re.IGNORECASE)
    experience_years = estimate_experience_years(resume_text)

    return {
        "skills": skills[:12],
        "education": education[:4],
        "projects": projects[:4],
        "certifications": list(dict.fromkeys(item.strip() for item in certifications))[:4],
        "experience_years": experience_years,
    }


def predict_role_fit(profile, resume_text):
    resume_text = normalize_text(resume_text)
    candidate_skills = set(profile.get("skills", []))
    ranked_roles = []

    for role in ROLE_LIBRARY:
        matched_skills = sorted(candidate_skills.intersection(role["skills"]))
        missing_skills = sorted(role["skills"] - candidate_skills)
        keyword_hits = sum(1 for keyword in role["keywords"] if keyword in resume_text)
        score = min(100, len(matched_skills) * 14 + keyword_hits * 10 + (8 if profile.get("experience_years") else 0))

        reasons = []
        if matched_skills:
            reasons.append(f"Strong overlap in {', '.join(matched_skills[:3])}")
        if profile.get("projects"):
            reasons.append("Project work is present in the resume")
        if keyword_hits:
            reasons.append("Resume language aligns with the role responsibilities")
        if profile.get("experience_years"):
            reasons.append(f"Shows about {profile['experience_years']} years of experience")

        ranked_roles.append({
            "title": role["title"],
            "score": score,
            "matched_skills": matched_skills[:5],
            "missing_skills": missing_skills[:4],
            "why_fit": reasons[:3] or ["Core keywords and skills partially align"],
        })

    ranked_roles.sort(key=lambda role: role["score"], reverse=True)
    return ranked_roles[:3]


def analyze_resume_standalone(resume_text):
    resume_text = resume_text or ""
    profile = parse_resume_profile(resume_text)
    bullets = extract_bullets(resume_text)

    weak_bullets = [
        bullet
        for bullet in bullets
        if len(bullet.split()) < 8
        or not re.search(
            r"\b(improved|built|created|led|developed|designed|reduced|increased|implemented|optimized)\b",
            bullet.lower(),
        )
    ][:3]

    sections = 0
    for section in ["education", "experience", "skills", "projects", "certifications", "summary"]:
        if section in resume_text.lower():
            sections += 1

    ats_score = 42
    ats_score += min(len(profile["skills"]) * 3, 24)
    ats_score += min(sections * 5, 25)
    ats_score += 6 if extract_email(resume_text) else 0
    ats_score += 7 if bullets else 0
    ats_score += 8 if profile.get("projects") else 0
    ats_score += 8 if profile.get("experience_years") else 0
    ats_score -= min(len(weak_bullets) * 4, 12)
    ats_score = max(0, min(100, ats_score))

    suggestions = []
    if not extract_email(resume_text):
        suggestions.append("Add a professional email address near the top of the resume")
    if not profile.get("skills"):
        suggestions.append("Add a dedicated skills section with your core tools and technologies")
    if not profile.get("projects"):
        suggestions.append("Include project bullets that show impact, tools, and outcomes")
    if not profile.get("experience_years"):
        suggestions.append("Mention internship or work duration clearly, such as 6 months or 2 years")
    if weak_bullets:
        suggestions.append("Rewrite weak bullet points using action verbs and measurable results")

    keyword_suggestions = sorted(
        skill for skill in {"python", "sql", "react", "docker", "aws", "git", "communication"}
        if skill not in set(profile["skills"])
    )[:6]

    return {
        "ats_score": ats_score,
        "profile": profile,
        "weak_bullets": weak_bullets,
        "suggestions": suggestions[:5],
        "keyword_suggestions": keyword_suggestions,
        "role_predictions": predict_role_fit(profile, resume_text),
    }


def build_interview_questions(resume_text):
    analysis = analyze_resume_standalone(resume_text)
    profile = analysis["profile"]
    top_role = analysis["role_predictions"][0]["title"] if analysis["role_predictions"] else "General Software Role"

    questions = []
    for question in INTERVIEW_TEMPLATES.get(top_role, []):
        questions.append({"role": top_role, "question": question})

    if profile.get("projects"):
        questions.append({
            "role": top_role,
            "question": f"Pick one of your projects, such as '{profile['projects'][0]}', and explain your exact contribution and the result."
        })

    if profile.get("skills"):
        questions.append({
            "role": top_role,
            "question": f"Which of your listed skills like {', '.join(profile['skills'][:3])} would you rely on most in this role, and why?"
        })

    questions.append({
        "role": top_role,
        "question": "Tell me about a challenge, conflict, or failure you faced, and structure the answer using Situation, Task, Action, and Result."
    })

    return {
        "target_role": top_role,
        "questions": questions[:5],
        "analysis": analysis,
    }


def score_interview_answer(question, answer):
    answer = (answer or "").strip()
    lowered = answer.lower()

    if not answer:
        return {
            "score": 0,
            "feedback": "No answer was provided. Start with a concise example and walk through your actions clearly.",
            "strengths": [],
            "improvements": ["Provide a specific example", "Use STAR structure", "Mention the result"],
        }

    word_count = len(answer.split())
    score = 35
    strengths = []
    improvements = []

    if word_count >= 60:
        score += 18
        strengths.append("The answer has enough detail to evaluate your thinking.")
    else:
        improvements.append("Add more depth with a concrete example, steps taken, and final outcome.")

    if any(keyword in lowered for keyword in ["situation", "task", "action", "result"]):
        score += 18
        strengths.append("The answer references STAR-style structure.")
    else:
        improvements.append("Structure the answer using Situation, Task, Action, and Result.")

    if re.search(r"\b(improved|built|created|led|developed|reduced|increased|delivered|optimized|designed)\b", lowered):
        score += 14
        strengths.append("Strong action verbs make the answer more convincing.")
    else:
        improvements.append("Use action verbs to show ownership of the work.")

    if re.search(r"\b\d+[%x]?\b", lowered):
        score += 10
        strengths.append("The answer includes measurable impact.")
    else:
        improvements.append("Add a measurable result such as time saved, accuracy improved, or users served.")

    question_tokens = {
        token for token in re.findall(r"[a-zA-Z]{4,}", (question or "").lower())
        if token not in {"tell", "about", "your", "what", "which", "would", "when", "with", "this", "that"}
    }
    answer_tokens = set(re.findall(r"[a-zA-Z]{4,}", lowered))
    overlap = len(question_tokens.intersection(answer_tokens))
    if overlap >= 2:
        score += 10
        strengths.append("The response stays relevant to the question.")
    else:
        improvements.append("Address the question more directly and stay focused on the scenario being asked.")

    score = max(0, min(100, score))

    if score >= 80:
        feedback = "Strong answer. It is specific, relevant, and reasonably structured."
    elif score >= 60:
        feedback = "Decent answer, but it would improve with clearer structure and stronger outcomes."
    else:
        feedback = "The answer needs more structure and specificity to feel interview-ready."

    return {
        "score": score,
        "feedback": feedback,
        "strengths": strengths[:3],
        "improvements": improvements[:4],
    }


def build_resume_report_rows(name_filter="", domain_filter="", jd_text="", shortlisted_only=False):
    name_filter = normalize_text(name_filter)
    domain_filter = normalize_text(domain_filter)
    jd_text = (jd_text or "").strip()
    jd_embedding = model.encode(jd_text) if jd_text else None

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.name, r.email, r.text, r.embedding, u.username,
               COALESCE(MAX(s.score), 0),
               CASE WHEN COUNT(s.id) > 0 THEN 1 ELSE 0 END,
               COALESCE(MAX(s.domain), '')
        FROM resumes r
        JOIN users u ON r.user_id = u.id
        LEFT JOIN shortlist s ON s.resume = r.name
        GROUP BY r.id, r.name, r.email, r.text, r.embedding, u.username
        ORDER BY r.id DESC
        """
    )
    rows = cur.fetchall()
    conn.close()

    report_rows = []
    for row in rows:
        resume_name, email, text, embedding_blob, uploader, shortlist_score, is_shortlisted, shortlist_jd = row
        text = text or ""
        profile = parse_resume_profile(text)
        role_predictions = predict_role_fit(profile, text)
        top_role = role_predictions[0]["title"] if role_predictions else "Unknown"
        skills_text = ", ".join(profile["skills"])
        domains_text = " ".join([top_role.lower(), skills_text.lower(), text.lower()])

        semantic_score = ""
        if jd_embedding is not None and embedding_blob:
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            semantic_score = round(float(cosine_similarity([jd_embedding], [embedding])[0][0]), 3)

        searchable_blob = " ".join([
            resume_name or "",
            uploader or "",
            email or "",
            top_role,
            skills_text,
        ]).lower()

        if name_filter and name_filter not in searchable_blob:
            continue

        if domain_filter and domain_filter not in domains_text:
            continue

        if shortlisted_only and not is_shortlisted:
            continue

        report_rows.append({
            "resume_name": resume_name,
            "uploader": uploader,
            "email": email or "",
            "top_role": top_role,
            "skills": skills_text,
            "experience_years": profile["experience_years"] if profile["experience_years"] is not None else "",
            "ats_score": analyze_resume_standalone(text)["ats_score"],
            "shortlisted": "Yes" if is_shortlisted else "No",
            "shortlist_score": round(float(shortlist_score), 3) if shortlist_score else "",
            "last_shortlist_jd": shortlist_jd,
            "jd_match_score": semantic_score,
            "resume_preview": text[:240],
            "text": text,
        })

    return report_rows


def analyze_resume_against_jd(resume_text, jd_text):
    resume_text = resume_text or ""
    jd_text = jd_text or ""
    profile = parse_resume_profile(resume_text)

    resume_skills = profile["skills"]
    jd_skills = find_known_skills(jd_text)
    missing_skills = [skill for skill in jd_skills if skill not in resume_skills]
    matched_skills = [skill for skill in resume_skills if skill in jd_skills]

    bullets = extract_bullets(resume_text)
    weak_bullets = [
        bullet
        for bullet in bullets
        if len(bullet.split()) < 8
        or not re.search(
            r"\b(improved|built|created|led|developed|designed|reduced|increased|implemented|optimized)\b",
            bullet.lower(),
        )
    ][:3]

    sections = 0
    for section in ["education", "experience", "skills", "projects", "certifications", "summary"]:
        if section in resume_text.lower():
            sections += 1

    ats_score = 45
    ats_score += min(len(matched_skills) * 8, 24)
    ats_score += min(sections * 4, 20)
    ats_score += 6 if extract_email(resume_text) else 0
    ats_score += 5 if bullets else 0
    ats_score -= min(len(missing_skills) * 4, 18)
    ats_score -= min(len(weak_bullets) * 3, 9)
    ats_score = max(0, min(100, ats_score))

    resume_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z+#.]{1,}", resume_text.lower()))
    jd_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z+#.]{1,}", jd_text.lower()))
    keyword_suggestions = sorted(
        token
        for token in jd_tokens - resume_tokens
        if len(token) > 3 and token not in {"with", "from", "that", "this", "will", "have", "your"}
    )[:8]

    experience_terms = {"experience", "years", "internship", "project", "team", "client", "production"}
    overlap = len(experience_terms.intersection(resume_tokens).intersection(jd_tokens))
    experience_relevance = min(100, 40 + overlap * 15 + len(matched_skills) * 4)

    recommendations = []
    for skill in missing_skills[:3]:
        recommendations.extend(COURSE_LIBRARY.get(skill, [f"{skill.title()} Foundations"]))

    return {
        "ats_score": ats_score,
        "matched_skills": matched_skills[:8],
        "missing_skills": missing_skills[:8],
        "keyword_suggestions": keyword_suggestions,
        "weak_bullets": weak_bullets,
        "experience_relevance": experience_relevance,
        "recommendations": recommendations[:4],
        "profile": profile,
        "role_predictions": predict_role_fit(profile, resume_text),
    }


def save_resume(user_id, name, text):
    conn = get_db()
    cur = conn.cursor()
    emb = model.encode(text).astype(np.float32)
    email = extract_email(text)

    cur.execute(
        """
        INSERT INTO resumes(user_id,name,email,text,embedding)
        VALUES(?,?,?,?,?)
        """,
        (user_id, name, email, text, emb.tobytes()),
    )

    conn.commit()
    conn.close()


def get_service():
    proxy_keys = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]
    original_proxy_values = {key: os.environ.get(key) for key in proxy_keys}
    for key in proxy_keys:
        os.environ.pop(key, None)

    creds = None

    try:
        if os.path.exists("token.pkl"):
            with open("token.pkl", "rb") as file:
                creds = pickle.load(file)

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            with open("token.pkl", "wb") as file:
                pickle.dump(creds, file)

        if not creds or not creds.valid:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)

            with open("token.pkl", "wb") as file:
                pickle.dump(creds, file)

        return build("gmail", "v1", credentials=creds)
    finally:
        for key, value in original_proxy_values.items():
            if value:
                os.environ[key] = value


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/services")
def services():
    return render_template("services.html")


@app.route("/login")
def login_page():
    return render_template("login.html")


@app.route("/careers")
def careers():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("careers.html")


@app.route("/admin")
def admin():
    if session.get("role") != "admin":
        return redirect("/login")
    return render_template("dashboard.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


@app.route("/api/register", methods=["POST"])
def register():
    data = request.json or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"status": "error", "message": "username and password required"}), 400

    conn = get_db()
    cur = conn.cursor()

    try:
        cur.execute(
            "INSERT INTO users(username,password,role) VALUES(?,?,?)",
            (username, hash_password(password), "candidate"),
        )
        conn.commit()
        return jsonify({"status": "success"})
    except sqlite3.IntegrityError:
        return jsonify({"status": "error", "message": "user exists"}), 409
    finally:
        conn.close()


@app.route("/api/login", methods=["POST"])
def login():
    data = request.json or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT id,password,role FROM users WHERE username=?", (username,))
    user = cur.fetchone()

    if user and verify_password(user[1], password):
        if not user[1].startswith("pbkdf2:") and not user[1].startswith("scrypt:"):
            cur.execute("UPDATE users SET password=? WHERE id=?", (hash_password(password), user[0]))
            conn.commit()

        conn.close()
        session["user_id"] = user[0]
        session["role"] = user[2]
        return jsonify({"status": "success", "role": user[2]})

    conn.close()
    return jsonify({"status": "error"})


@app.route("/api/upload", methods=["POST"])
@require_login
def upload():
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "file required"}), 400

    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = " ".join(page.get_text() for page in doc)
    save_resume(session["user_id"], file.filename, text)
    return jsonify({"status": "uploaded"})


@app.route("/api/my_resume_analysis")
@require_login
def my_resume_analysis():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT name, text
        FROM resumes
        WHERE user_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (session["user_id"],),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return jsonify({"error": "no resume uploaded yet"}), 404

    return jsonify({
        "resume_name": row[0],
        "analysis": analyze_resume_standalone(row[1]),
    })


@app.route("/api/interview_questions")
@require_login
def interview_questions():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT name, text
        FROM resumes
        WHERE user_id=?
        ORDER BY id DESC
        LIMIT 1
        """,
        (session["user_id"],),
    )
    row = cur.fetchone()
    conn.close()

    if not row:
        return jsonify({"error": "upload a resume first to generate interview questions"}), 404

    payload = build_interview_questions(row[1])
    return jsonify({
        "resume_name": row[0],
        "target_role": payload["target_role"],
        "questions": payload["questions"],
    })


@app.route("/api/interview_feedback", methods=["POST"])
@require_login
def interview_feedback():
    data = request.json or {}
    question = data.get("question", "")
    answer = data.get("answer", "")

    return jsonify(score_interview_answer(question, answer))


@app.route("/api/stats")
@require_admin
def stats():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM resumes")
    total = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT user_id) FROM resumes")
    candidates = cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM shortlist")
    shortlisted = cur.fetchone()[0]

    conn.close()

    return jsonify({
        "total": total,
        "candidates": candidates,
        "shortlisted": shortlisted,
    })


@app.route("/api/resumes")
@require_admin
def resumes():
    rows = build_resume_report_rows(
        name_filter=request.args.get("name", ""),
        domain_filter=request.args.get("domain", ""),
        jd_text=request.args.get("jd", ""),
        shortlisted_only=request.args.get("shortlisted") == "1",
    )

    return jsonify([
        {
            "name": row["resume_name"],
            "text": row["resume_preview"],
            "uploader": row["uploader"],
            "email": row["email"],
            "top_role": row["top_role"],
            "skills": row["skills"],
            "ats_score": row["ats_score"],
            "jd_match_score": row["jd_match_score"],
            "shortlisted": row["shortlisted"],
        }
        for row in rows
    ])


@app.route("/api/export_report")
@require_admin
def export_report():
    rows = build_resume_report_rows(
        name_filter=request.args.get("name", ""),
        domain_filter=request.args.get("domain", ""),
        jd_text=request.args.get("jd", ""),
        shortlisted_only=request.args.get("shortlisted") == "1",
    )

    export_rows = [{
        "Resume Name": row["resume_name"],
        "Uploader": row["uploader"],
        "Email": row["email"],
        "Top Role": row["top_role"],
        "Skills": row["skills"],
        "Experience Years": row["experience_years"],
        "ATS Score": row["ats_score"],
        "Shortlisted": row["shortlisted"],
        "Shortlist Score": row["shortlist_score"],
        "Last Shortlist JD": row["last_shortlist_jd"],
        "JD Match Score": row["jd_match_score"],
        "Resume Preview": row["resume_preview"],
    } for row in rows]

    dataframe = pd.DataFrame(export_rows or [{
        "Resume Name": "",
        "Uploader": "",
        "Email": "",
        "Top Role": "",
        "Skills": "",
        "Experience Years": "",
        "ATS Score": "",
        "Shortlisted": "",
        "Shortlist Score": "",
        "Last Shortlist JD": "",
        "JD Match Score": "",
        "Resume Preview": "",
    }])

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        dataframe.to_excel(writer, sheet_name="Resume Report", index=False)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name="resume_report.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/api/match", methods=["POST"])
@require_admin
def match():
    jd = (request.json or {}).get("jd", "").strip()
    if not jd:
        return jsonify({"error": "job description required"}), 400

    jd_embedding = model.encode(jd)

    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT name,text,embedding FROM resumes")
    rows = cur.fetchall()
    conn.close()

    results = []
    for row in rows:
        embedding = np.frombuffer(row[2], dtype=np.float32)
        score = cosine_similarity([jd_embedding], [embedding])[0][0]
        results.append(
            {
                "name": row[0],
                "text": row[1][:200],
                "score": round(float(score), 3),
                "analysis": analyze_resume_against_jd(row[1], jd),
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    return jsonify(results)


@app.route("/api/shortlist", methods=["POST"])
@require_admin
def shortlist():
    data = request.json or {}
    conn = get_db()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO shortlist(user_id,resume,score,source,domain)
        VALUES(?,?,?,?,?)
        """,
        (
            session["user_id"],
            data.get("name"),
            data.get("score"),
            "JD",
            data.get("jd", ""),
        ),
    )

    conn.commit()
    conn.close()
    return jsonify({"status": "ok"})


@app.route("/api/get_shortlist")
@require_admin
def get_shortlist():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT s.resume,s.score,r.email
        FROM shortlist s
        JOIN resumes r ON s.resume=r.name
        """
    )
    rows = cur.fetchall()
    conn.close()

    return jsonify([{"name": row[0], "score": row[1], "email": row[2]} for row in rows])


@app.route("/api/delete_shortlist", methods=["POST"])
@require_admin
def delete_shortlist():
    name = (request.json or {}).get("name")

    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM shortlist WHERE resume=?", (name,))
    conn.commit()
    conn.close()

    return jsonify({"status": "deleted"})


@app.route("/api/delete_resume", methods=["POST"])
@require_admin
def delete_resume():
    name = (request.json or {}).get("name")

    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM resumes WHERE name=?", (name,))
    cur.execute("DELETE FROM shortlist WHERE resume=?", (name,))
    conn.commit()
    conn.close()

    return jsonify({"status": "deleted"})


@app.route("/api/shortlist_emails", methods=["POST"])
@require_admin
def shortlist_emails():
    domain = (request.json or {}).get("domain", "").lower()

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT r.email,r.name,r.text
        FROM shortlist s
        JOIN resumes r ON s.resume=r.name
        """
    )
    rows = cur.fetchall()
    conn.close()

    return jsonify(
        [{"email": row[0], "name": row[1]} for row in rows if row[0] and domain in row[2].lower()]
    )


@app.route("/api/email", methods=["POST"])
@require_admin
def send_email():
    data = request.json or {}
    email = data.get("email")
    subject = data.get("subject")
    body = data.get("body")

    if not email:
        return jsonify({"status": "skipped"})

    try:
        service = get_service()
        msg = MIMEText(body)
        msg["to"] = email
        msg["subject"] = subject

        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
        service.users().messages().send(userId="me", body={"raw": raw}).execute()

        print(f"Email sent to {email}")
        return jsonify({"status": "sent"})
    except Exception as exc:
        print("Email error:", str(exc))
        return jsonify({"status": "error", "message": str(exc)})


if __name__ == "__main__":
    app.run(debug=True)
