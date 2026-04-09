import fitz
import sqlite3
import numpy as np

def extract_text_from_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text.lower()

def save_resume(user_id, name, text, embedding):
    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO resumes (user_id, resume_name, resume_text, resume_embedding) VALUES (?, ?, ?, ?)",
        (user_id, name, text, embedding.tobytes())
    )
    conn.commit()
    conn.close()

def load_user_resumes(user_id):
    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    cur.execute(
        "SELECT id, resume_name, resume_text, resume_embedding FROM resumes WHERE user_id=?",
        (user_id,)
    )
    rows = cur.fetchall()
    conn.close()

    resumes = []
    for r in rows:
        resumes.append({
            "id": r[0],
            "name": r[1],
            "text": r[2],
            "embedding": np.frombuffer(r[3], dtype=np.float32)
        })
    return resumes
