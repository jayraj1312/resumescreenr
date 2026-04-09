import sqlite3
import hashlib

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, email, password):
    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
        (username, email, hash_password(password))
    )
    conn.commit()
    conn.close()

def login_user(username, password):
    conn = sqlite3.connect("app.db")
    cur = conn.cursor()
    cur.execute(
        "SELECT id FROM users WHERE username=? AND password_hash=?",
        (username, hash_password(password))
    )
    user = cur.fetchone()
    conn.close()
    return user
