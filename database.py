
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent / "database" / "investigations.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_investigation(filename, prediction, confidence):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO investigations
            (filename, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            filename,
            prediction,
            float(confidence),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_investigations():
    with get_connection() as conn:
        return conn.execute("""
            SELECT id, filename, prediction, confidence, created_at
            FROM investigations
            ORDER BY id DESC
        """).fetchall()
