import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

print("Using Europe/Berlin timezone")

class FeebackCollector():
    def __init__(self, db_path="/data/feedback.db"):
        self.db_path = db_path
        with sqlite3.connect(db_path) as conn:
                conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    score INTEGER NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """)
                conn.commit()

    def save_user_feedback(self, score):
        currentTimestamp = datetime.now(ZoneInfo("Europe/Berlin"))

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO feedback (score, timestamp) VALUES (?, ?)",
                (score, currentTimestamp),
            )
            conn.commit()
