import sqlite3
from datetime import datetime


DATABASE_NAME = "profile_guardian.db"


# ---------------------------------------------------------
# Database Connection
# ---------------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DATABASE_NAME)
    connection.row_factory = sqlite3.Row
    return connection


# ---------------------------------------------------------
# Create Tables
# ---------------------------------------------------------

def init_db():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            risk_score INTEGER NOT NULL,
            prediction TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            reasons TEXT,
            recommendation TEXT,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# ---------------------------------------------------------
# Save Report
# ---------------------------------------------------------

def save_report(
    username,
    risk_score,
    prediction,
    risk_level,
    reasons,
    recommendation
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO reports (
            username,
            risk_score,
            prediction,
            risk_level,
            reasons,
            recommendation,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        username,
        risk_score,
        prediction,
        risk_level,
        ", ".join(reasons),
        recommendation,
        datetime.now().isoformat()
    ))

    connection.commit()

    report_id = cursor.lastrowid

    connection.close()

    return report_id


# ---------------------------------------------------------
# Get All Reports
# ---------------------------------------------------------

def get_reports():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM reports
        ORDER BY id DESC
    """)

    reports = cursor.fetchall()

    connection.close()

    return [dict(report) for report in reports]


# ---------------------------------------------------------
# Get Single Report
# ---------------------------------------------------------

def get_report(report_id):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM reports
        WHERE id = ?
    """, (report_id,))

    report = cursor.fetchone()

    connection.close()

    if report is None:
        return None

    return dict(report)


# ---------------------------------------------------------
# Delete Report
# ---------------------------------------------------------

def delete_report(report_id):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM reports
        WHERE id = ?
    """, (report_id,))

    deleted = cursor.rowcount

    connection.commit()
    connection.close()

    return deleted > 0


# ---------------------------------------------------------
# Initialize Database
# ---------------------------------------------------------

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully!")