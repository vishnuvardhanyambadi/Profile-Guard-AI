import os
import sqlite3
import joblib
import numpy as np

from datetime import datetime

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "model/model.pkl"
DATABASE_PATH = "reports.db"

app = FastAPI(
    title="AI Fake Profile Detector",
    description="AI-powered fake social media profile detection and reporting system",
    version="1.0"
)

templates = Jinja2Templates(
    directory="templates"
)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        "model.pkl not found. Run 'python train_model.py' first."
    )

package = joblib.load(MODEL_PATH)

model = package["model"]
FEATURES = package["features"]


# ============================================================
# DATABASE
# ============================================================

def init_database():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            username TEXT NOT NULL,

            risk_score REAL NOT NULL,

            prediction TEXT NOT NULL,

            reasons TEXT,

            created_at TEXT NOT NULL

        )
    """)

    connection.commit()
    connection.close()


init_database()


# ============================================================
# DATABASE HELPERS
# ============================================================

def save_report(
    username,
    risk_score,
    prediction,
    reasons
):

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO reports
        (
            username,
            risk_score,
            prediction,
            reasons,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        username,
        risk_score,
        prediction,
        " | ".join(reasons),
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    ))

    connection.commit()
    connection.close()


def get_reports():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM reports
        ORDER BY id DESC
    """)

    reports = cursor.fetchall()

    connection.close()

    return reports


# ============================================================
# FEATURE ANALYSIS
# ============================================================

def generate_reasons(data):

    reasons = []

    followers = data["followers"]
    following = data["following"]
    posts = data["posts"]
    account_age = data["account_age_days"]
    avg_likes = data["avg_likes"]
    avg_comments = data["avg_comments"]
    profile_picture = data["has_profile_picture"]
    bio = data["has_bio"]

    # --------------------------------------------------------
    # FOLLOWER / FOLLOWING RATIO
    # --------------------------------------------------------

    if followers == 0:

        ratio = 0

    else:

        ratio = followers / max(following, 1)

    if following > followers * 5:

        reasons.append(
            "Unusually high following-to-follower ratio"
        )

    elif ratio < 0.2:

        reasons.append(
            "Very low follower-to-following ratio"
        )

    # --------------------------------------------------------
    # ACCOUNT AGE
    # --------------------------------------------------------

    if account_age < 30:

        reasons.append(
            "Very recently created account"
        )

    elif account_age < 90:

        reasons.append(
            "Relatively new account"
        )

    # --------------------------------------------------------
    # ENGAGEMENT
    # --------------------------------------------------------

    if followers > 100:

        engagement_rate = (
            avg_likes + avg_comments
        ) / followers

        if engagement_rate < 0.005:

            reasons.append(
                "Very low engagement compared with followers"
            )

    # --------------------------------------------------------
    # POSTING ACTIVITY
    # --------------------------------------------------------

    if account_age > 0:

        posts_per_day = posts / account_age

        if posts_per_day > 20:

            reasons.append(
                "Unusually high posting frequency"
            )

    # --------------------------------------------------------
    # PROFILE INFORMATION
    # --------------------------------------------------------

    if profile_picture == 0:

        reasons.append(
            "No profile picture"
        )

    if bio == 0:

        reasons.append(
            "Profile has no bio"
        )

    # --------------------------------------------------------
    # FALLBACK
    # --------------------------------------------------------

    if not reasons:

        reasons.append(
            "No major suspicious indicators detected"
        )

    return reasons


# ============================================================
# HOME PAGE
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
async def home(request: Request):

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "reports": get_reports()
        }
    )


# ============================================================
# ANALYZE PROFILE
# ============================================================

@app.post(
    "/analyze",
    response_class=HTMLResponse
)
async def analyze(

    request: Request,

    username: str = Form(...),

    followers: int = Form(...),

    following: int = Form(...),

    posts: int = Form(...),

    account_age_days: int = Form(...),

    avg_likes: int = Form(...),

    avg_comments: int = Form(...),

    has_profile_picture: int = Form(...),

    has_bio: int = Form(...),

    has_external_link: int = Form(...)

):

    data = {

        "followers": max(followers, 0),

        "following": max(following, 0),

        "posts": max(posts, 0),

        "account_age_days": max(
            account_age_days,
            1
        ),

        "avg_likes": max(avg_likes, 0),

        "avg_comments": max(
            avg_comments,
            0
        ),

        "has_profile_picture":
            int(bool(has_profile_picture)),

        "has_bio":
            int(bool(has_bio)),

        "has_external_link":
            int(bool(has_external_link))
    }

    # --------------------------------------------------------
    # PREPARE MODEL INPUT
    # --------------------------------------------------------

    features = np.array([[
        data["followers"],
        data["following"],
        data["posts"],
        data["account_age_days"],
        data["avg_likes"],
        data["avg_comments"],
        data["has_profile_picture"],
        data["has_bio"],
        data["has_external_link"]
    ]])

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    prediction_value = model.predict(
        features
    )[0]

    probabilities = model.predict_proba(
        features
    )[0]

    fake_probability = float(
        probabilities[1]
    )

    genuine_probability = float(
        probabilities[0]
    )

    risk_score = round(
        fake_probability * 100,
        2
    )

    if prediction_value == 1:

        prediction = "Likely Fake"

    else:

        prediction = "Likely Genuine"

    # --------------------------------------------------------
    # EXPLANATION
    # --------------------------------------------------------

    reasons = generate_reasons(
        data
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    result = {

        "username": username,

        "prediction": prediction,

        "risk_score": risk_score,

        "genuine_probability":
            round(
                genuine_probability * 100,
                2
            ),

        "fake_probability":
            round(
                fake_probability * 100,
                2
            ),

        "reasons": reasons,

        "data": data
    }

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result,
            "reports": get_reports()
        }
    )


# ============================================================
# REPORT PROFILE
# ============================================================

@app.post(
    "/report"
)
async def report(

    username: str = Form(...),

    risk_score: float = Form(...),

    prediction: str = Form(...),

    reasons: str = Form(...)

):

    save_report(
        username,
        risk_score,
        prediction,
        reasons.split("|||")
    )

    return RedirectResponse(
        url="/",
        status_code=303
    )


# ============================================================
# API ENDPOINT
# ============================================================

@app.get("/api/health")
async def health():

    return {
        "status": "online",
        "model": "loaded",
        "model_type": package[
            "model_type"
        ]
    }