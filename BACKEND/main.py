from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import analyze_profile


app = FastAPI(
    title="ProfileGuard AI",
    description="AI-powered Fake Social Media Profile Detection",
    version="1.0"
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class Profile(BaseModel):

    username: str

    followers: int

    following: int

    posts: int

    account_age: int

    avg_likes: int

    avg_comments: int


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "ProfileGuard AI API is running 🚀"
    }


# --------------------------------------------------
# ANALYZE PROFILE
# --------------------------------------------------

@app.post("/analyze")
def analyze(profile: Profile):

    result = analyze_profile(
        followers=profile.followers,
        following=profile.following,
        posts=profile.posts,
        account_age=profile.account_age,
        avg_likes=profile.avg_likes,
        avg_comments=profile.avg_comments
    )

    result["username"] = profile.username

    return result