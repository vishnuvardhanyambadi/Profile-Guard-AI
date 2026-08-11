import joblib
import pandas as pd

model = joblib.load("model.pkl")


def analyze_profile(
    followers,
    following,
    posts,
    account_age,
    avg_likes,
    avg_comments
):

    follower_ratio = followers / (following + 1)

    engagement_rate = (
        (avg_likes + avg_comments)
        / (followers + 1)
    ) * 100

    posts_per_day = posts / (account_age + 1)

    features = pd.DataFrame([{
        "followers": followers,
        "following": following,
        "posts": posts,
        "account_age": account_age,
        "avg_likes": avg_likes,
        "avg_comments": avg_comments,
        "follower_ratio": follower_ratio,
        "engagement_rate": engagement_rate,
        "posts_per_day": posts_per_day
    }])

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    genuine_probability = probabilities[0] * 100
    fake_probability = probabilities[1] * 100

    # -----------------------------------------
    # EXPLANATIONS
    # -----------------------------------------

    reasons = []

    if follower_ratio < 0.2:
        reasons.append(
            "Very high following-to-follower ratio"
        )

    if engagement_rate < 1:
        reasons.append(
            "Very low engagement rate"
        )

    if account_age < 90:
        reasons.append(
            "Recently created account"
        )

    if posts_per_day > 5:
        reasons.append(
            "Unusually high posting frequency"
        )

    if followers < 100 and following > 1000:
        reasons.append(
            "Low followers with unusually high following"
        )

    if not reasons:
        reasons.append(
            "No major suspicious indicators detected"
        )

    return {
        "prediction": "Fake" if prediction == 1 else "Genuine",
        "fake_probability": round(fake_probability, 2),
        "genuine_probability": round(genuine_probability, 2),
        "risk_score": round(fake_probability, 2),
        "reasons": reasons
    }