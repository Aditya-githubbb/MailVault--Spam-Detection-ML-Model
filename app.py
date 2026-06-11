"""
MailScan AI - Flask Backend
Spam Email Detection API
"""

from flask import Flask, request, jsonify, send_from_directory
import pickle
import json
import re
import string
import os

app = Flask(__name__, static_folder="static")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)
with open(os.path.join(MODEL_DIR, "nb_model.pkl"), "rb") as f:
    nb_model = pickle.load(f)
with open(os.path.join(MODEL_DIR, "lr_model.pkl"), "rb") as f:
    lr_model = pickle.load(f)
with open(os.path.join(MODEL_DIR, "metrics.json"), "r") as f:
    model_metrics = json.load(f)

history = []


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\d+', ' num ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_spam_indicators(text):
    """Return a list of spam signal explanations found in the text."""
    indicators = []
    t = text.lower()
    if re.search(r'https?://|www\.', t):
        indicators.append("Contains suspicious URL")
    if re.search(r'winner|won|prize|reward|congratulation', t):
        indicators.append("Prize / lottery language detected")
    if re.search(r'free|free!|100% free', t):
        indicators.append("'FREE' offer language")
    if re.search(r'urgent|act now|limited time|expires|immediate', t):
        indicators.append("Urgency / pressure tactics")
    if re.search(r'click here|click now|tap here', t):
        indicators.append("Generic call-to-action link")
    if re.search(r'verify|account suspended|login|confirm your|your account', t):
        indicators.append("Account verification phishing signal")
    if re.search(r'\$[\d,]+|£[\d,]+|€[\d,]+', t):
        indicators.append("Monetary amount promise")
    if re.search(r'bank detail|wire transfer|send money|western union', t):
        indicators.append("Financial transfer request")
    if re.search(r'unsubscribe|opt.?out', t):
        indicators.append("Mass-mailing unsubscribe footer")
    if re.search(r'casino|poker|bet|gambling|jackpot', t):
        indicators.append("Gambling-related content")
    return indicators


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS"
    return response


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/analyze", methods=["POST", "OPTIONS"])
def analyze():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json()
    subject = data.get("subject", "").strip()
    body = data.get("body", "").strip()

    if not body:
        return jsonify({"error": "Email body is required"}), 400

    full_text = f"{subject} {body}".strip()
    clean = preprocess_text(full_text)
    vec = vectorizer.transform([clean])

    nb_pred = nb_model.predict(vec)[0]
    nb_proba = nb_model.predict_proba(vec)[0]
    lr_pred = lr_model.predict(vec)[0]
    lr_proba = lr_model.predict_proba(vec)[0]

    is_spam = bool(nb_pred == 1)
    confidence = float(nb_proba[1] if is_spam else nb_proba[0])
    confidence_pct = round(confidence * 100, 1)

    # Only calculate spam indicators if email is actually spam
    indicators = get_spam_indicators(full_text) if is_spam else []

    if is_spam:
        if confidence_pct >= 85:
            risk = "High"
        elif confidence_pct >= 60:
            risk = "Medium"
        else:
            risk = "Low"
    else:
        risk = "Low"

    result = {
        "classification": "SPAM" if is_spam else "NOT SPAM",
        "is_spam": is_spam,
        "confidence": confidence_pct,
        "risk_level": risk,
        "indicators": indicators,
        "models": {
            "naive_bayes": {
                "prediction": "SPAM" if nb_pred == 1 else "NOT SPAM",
                "confidence": round(float(nb_proba[1] if nb_pred == 1 else nb_proba[0]) * 100, 1)
            },
            "logistic_regression": {
                "prediction": "SPAM" if lr_pred == 1 else "NOT SPAM",
                "confidence": round(float(lr_proba[1] if lr_pred == 1 else lr_proba[0]) * 100, 1)
            }
        },
        "subject": subject,
        "preview": body[:120] + "..." if len(body) > 120 else body
    }

    history.insert(0, result)
    if len(history) > 50:
        history.pop()

    return jsonify(result)


@app.route("/api/history", methods=["GET"])
def get_history():
    return jsonify(history[:20])


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify(model_metrics)


if __name__ == "__main__":
    print("Starting MailVault server on http://localhost:3000")
    app.run(debug=True, port=3000)