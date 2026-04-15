"""
model.py — Fake news classification engine.

Supports two modes (controlled by MODEL_BACKEND env var):
  1. "sklearn"   — TF-IDF + Logistic Regression trained on Kaggle Fake/Real dataset
  2. "groq"      — Groq API (LLM-based) classification via llama-3-8b-8192
  3. "heuristic" — No-dependency rule-based fallback (always available)

Environment variables:
  MODEL_BACKEND    => "sklearn" | "groq" | "heuristic"  (default: heuristic)
  GROQ_API_KEY     => required for groq backend
  MODEL_PATH       => path to a pre-trained sklearn .pkl  (optional)

Output schema per prediction:
  {
    "headline":     str,
    "source":       str,
    "url":          str,
    "prediction":   "REAL" | "FAKE" | "MISLEADING",
    "confidence":   int (0-100),
    "explanation":  str,
    "keywords":     list[str],        # suspicious keywords highlighted
    "source_score": int (0-100),      # source credibility
    "timestamp":    str (ISO-8601),
  }
"""

import os
import re
import json
import math
import time
import logging
import hashlib
import datetime
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "heuristic").lower()
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
MODEL_PATH    = os.getenv("MODEL_PATH", "")

# Source credibility scores (0-100); higher = more credible
SOURCE_CREDIBILITY: Dict[str, int] = {
    "Economic Times":        85,
    "Hindustan Times":       80,
    "The Hindu":             90,
    "NDTV":                  78,
    "Times of India":        75,
    "The Wire":              70,
    "India Today":           72,
    "NewsAPI":               60,
    "Unknown":               40,
}

# Suspicious phrase patterns → contributes to FAKE / MISLEADING score
SUSPICIOUS_PATTERNS: List[str] = [
    r"\bbreaking\b.*\bexclusive\b",
    r"\byou won'?t believe\b",
    r"\bshock(ing|ed)?\b",
    r"\b(government|modi|bjp|congress)\s+hide[sd]?\b",
    r"\bproof\b.{0,20}\bsecret\b",
    r"\bviral\b.{0,20}\b(truth|fact)\b",
    r"\bconspiracy\b",
    r"\bfake\s+media\b",
    r"\bmsm\s+lies?\b",
    r"\billuminati\b",
    r"\bdeep\s+state\b",
    r"\bchip\s+implant\b",
    r"\b5g\s+(kill|danger|covid)\b",
    r"\bchemtrail\b",
    r"\bcure\s+(cancer|covid|diabetes)\b",
    r"\bmiracl(e|ous)\s+cure\b",
    r"\bdoctors\s+don'?t\s+want\b",
    r"\bone\s+weird\s+trick\b",
    r"\ball\s+caps\b",           # pure heuristic
]

CREDIBLE_PATTERNS: List[str] = [
    r"\baccord?ing\s+to\b",
    r"\bofficial\b",
    r"\bstudy\s+(shows?|finds?|reveals?)\b",
    r"\bgovernment\s+(announced?|confirmed?)\b",
    r"\bpress\s+conference\b",
    r"\bstatement\b",
    r"\breport(ed|s)?\b",
    r"\bsource[ds]?\b",
]


# ─── Utility helpers ──────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_suspicious_keywords(text: str) -> List[str]:
    """Return list of matched suspicious phrases found in text."""
    found = []
    lower = text.lower()
    for pat in SUSPICIOUS_PATTERNS:
        m = re.search(pat, lower)
        if m:
            found.append(m.group(0).strip())
    return found


def _source_credibility(source: str) -> int:
    """Return a 0-100 credibility score for the given source name."""
    for key in SOURCE_CREDIBILITY:
        if key.lower() in source.lower():
            return SOURCE_CREDIBILITY[key]
    return SOURCE_CREDIBILITY["Unknown"]


# ─── Backend: Heuristic ───────────────────────────────────────────────────────

def _heuristic_classify(headline: str) -> Dict[str, Any]:
    """
    Rule-based classification.
    Returns: {prediction, confidence, explanation, keywords}
    """
    lower    = headline.lower()
    keywords = _extract_suspicious_keywords(headline)
    suspicious_score = min(len(keywords) * 20, 80)  # cap at 80

    credible_hits = sum(
        1 for pat in CREDIBLE_PATTERNS if re.search(pat, lower)
    )
    credible_score = min(credible_hits * 15, 60)

    # All-caps words check (3+ all-caps words = suspicious)
    allcaps_words = re.findall(r"[A-Z]{3,}", headline)
    if len(allcaps_words) >= 3:
        suspicious_score = min(suspicious_score + 20, 90)

    # Clickbait punctuation
    if headline.count("!") >= 2 or headline.count("?") >= 2:
        suspicious_score = min(suspicious_score + 10, 90)

    # Very short headline penalty (< 5 words) — likely nav link, not real news
    word_count = len(headline.split())
    length_penalty = 10 if word_count < 5 else 0

    net_score = suspicious_score - credible_score

    if net_score >= 40:
        prediction  = "FAKE"
        confidence  = min(55 + net_score, 95)
        explanation = (
            f"Multiple suspicious patterns detected ({len(keywords)} flags). "
            "Headline contains sensational language typical of misinformation."
        )
    elif net_score >= 15:
        prediction  = "MISLEADING"
        confidence  = min(48 + net_score, 85)
        explanation = (
            "Headline contains some sensational phrasing but lacks clear fake patterns. "
            "Classification: potentially misleading."
        )
    else:
        prediction  = "REAL"
        # More generous confidence for clean headlines with good structure
        base = 60 + credible_score
        confidence  = min(base - length_penalty, 92)
        explanation = (
            "No strong fake-news indicators found. "
            "Headline follows standard journalistic language patterns."
        )

    return {
        "prediction":  prediction,
        "confidence":  int(max(confidence, 35)),   # floor at 35
        "explanation": explanation,
        "keywords":    keywords,
    }


# ─── Backend: Sklearn ─────────────────────────────────────────────────────────

_sklearn_model  = None
_sklearn_vectorizer = None


def _load_sklearn_model():
    """
    Load a pre-trained sklearn pipeline from MODEL_PATH, or train a small
    demo model on synthetic data if the path is not available.
    """
    global _sklearn_model, _sklearn_vectorizer

    if _sklearn_model is not None:
        return  # already loaded

    import pickle
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    if MODEL_PATH and os.path.exists(MODEL_PATH):
        logger.info(f"[model] Loading sklearn model from {MODEL_PATH}")
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            _sklearn_vectorizer = data["vectorizer"]
            _sklearn_model      = data["clf"]
        else:
            _sklearn_model = data
        return

    # Fallback: train a tiny demo model on synthetic examples
    logger.warning(
        "[model] No MODEL_PATH set — training tiny demo sklearn model. "
        "For real accuracy, supply a proper model."
    )
    fake_examples = [
        "you won't believe what the government is hiding from you",
        "shocking secret doctors don't want you to know",
        "viral truth exposed wake up sheeple",
        "breaking exclusive proof of illuminati conspiracy deep state",
        "one weird trick cures cancer doctors silent",
        "5G towers killing birds government hiding chemtrails proof",
        "BJP congress hiding massive scam from public wake up india",
        "shocking video goes viral government tries to suppress",
    ]
    real_examples = [
        "India GDP growth rate rises to 7.2 percent in Q3 says government",
        "RBI keeps repo rate unchanged at 6.5 percent for third consecutive quarter",
        "Supreme Court issues notice on electoral bond case hearing next week",
        "Union budget 2024 allocates 11 lakh crore for infrastructure development",
        "India signs free trade agreement with UAE official announcement",
        "ISRO successfully launches PSLV-C58 mission from Sriharikota",
        "Study shows air quality index improves in Delhi by 12 percent this year",
        "Government announced new scheme for farmers direct benefit transfer",
    ]
    texts  = fake_examples + real_examples
    labels = [1] * len(fake_examples) + [0] * len(real_examples)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X   = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=500)
    clf.fit(X, labels)

    _sklearn_vectorizer = vec
    _sklearn_model      = clf
    logger.info("[model] Demo sklearn model trained successfully")


def _sklearn_classify(headline: str) -> Dict[str, Any]:
    """Classify using sklearn LR model."""
    _load_sklearn_model()

    keywords = _extract_suspicious_keywords(headline)

    X = _sklearn_vectorizer.transform([headline])
    proba = _sklearn_model.predict_proba(X)[0]  # [P(real), P(fake)]
    pred_idx = int(proba.argmax())
    confidence = int(round(proba[pred_idx] * 100))

    # Map to prediction label
    classes = _sklearn_model.classes_   # [0=REAL, 1=FAKE]
    if pred_idx == 1 or (len(classes) > 1 and classes[pred_idx] == 1):
        raw_pred = "FAKE"
    else:
        raw_pred = "REAL"

    # Downgrade FAKE → MISLEADING if confidence is moderate
    if raw_pred == "FAKE" and confidence < 65:
        raw_pred = "MISLEADING"

    explanation = (
        f"TF-IDF + Logistic Regression model predicted {raw_pred} "
        f"with {confidence}% confidence."
    )
    if keywords:
        explanation += f" Suspicious keywords detected: {', '.join(keywords[:3])}."

    return {
        "prediction":  raw_pred,
        "confidence":  confidence,
        "explanation": explanation,
        "keywords":    keywords,
    }


# ─── Backend: Groq LLM ────────────────────────────────────────────────────────

def _groq_classify(headline: str) -> Dict[str, Any]:
    """
    Classify using Groq API (llama-3-8b-8192).
    Falls back to heuristic on any API error.
    """
    import requests as _requests

    keywords = _extract_suspicious_keywords(headline)

    prompt = f"""You are a professional fake news detection system.

Analyze the following news headline and classify it strictly as one of:
- REAL
- FAKE
- MISLEADING

Also provide:
1. A confidence score (0-100)
2. A one-sentence explanation

Respond ONLY in this exact JSON format (no extra text):
{{
  "prediction": "REAL|FAKE|MISLEADING",
  "confidence": <integer 0-100>,
  "explanation": "<one sentence>"
}}

Headline: "{headline}"
"""

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type":  "application/json",
    }
    body = {
        "model": "llama3-8b-8192",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 200,
    }

    try:
        resp = _requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=body,
            timeout=20,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()

        # Parse JSON from model response
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("No JSON found in LLM response")
        result = json.loads(match.group(0))

        prediction = result.get("prediction", "REAL").upper()
        if prediction not in ("REAL", "FAKE", "MISLEADING"):
            prediction = "REAL"

        return {
            "prediction":  prediction,
            "confidence":  int(result.get("confidence", 60)),
            "explanation": result.get("explanation", "LLM classification."),
            "keywords":    keywords,
        }

    except Exception as exc:
        logger.warning(f"[model] Groq API error: {exc}. Falling back to heuristic.")
        return _heuristic_classify(headline)


# ─── Public API ───────────────────────────────────────────────────────────────

def classify(article: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main classification entry point.

    Args:
        article: dict with at least {"title": str, "source": str}

    Returns:
        Full enriched prediction record.
    """
    headline = article.get("title", "").strip()
    source   = article.get("source", "Unknown")
    url      = article.get("url", "")

    if not headline:
        logger.warning("[model] Empty headline received, skipping.")
        return {}

    # Run the appropriate backend
    try:
        if MODEL_BACKEND == "groq" and GROQ_API_KEY:
            result = _groq_classify(headline)
        elif MODEL_BACKEND == "sklearn":
            result = _sklearn_classify(headline)
        else:
            result = _heuristic_classify(headline)
    except Exception as exc:
        logger.error(f"[model] Classification error: {exc}. Using heuristic fallback.")
        result = _heuristic_classify(headline)

    src_score = _source_credibility(source)

    # Adjust confidence based on source credibility
    if result["prediction"] == "REAL" and src_score >= 80:
        result["confidence"] = min(result["confidence"] + 5, 99)
    elif result["prediction"] == "FAKE" and src_score >= 80:
        # High-credibility source's FAKE prediction → downgrade slightly
        result["confidence"] = max(result["confidence"] - 10, 30)

    return {
        "headline":     headline,
        "source":       source,
        "url":          url,
        "prediction":   result["prediction"],
        "confidence":   result["confidence"],
        "explanation":  result["explanation"],
        "keywords":     result.get("keywords", []),
        "source_score": src_score,
        "timestamp":    _now_iso(),
        "backend":      MODEL_BACKEND,
    }


def batch_classify(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Classify a list of articles. Skips empty headlines."""
    results = []
    for article in articles:
        try:
            rec = classify(article)
            if rec:
                results.append(rec)
        except Exception as exc:
            logger.error(f"[model] Failed to classify article: {exc}")
    return results


# ─── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    SAMPLE_ARTICLES = [
        {
            "title": "RBI keeps repo rate unchanged at 6.5% for the third consecutive quarter",
            "source": "Economic Times",
            "url": "https://economictimes.com/sample",
        },
        {
            "title": "SHOCKING: Government hiding 5G towers that are KILLING BIRDS — WAKE UP INDIA!!",
            "source": "Unknown",
            "url": "",
        },
        {
            "title": "India signs bilateral trade agreement with UAE — official announcement",
            "source": "Hindustan Times",
            "url": "https://hindustantimes.com/sample",
        },
        {
            "title": "Doctors DON'T want you to know this one miracle cure that eliminates cancer",
            "source": "Unknown",
            "url": "",
        },
    ]

    print("\n" + "=" * 70)
    print(f"  Fake News Classification Test  (backend: {MODEL_BACKEND})")
    print("=" * 70)
    for art in SAMPLE_ARTICLES:
        rec = classify(art)
        print(f"\n  Headline  : {rec['headline'][:70]}")
        print(f"  Source    : {rec['source']} (credibility: {rec['source_score']})")
        print(f"  Prediction: {rec['prediction']}  (confidence: {rec['confidence']}%)")
        print(f"  Explanation: {rec['explanation']}")
        if rec["keywords"]:
            print(f"  🚩 Keywords: {rec['keywords']}")
    print("=" * 70)
