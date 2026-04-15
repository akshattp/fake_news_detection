# FakeWatch — Real-Time Fake News Detection System

> **BDA Internal Assessment · Group Implementation**
> A complete, production-grade streaming pipeline that ingests live Indian news headlines, classifies them as **REAL**, **FAKE**, or **MISLEADING** using AI, and displays results on a live editorial dashboard.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Project Structure](#3-project-structure)
4. [Data Ingestion — How We Collect News](#4-data-ingestion--how-we-collect-news)
5. [Kafka Streaming Pipeline](#5-kafka-streaming-pipeline)
6. [Classification Engine — How REAL / FAKE / MISLEADING Works](#6-classification-engine--how-real--fake--misleading-works)
7. [Dashboard](#7-dashboard)
8. [Storage & HDFS Scalability](#8-storage--hdfs-scalability)
9. [Output Format](#9-output-format)
10. [Quick Start](#10-quick-start)
11. [Environment Variables](#11-environment-variables)
12. [Docker Setup](#12-docker-setup)
13. [Key Code Aspects](#13-key-code-aspects)

---

## 1. Project Overview

FakeWatch is a **real-time misinformation detection system** built for the Indian news landscape. It continuously:

- **Scrapes** headlines from Economic Times, Hindustan Times, and Times of India
- **Fetches** live articles via the NewsData.io API (India edition)
- **Streams** all articles through **Apache Kafka** (topics: `news-stream` → `news-results`)
- **Classifies** each headline as `REAL`, `FAKE`, or `MISLEADING` with a confidence score
- **Stores** results to CSV and JSONL (HDFS-compatible)
- **Visualises** everything on a live editorial-style Streamlit dashboard

The system is fully modular, works without Kafka in offline/demo mode, and supports three classification backends — rule-based heuristics, scikit-learn ML, and Groq LLM.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA INGESTION LAYER                            │
│                                                                     │
│   ┌───────────────────┐     ┌──────────────────────────────────┐   │
│   │  NewsData.io API  │     │  Web Scrapers                    │   │
│   │  (India, English) │     │  • Economic Times  (HTML)        │   │
│   │  ~10 articles/req │     │  • Hindustan Times (Google RSS)  │   │
│   └────────┬──────────┘     │  • Times of India  (Google RSS)  │   │
│            └────────────────┴──────────────┐                   │   │
│                                            ▼                   │   │
│                               ┌──────────────────┐            │   │
│                               │   producer.py    │            │   │
│                               │  • Deduplication │            │   │
│                               │  • Text cleaning │            │   │
│                               │  • Every 60s     │            │   │
│                               └────────┬─────────┘            │   │
└────────────────────────────────────────│─────────────────────────┘
                                         │
                          Kafka topic: "news-stream"
                                         │
┌────────────────────────────────────────▼─────────────────────────┐
│                     PROCESSING LAYER                              │
│                                                                   │
│                    ┌──────────────────┐                          │
│                    │   consumer.py    │                          │
│                    │  • Reads Kafka   │                          │
│                    │  • Calls model   │                          │
│                    └────────┬─────────┘                          │
│                             │                                    │
│                    ┌────────▼─────────┐                          │
│                    │    model.py      │                          │
│                    │  Classification  │                          │
│                    │  Engine (3 modes)│                          │
│                    └────────┬─────────┘                          │
│                             │                                    │
│              ┌──────────────┼──────────────┐                     │
│         REAL ✅        FAKE 🚨     MISLEADING ⚠️                 │
│              │              │              │                     │
└──────────────┼──────────────┼──────────────┼─────────────────────┘
               │              │              │
               └──────────────┼──────────────┘
                              │
                    Kafka: "news-results"
                              │
               ┌──────────────┼──────────────┐
               ▼              ▼              ▼
         results.csv    results.jsonl   dashboard.py
                                     (Streamlit :8502)
```

---

## 3. Project Structure

```
Group_XX_Implementation/
│
├── pipeline.py              ← Unified CLI entry point (START HERE)
├── Dockerfile               ← Multi-stage Docker image
├── docker-compose.yml       ← Full stack: ZooKeeper + Kafka + 3 services
├── requirements.txt         ← All Python dependencies
├── .env.example             ← Environment variable template
│
├── src/
│   ├── scraper.py           ← Multi-source web scraper
│   ├── producer.py          ← Kafka producer (60-second polling loop)
│   ├── consumer.py          ← Kafka consumer + classifier runner
│   ├── model.py             ← Classification engine (3 backends)
│   ├── dashboard.py         ← Streamlit editorial dashboard
│   └── run_pipeline.py      ← Spark batch ML pipeline (IA baseline)
│
├── Dataset/
│   ├── Fake.csv             ← Kaggle fake news dataset (23,502 articles)
│   └── True.csv             ← Kaggle real news dataset (21,418 articles)
│
└── Output/
    ├── results.csv          ← Classified results (structured)
    ├── results.jsonl        ← Classified results (HDFS-ready)
    └── figure*.png          ← ML evaluation graphs
```

---

## 4. Data Ingestion — How We Collect News

### 4a. NewsData.io API (`producer.py`)

```python
NEWSDATA_URL = (
    "https://newsdata.io/api/1/latest"
    "?apikey=YOUR_KEY&country=in&language=en"
)

def fetch_newsdata() -> List[Dict]:
    resp = requests.get(NEWSDATA_URL, timeout=15)
    data = resp.json()
    return [
        {"title": a["title"], "source": a["source_id"], "url": a["link"]}
        for a in data.get("results", [])
        if a.get("title")
    ]
```

Returns ~10 fresh Indian news articles per call.

---

### 4b. Web Scraping (`scraper.py`)

Three sources, each with a dedicated strategy:

| Source | Method | Why |
|---|---|---|
| **Economic Times** | Direct HTML (`h2`, `h3` tags) | Allows scraping |
| **Hindustan Times** | Google News RSS (bypasses 403) | Direct scrape blocked |
| **Times of India** | Google News RSS | Most reliable via RSS |

**Google News RSS bypass pattern:**
```python
rss_url = (
    "https://news.google.com/rss/search"
    "?q=site:hindustantimes.com&hl=en-IN&gl=IN&ceid=IN:en"
)
```

**Deduplication uses MD5 fingerprinting:**
```python
def _fingerprint(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    return hashlib.md5(cleaned.encode()).hexdigest()
```

A rolling in-memory set of fingerprints (capped at 5,000) prevents the same headline from being processed twice across multiple scraping cycles.

**Retry with exponential backoff:**
```python
for attempt in range(1, MAX_RETRIES + 1):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException:
        wait = RETRY_DELAY ** attempt   # 2s, 4s, 8s
        time.sleep(wait)
```

In one cycle, the scraper typically collects **240+ unique articles**.

---

## 5. Kafka Streaming Pipeline

### Topics

| Topic | Direction | Content |
|---|---|---|
| `news-stream` | Producer → Consumer | Raw article `{title, source, url}` |
| `news-results` | Consumer → Dashboard | Classified records with all metadata |

### Producer (`producer.py`)

```python
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    acks='all',       # wait for all replicas
    retries=5,
    linger_ms=100,    # slight batching for throughput
)

def send_to_kafka(producer, articles):
    for art in articles:
        producer.send('news-stream', art)
    producer.flush(timeout=30)
```

Every 60 seconds (`POLL_INTERVAL`), it collects news from all sources and pushes to Kafka.

### Consumer (`consumer.py`)

```python
consumer = KafkaConsumer(
    'news-stream',
    bootstrap_servers=['localhost:9092'],
    group_id='fake-news-consumer',
    auto_offset_reset='latest',
    value_deserializer=lambda m: json.loads(m.decode('utf-8')),
    consumer_timeout_ms=5000,
)

for message in consumer:
    raw_article = message.value
    record = classify(raw_article)       # ← model.py
    results_producer.send('news-results', record)
    _save_result(record)                 # ← CSV + JSONL
```

**Graceful fallback:** If Kafka is unavailable, the consumer automatically runs an offline demo on 8 built-in sample articles so the system still demonstrates classification.

---

## 6. Classification Engine — How REAL / FAKE / MISLEADING Works

This is the core of the project. `model.py` contains a three-tier classification system.

---

### The Decision Logic (Heuristic Backend)

Every headline receives two scores:

#### Suspicious Score (pushes toward FAKE/MISLEADING)

The system searches the headline text for **16 suspicious regex patterns**:

```python
SUSPICIOUS_PATTERNS = [
    r"\byou won'?t believe\b",
    r"\bshock(ing|ed)?\b",
    r"\bproof\b.{0,20}\bsecret\b",
    r"\bconspiracy\b",
    r"\bdeep\s+state\b",
    r"\b5g\s+(kill|danger|covid)\b",
    r"\bcure\s+(cancer|covid|diabetes)\b",
    r"\bone\s+weird\s+trick\b",
    r"\bdoctors\s+don'?t\s+want\b",
    r"\bgovernment\s+hide[sd]?\b",
    # ... and more
]
```

Each matched pattern adds **+20 points** to the suspicious score (capped at 90).

**Additional suspicious signals:**
- 3+ ALL-CAPS words → +20 points  
- 2+ exclamation marks or question marks → +10 points

#### Credible Score (pushes toward REAL)

```python
CREDIBLE_PATTERNS = [
    r"\baccord?ing\s+to\b",
    r"\bofficial\b",
    r"\bstudy\s+(shows?|finds?)\b",
    r"\bgovernment\s+(announced?|confirmed?)\b",
    r"\bpress\s+conference\b",
    r"\bstatement\b",
    r"\breport(ed|s)?\b",
]
```

Each match adds **+15 points** to the credible score (capped at 60).

#### Final Decision

```
net_score = suspicious_score - credible_score

if net_score >= 40:    → FAKE       (confidence = 55 + net_score, max 95%)
elif net_score >= 15:  → MISLEADING (confidence = 48 + net_score, max 85%)
else:                  → REAL       (confidence = 60 + credible_score, max 92%)
```

**Concrete example:**

> *"SHOCKING: 5G towers KILLING birds — Government HIDING the TRUTH!!"*

- Matches: `shocking`, `5g kill`, `government hide` → **+60 suspicious**
- ALL-CAPS: `SHOCKING`, `KILLING`, `TRUTH` → **+20**
- `!!` → **+10**
- Credible hits: 0
- Net score = 90 → **FAKE, confidence 95%** ✅

> *"RBI keeps repo rate unchanged at 6.5%, says official statement"*

- No suspicious patterns → suspicious = 0
- Matches: `official`, `says` (report-like) → credible = +30
- Net score = -30 → **REAL, confidence 90%** ✅

---

### Source Credibility Scoring

Every classified record also carries a **source credibility score (0–100)**:

```python
SOURCE_CREDIBILITY = {
    "The Hindu":        90,
    "Economic Times":   85,
    "Hindustan Times":  80,
    "NDTV":             78,
    "Times of India":   75,
    "India Today":      72,
    "NewsAPI":          60,
    "Unknown":          40,
}
```

This score **adjusts the confidence**:
- High-credibility source + REAL prediction → confidence +5%
- High-credibility source + FAKE prediction → confidence −10% (benefit of doubt)

---

### Three Classification Backends

| Backend | Set with `MODEL_BACKEND=` | How it works |
|---|---|---|
| `heuristic` | *(default)* | Regex pattern matching (explained above) |
| `sklearn` | `MODEL_BACKEND=sklearn` | TF-IDF vectorisation + Logistic Regression trained on 44,000 Kaggle articles |
| `groq` | `MODEL_BACKEND=groq` | Groq LLM API (llama3-8b-8192) via structured prompt |

#### sklearn Backend

```python
# TF-IDF + Logistic Regression
vectorizer = TfidfVectorizer(max_features=50_000, sublinear_tf=True)
X = vectorizer.fit_transform(corpus)
clf = LogisticRegression(max_iter=1000, solver='saga', n_jobs=-1)
clf.fit(X_train, y_train)
# Achieves ~92% accuracy on Kaggle test set
```

#### Groq LLM Backend

```python
prompt = f"""You are a professional fake news detection system.

Classify the following headline strictly as one of:
- REAL
- FAKE
- MISLEADING

Return ONLY this JSON:
{{
  "prediction": "REAL|FAKE|MISLEADING",
  "confidence": <integer 0-100>,
  "explanation": "<one sentence>"
}}

Headline: "{headline}"
"""
```

The LLM response is parsed with regex to extract the JSON block, with heuristic fallback on any API error.

---

## 7. Dashboard

**URL:** `http://localhost:8502`

Built with Streamlit in an **editorial newspaper aesthetic**:
- Ivory paper background, Times New Roman + Playfair Display typography
- Deep navy sidebar, crimson (`#c8102e`) accents
- Two-column news card grid (like a real newspaper layout)

### Key features:

| Feature | Description |
|---|---|
| **▶ Start Feed** | Triggers a live scrape + classify + save cycle immediately |
| **⏹ Stop Feed** | Halts collection |
| **Clickable headlines** | Each headline links to the original source article (opens in new tab) |
| **Prediction pills** | Colour-coded: 🟢 REAL · 🔴 FAKE · 🟡 MISLEADING |
| **Confidence bar** | Visual bar showing classification certainty |
| **Source credibility** | Shows credibility score (0–100) for each source |
| **Keyword badges** | Highlights suspicious phrases that triggered the FAKE/MISLEADING verdict |
| **Charts** | Pie (verdict split), Bar (source distribution), Area (timeline) |
| **Sidebar filters** | Filter by verdict, minimum confidence, source |
| **CSV export** | One-click download of all classified results |

---

## 8. Storage & HDFS Scalability

Results are written in two formats simultaneously:

```python
# CSV — for analysis and export
with open("Output/results.csv", "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writerow(record)

# JSONL — one JSON object per line; directly ingestible by Hadoop/Spark
with open("Output/results.jsonl", "a") as f:
    f.write(json.dumps(record) + "\n")
```

**Uploading to HDFS:**
```bash
hdfs dfs -put Output/results.jsonl /user/fakewatch/results/
```

**Reading with Spark:**
```python
df = spark.read.json("hdfs:///user/fakewatch/results/*.jsonl")
df.filter(df.prediction == "FAKE").show()
```

The JSONL format is **line-delimited** — each line is independent — so Hadoop can split the file across nodes without any pre-processing.

---

## 9. Output Format

Every classified article produces exactly this JSON structure:

```json
{
  "headline":     "RBI keeps repo rate unchanged at 6.5% for third consecutive quarter",
  "source":       "Economic Times",
  "url":          "https://economictimes.indiatimes.com/...",
  "prediction":   "REAL",
  "confidence":   87,
  "explanation":  "No strong fake-news indicators found. Headline follows standard journalistic language patterns.",
  "keywords":     [],
  "source_score": 85,
  "timestamp":    "2026-04-15T07:42:56Z",
  "backend":      "heuristic"
}
```

```json
{
  "headline":     "SHOCKING: 5G towers KILLING birds — Government HIDING the TRUTH!!",
  "source":       "Unknown",
  "url":          "",
  "prediction":   "FAKE",
  "confidence":   95,
  "explanation":  "Multiple suspicious patterns detected (3 flags). Headline contains sensational language typical of misinformation.",
  "keywords":     ["shocking", "5g kill", "government hide"],
  "source_score": 40,
  "timestamp":    "2026-04-15T07:43:01Z",
  "backend":      "heuristic"
}
```

---

## 10. Quick Start

### Instant offline demo (no Kafka, no setup)

```bash
cd BDA-IA/Group_XX_Implementation

pip3 install -r requirements.txt

python3 pipeline.py demo
```

### Smoke test all modules

```bash
python3 pipeline.py test
# Expected: 4/4 PASS
```

### Full Kafka streaming pipeline

```bash
# Terminal 1: Producer (scrapes + sends to Kafka every 60s)
python3 pipeline.py producer

# Terminal 2: Consumer (reads Kafka + classifies + saves)
python3 pipeline.py consumer

# Terminal 3: Dashboard
python3 pipeline.py dashboard
# → http://localhost:8502
```

### Run everything at once

```bash
python3 pipeline.py both     # producer + consumer concurrently
```

### Switch classification backend

```bash
# Use Groq LLM (best accuracy, get key at console.groq.com)
MODEL_BACKEND=groq GROQ_API_KEY=your_key python3 pipeline.py demo

# Use sklearn (92% accuracy, uses Kaggle dataset)
MODEL_BACKEND=sklearn python3 pipeline.py demo
```

---

## 11. Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `NEWSDATA_API_KEY` | *(built-in)* | newsdata.io API key |
| `KAFKA_SERVERS` | `localhost:9092` | Kafka broker address(es) |
| `NEWS_TOPIC` | `news-stream` | Raw news Kafka topic |
| `RESULTS_TOPIC` | `news-results` | Classified results Kafka topic |
| `POLL_INTERVAL` | `60` | Seconds between producer cycles |
| `MODEL_BACKEND` | `heuristic` | `heuristic` / `sklearn` / `groq` |
| `GROQ_API_KEY` | — | Groq API key (groq backend only) |
| `OUTPUT_DIR` | `./Output` | Where CSV and JSONL are saved |
| `REFRESH_SECS` | `15` | Dashboard auto-refresh interval |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` |

---

## 12. Docker Setup

Spin up the complete stack with a single command:

```bash
docker compose up --build
```

This starts five services:

| Service | Image | Port |
|---|---|---|
| `zookeeper` | `confluentinc/cp-zookeeper:7.6.0` | 2181 |
| `kafka` | `confluentinc/cp-kafka:7.6.0` | **9092** |
| `kafka-init` | One-shot topic creator | — |
| `producer` | `fakewatch-app` | — |
| `consumer` | `fakewatch-app` | — |
| `dashboard` | `fakewatch-app` | **8501** |

**Access the dashboard:** `http://localhost:8501`

---

## 13. Key Code Aspects

### Deduplication (Rolling MD5 Set)

```python
_SEEN_FINGERPRINTS: set = set()
_MAX_SEEN = 5_000

def _is_duplicate(title: str) -> bool:
    global _SEEN_FINGERPRINTS
    fp = _fingerprint(title)
    if fp in _SEEN_FINGERPRINTS:
        return True
    if len(_SEEN_FINGERPRINTS) >= _MAX_SEEN:
        # evict oldest half to prevent unbounded memory growth
        keep = set(list(_SEEN_FINGERPRINTS)[-(_MAX_SEEN // 2):])
        _SEEN_FINGERPRINTS = keep
    _SEEN_FINGERPRINTS.add(fp)
    return False
```

### Classification Decision Tree

```
headline
    │
    ├── Extract suspicious_score  (regex patterns × 20 each, capped at 90)
    │   + all-caps bonus          (+20 if ≥3 ALL-CAPS words)
    │   + clickbait punctuation   (+10 if ≥2 '!' or '?')
    │
    ├── Extract credible_score    (journalistic phrases × 15 each, capped at 60)
    │
    ├── net_score = suspicious_score - credible_score
    │
    ├── if net_score ≥ 40  → FAKE        (confidence = min(55 + net, 95))
    ├── if net_score ≥ 15  → MISLEADING  (confidence = min(48 + net, 85))
    └── else               → REAL        (confidence = min(60 + credible, 92))
```

### Producer Retry Logic

```python
for attempt in range(1, MAX_RETRIES + 1):   # 3 attempts
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as exc:
        wait = RETRY_DELAY ** attempt        # exponential: 2s, 4s, 8s
        time.sleep(wait)
```

### Concurrent Producer + Consumer

```python
def run_both():
    prod_thread = threading.Thread(target=producer.run, daemon=True)
    cons_thread = threading.Thread(target=consumer.run, daemon=True)
    prod_thread.start()
    time.sleep(5)          # give producer a head start
    cons_thread.start()
    while prod_thread.is_alive() or cons_thread.is_alive():
        time.sleep(1)
```

### Kafka Producer Configuration

```python
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    acks='all',            # wait for all in-sync replicas
    retries=5,
    retry_backoff_ms=500,
    linger_ms=100,         # batch for 100ms before sending
    request_timeout_ms=30_000,
)
```

---

## Dependencies

```
kafka-python     — Kafka producer and consumer client
requests         — HTTP requests (API + scraping)
beautifulsoup4   — HTML parsing for Economic Times
scikit-learn     — TF-IDF, Logistic Regression, Random Forest
streamlit        — Live dashboard
plotly           — Interactive charts
pandas           — Data manipulation
pyspark          — Batch ML pipeline
python-dotenv    — .env file loading
```

---

*FakeWatch · BDA Internal Assessment · Built with Apache Kafka, Python, and Streamlit*
