"""
consumer.py — Kafka consumer + fake news classifier for the real-time pipeline.

Responsibilities:
  1. Consume raw news records from Kafka topic "news-stream"
  2. Run model inference (model.py)
  3. Publish classified results to Kafka topic "news-results"
  4. Persist results to CSV and JSONL files
  5. Log statistics periodically

Environment variables:
  KAFKA_SERVERS      => comma-separated bootstrap servers (default: localhost:9092)
  NEWS_TOPIC         => input Kafka topic  (default: news-stream)
  RESULTS_TOPIC      => output Kafka topic (default: news-results)
  OUTPUT_DIR         => directory for CSV/JSONL output (default: ../Output)
  CONSUMER_GROUP     => Kafka consumer group ID (default: fake-news-consumer)
  LOG_LEVEL          => DEBUG | INFO | WARNING (default: INFO)
  MODEL_BACKEND      => heuristic | sklearn | groq (passed through to model.py)
"""

import os
import sys
import csv
import json
import time
import logging
import datetime
import threading
from pathlib import Path
from typing  import Dict, List, Optional, Any

# ─── Logging setup ────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("consumer")

# ─── Configuration ────────────────────────────────────────────────────────────
KAFKA_SERVERS    = os.getenv("KAFKA_SERVERS",   "localhost:9092").split(",")
NEWS_TOPIC       = os.getenv("NEWS_TOPIC",      "news-stream")
RESULTS_TOPIC    = os.getenv("RESULTS_TOPIC",   "news-results")
CONSUMER_GROUP   = os.getenv("CONSUMER_GROUP",  "fake-news-consumer")

_SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT    = os.path.dirname(_SCRIPT_DIR)
OUTPUT_DIR       = Path(os.getenv("OUTPUT_DIR", os.path.join(_PROJECT_ROOT, "Output")))

# Add src to path so model / scraper imports work
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# ─── Import model ──────────────────────────────────────────────────────────────
try:
    from model import classify
    logger.info("[consumer] model.py loaded successfully")
except ImportError as exc:
    logger.critical(f"[consumer] Cannot import model.py: {exc}")
    sys.exit(1)


# ─── Storage helpers ──────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH   = OUTPUT_DIR / "results.csv"
JSONL_PATH = OUTPUT_DIR / "results.jsonl"

_CSV_FIELDNAMES = [
    "timestamp", "headline", "source", "url",
    "prediction", "confidence", "explanation",
    "keywords", "source_score", "backend",
]

_csv_lock = threading.Lock()


def _init_csv():
    """Create CSV with header if it doesn't already exist."""
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
            writer.writeheader()
        logger.info(f"[consumer] Initialised CSV at {CSV_PATH}")


def _save_result(record: Dict[str, Any]):
    """Append a classified record to CSV and JSONL."""
    with _csv_lock:
        # Flatten keywords list for CSV
        flat = record.copy()
        flat["keywords"] = "|".join(flat.get("keywords", []))

        with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES,
                                    extrasaction="ignore")
            writer.writerow(flat)

        with open(JSONL_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ─── Kafka setup ──────────────────────────────────────────────────────────────

def _create_consumer():
    """
    Create a KafkaConsumer subscribed to NEWS_TOPIC.
    Returns None if kafka-python is unavailable.
    """
    try:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            NEWS_TOPIC,
            bootstrap_servers=KAFKA_SERVERS,
            group_id=CONSUMER_GROUP,
            auto_offset_reset="latest",         # start from newest messages
            enable_auto_commit=True,
            auto_commit_interval_ms=5_000,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            consumer_timeout_ms=5_000,           # raise StopIteration after 5s idle
            fetch_max_wait_ms=500,
            session_timeout_ms=30_000,
            heartbeat_interval_ms=3_000,
        )
        logger.info(
            f"[consumer] Kafka consumer connected → {KAFKA_SERVERS} | "
            f"topic: '{NEWS_TOPIC}' | group: '{CONSUMER_GROUP}'"
        )
        return consumer

    except ImportError:
        logger.error(
            "[consumer] kafka-python not installed. "
            "Running in OFFLINE demo mode."
        )
        return None
    except Exception as exc:
        logger.error(
            f"[consumer] Cannot connect to Kafka: {exc}. "
            "Running in OFFLINE demo mode."
        )
        return None


def _create_results_producer():
    """
    Create a KafkaProducer for writing to RESULTS_TOPIC.
    Returns None silently if unavailable.
    """
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks=1,
            retries=3,
            linger_ms=200,
        )
        logger.info(f"[consumer] Results producer ready → topic '{RESULTS_TOPIC}'")
        return producer
    except Exception as exc:
        logger.warning(f"[consumer] Results producer unavailable: {exc}")
        return None


# ─── Stats tracker ────────────────────────────────────────────────────────────

class _Stats:
    def __init__(self):
        self.total     = 0
        self.real      = 0
        self.fake      = 0
        self.misleading = 0
        self.errors    = 0
        self.start     = time.time()

    def update(self, prediction: str):
        self.total += 1
        if prediction == "REAL":
            self.real += 1
        elif prediction == "FAKE":
            self.fake += 1
        else:
            self.misleading += 1

    def report(self):
        elapsed = time.time() - self.start
        rate    = self.total / elapsed if elapsed > 0 else 0
        logger.info(
            f"[stats] Processed: {self.total} | "
            f"REAL: {self.real} | FAKE: {self.fake} | MISLEADING: {self.misleading} | "
            f"Errors: {self.errors} | Rate: {rate:.2f} rec/s"
        )


# ─── Processing ───────────────────────────────────────────────────────────────

def process_message(raw_article: Dict, results_producer=None) -> Optional[Dict]:
    """
    Classify a single raw article dict.
    Returns the enriched record, or None on failure.
    """
    try:
        record = classify(raw_article)
        if not record:
            return None

        # Publish to results topic
        if results_producer:
            try:
                results_producer.send(RESULTS_TOPIC, record)
            except Exception as exc:
                logger.warning(f"[consumer] Failed to send to results topic: {exc}")

        # Log prediction
        emoji = {"REAL": "✅", "FAKE": "🚨", "MISLEADING": "⚠️"}.get(
            record["prediction"], "❓"
        )
        logger.info(
            f"{emoji} [{record['prediction']:10s} {record['confidence']:3d}%] "
            f"[{record['source'][:20]:<20}] "
            f"{record['headline'][:60]}"
        )

        # Persist to disk
        _save_result(record)
        return record

    except Exception as exc:
        logger.error(f"[consumer] Error processing message: {exc}", exc_info=True)
        return None


# ─── Offline demo mode ────────────────────────────────────────────────────────

_DEMO_ARTICLES = [
    {"title": "RBI keeps repo rate unchanged at 6.5% for third consecutive quarter",
     "source": "Economic Times", "url": "https://economictimes.com"},
    {"title": "SHOCKING: 5G towers KILLING birds — Government HIDING the TRUTH!!",
     "source": "Unknown", "url": ""},
    {"title": "India's GDP growth rate rises to 7.2% in Q3, says Finance Ministry",
     "source": "Hindustan Times", "url": "https://hindustantimes.com"},
    {"title": "Doctors DON'T want you to know this miraculous cure for diabetes!",
     "source": "Unknown", "url": ""},
    {"title": "ISRO successfully launches PSLV-C60 mission from Sriharikota",
     "source": "The Hindu", "url": "https://thehindu.com"},
    {"title": "Breaking: Exclusive proof that government is hiding alien contact",
     "source": "Unknown", "url": ""},
    {"title": "Supreme Court issues notice on electoral bond case — hearing next Tuesday",
     "source": "NDTV", "url": "https://ndtv.com"},
    {"title": "You won't believe what Modi government is hiding about the economy",
     "source": "Unknown", "url": ""},
]


def _run_offline_demo(stats: _Stats):
    """Process demo articles when Kafka is unavailable."""
    logger.info(
        "\n[consumer] ── OFFLINE DEMO MODE ──────────────────────────────────\n"
        "            Kafka unavailable. Processing built-in demo articles.\n"
    )
    for art in _DEMO_ARTICLES:
        rec = process_message(art)
        if rec:
            stats.update(rec["prediction"])
        time.sleep(0.5)
    stats.report()


# ─── Main Kafka consumption loop ──────────────────────────────────────────────

def run():
    """
    Main consumer loop.
    Consumes from 'news-stream', classifies, writes to 'news-results' + disk.
    """
    logger.info("=" * 60)
    logger.info("  Fake News Detection — Kafka Consumer Starting")
    logger.info(f"  Kafka brokers  : {KAFKA_SERVERS}")
    logger.info(f"  Input topic    : {NEWS_TOPIC}")
    logger.info(f"  Output topic   : {RESULTS_TOPIC}")
    logger.info(f"  Consumer group : {CONSUMER_GROUP}")
    logger.info(f"  Output dir     : {OUTPUT_DIR}")
    logger.info("=" * 60)

    _init_csv()
    stats            = _Stats()
    consumer         = _create_consumer()
    results_producer = _create_results_producer()

    if consumer is None:
        _run_offline_demo(stats)
        return

    STATS_EVERY = 50   # print stats every N records

    try:
        while True:
            try:
                for message in consumer:
                    raw_article = message.value
                    rec = process_message(raw_article, results_producer)
                    if rec:
                        stats.update(rec["prediction"])
                    else:
                        stats.errors += 1

                    if stats.total % STATS_EVERY == 0:
                        stats.report()

            except StopIteration:
                # consumer_timeout_ms elapsed — no messages
                logger.debug("[consumer] Poll timeout — no new messages, waiting…")
                time.sleep(1)

            except Exception as exc:
                logger.error(f"[consumer] Message processing error: {exc}",
                             exc_info=True)
                time.sleep(2)

    except KeyboardInterrupt:
        logger.info("\n[consumer] Interrupted — shutting down gracefully…")
    finally:
        stats.report()
        if consumer:
            try:
                consumer.close()
            except Exception:
                pass
        if results_producer:
            try:
                results_producer.flush(timeout=10)
                results_producer.close(timeout=10)
            except Exception:
                pass
        logger.info(f"[consumer] Results saved → {CSV_PATH}")
        logger.info(f"[consumer] Results saved → {JSONL_PATH}")
        logger.info("[consumer] Consumer stopped.")


if __name__ == "__main__":
    run()
