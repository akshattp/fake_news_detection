"""
pipeline.py — Unified CLI entry point for the FakeWatch system.

Modes:
  python pipeline.py producer    — Run Kafka producer (ingest loop)
  python pipeline.py consumer    — Run Kafka consumer (classify loop)
  python pipeline.py both        — Run producer + consumer concurrently
  python pipeline.py demo        — Offline demo: scrape → classify → print
  python pipeline.py dashboard   — Launch Streamlit dashboard
  python pipeline.py test        — Quick smoke test of all modules

Usage:
  python pipeline.py demo                    # no Kafka needed
  python pipeline.py both                    # full streaming pipeline
  MODEL_BACKEND=groq python pipeline.py demo # use Groq LLM

Environment variables are loaded from .env if present.
"""

import os
import sys
import json
import time
import logging
import argparse
import threading
import subprocess
from pathlib import Path

# ─── Load .env if present ─────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
        print(f"[pipeline] Loaded environment from {_env_path}")
    else:
        _example = Path(__file__).parent / ".env.example"
        if _example.exists():
            load_dotenv(_example)
except ImportError:
    pass  # python-dotenv not installed; rely on shell env

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pipeline")

# ─── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
_SRC  = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


# ─── Mode: DEMO ───────────────────────────────────────────────────────────────

def run_demo(max_articles: int = 20):
    """
    Offline demo mode — no Kafka required.
    Scrapes real headlines OR uses built-in samples, then classifies them.
    Results are printed and saved to Output/.
    """
    print("\n" + "═" * 70)
    print("  FakeWatch — OFFLINE DEMO MODE")
    print("  No Kafka required. Scraping headlines and classifying live.")
    print("═" * 70 + "\n")

    # 1. Collect articles
    articles = []
    try:
        from scraper import scrape_all
        print("[demo] Scraping headlines from Economic Times & Hindustan Times…")
        scraped = scrape_all()
        articles.extend(scraped)
        print(f"[demo] Scraped {len(scraped)} articles from web\n")
    except Exception as exc:
        logger.warning(f"[demo] Scraping failed ({exc}) — using built-in samples")

    # 2. Fetch from NewsAPI
    try:
        from producer import fetch_newsdata
        print("[demo] Fetching from NewsData.io API…")
        api_arts = fetch_newsdata()
        articles.extend(api_arts)
        print(f"[demo] API returned {len(api_arts)} articles\n")
    except Exception as exc:
        logger.warning(f"[demo] NewsAPI fetch failed: {exc}")

    # 3. Fallback samples
    if not articles:
        print("[demo] Using built-in demo samples…\n")
        articles = [
            {"title": "RBI keeps repo rate unchanged at 6.5% for third consecutive quarter",
             "source": "Economic Times", "url": ""},
            {"title": "SHOCKING: 5G towers KILLING birds — Government HIDING the TRUTH!!",
             "source": "Unknown", "url": ""},
            {"title": "India GDP growth rises to 7.2% in Q3 says Finance Ministry",
             "source": "Hindustan Times", "url": ""},
            {"title": "Doctors DON'T want you to know this miraculous diabetes cure!",
             "source": "Unknown", "url": ""},
            {"title": "ISRO successfully launches PSLV-C60 mission from Sriharikota",
             "source": "NDTV", "url": ""},
            {"title": "Breaking: Exclusive proof government is hiding alien contact",
             "source": "Unknown", "url": ""},
            {"title": "Supreme Court issues notice on electoral bond case",
             "source": "The Hindu", "url": ""},
            {"title": "You won't believe what Modi government is hiding from farmers",
             "source": "Unknown", "url": ""},
            {"title": "India signs bilateral trade deal with UAE — official statement",
             "source": "Hindustan Times", "url": ""},
            {"title": "ONE WEIRD TRICK cures cancer — doctors don't want you to know!",
             "source": "Unknown", "url": ""},
        ]

    # Deduplicate
    seen, unique = set(), []
    for a in articles:
        if a["title"] not in seen:
            seen.add(a["title"])
            unique.append(a)
    articles = unique[:max_articles]

    # 4. Classify
    from model import classify
    output_dir = _ROOT / "Output"
    output_dir.mkdir(exist_ok=True)
    jsonl_path = output_dir / "results.jsonl"
    csv_path   = output_dir / "results.csv"

    results = []
    print(f"{'─'*70}")
    print(f"  {'LABEL':<12} {'CONF':>5}  {'SOURCE':<22}  HEADLINE")
    print(f"{'─'*70}")

    for art in articles:
        rec = classify(art)
        if not rec:
            continue
        results.append(rec)

        emoji = {"REAL": "✅", "FAKE": "🚨", "MISLEADING": "⚠️"}.get(rec["prediction"], "❓")
        label = f"{emoji} {rec['prediction']}"
        print(f"  {label:<14} {rec['confidence']:>3}%  {rec['source'][:20]:<22}  "
              f"{rec['headline'][:50]}{'…' if len(rec['headline'])>50 else ''}")
        if rec["keywords"]:
            print(f"   {'':14}       🔑 {', '.join(rec['keywords'][:3])}")

    print(f"{'─'*70}")
    print(f"\n  Total classified: {len(results)}")
    print(f"  REAL: {sum(1 for r in results if r['prediction']=='REAL')}  "
          f"FAKE: {sum(1 for r in results if r['prediction']=='FAKE')}  "
          f"MISLEADING: {sum(1 for r in results if r['prediction']=='MISLEADING')}\n")

    # 5. Save results
    import csv, datetime

    _CSV_FIELDS = [
        "timestamp", "headline", "source", "url",
        "prediction", "confidence", "explanation",
        "keywords", "source_score", "backend",
    ]

    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for rec in results:
            flat = rec.copy()
            flat["keywords"] = "|".join(flat.get("keywords", []))
            writer.writerow(flat)

    with open(jsonl_path, "a", encoding="utf-8") as jf:
        for rec in results:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  💾 Results saved → {csv_path.relative_to(_ROOT)}")
    print(f"  💾 Results saved → {jsonl_path.relative_to(_ROOT)}\n")
    return results


# ─── Mode: PRODUCER ───────────────────────────────────────────────────────────

def run_producer():
    """Launch the Kafka producer loop."""
    logger.info("[pipeline] Starting producer…")
    import producer as prod_module
    prod_module.run()


# ─── Mode: CONSUMER ───────────────────────────────────────────────────────────

def run_consumer():
    """Launch the Kafka consumer loop."""
    logger.info("[pipeline] Starting consumer…")
    import consumer as cons_module
    cons_module.run()


# ─── Mode: BOTH (concurrent threads) ─────────────────────────────────────────

def run_both():
    """Run producer and consumer concurrently using threads."""
    logger.info("[pipeline] Starting producer + consumer concurrently…")
    import producer as prod_module
    import consumer as cons_module

    prod_thread = threading.Thread(target=prod_module.run, name="producer", daemon=True)
    cons_thread = threading.Thread(target=cons_module.run, name="consumer", daemon=True)

    prod_thread.start()
    # Give producer a head start so Kafka has messages to consume
    time.sleep(5)
    cons_thread.start()

    try:
        while prod_thread.is_alive() or cons_thread.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\n[pipeline] Interrupted — threads will finish current cycle…")


# ─── Mode: DASHBOARD ──────────────────────────────────────────────────────────

def _find_streamlit() -> list:
    """
    Locate the streamlit executable or module across all Python environments.
    Returns a command list ready for subprocess.run().
    """
    import shutil
    # 1. Direct binary on PATH
    st = shutil.which("streamlit")
    if st:
        return [st, "run"]
    # 2. Common macOS user-install paths
    import glob
    patterns = [
        os.path.expanduser("~/Library/Python/*/bin/streamlit"),
        "/usr/local/bin/streamlit",
        "/opt/homebrew/bin/streamlit",
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            return [matches[0], "run"]
    # 3. Try every python3.x -m streamlit
    for minor in range(13, 7, -1):
        py = shutil.which(f"python3.{minor}")
        if py:
            try:
                result = subprocess.run(
                    [py, "-c", "import streamlit"],
                    capture_output=True, timeout=5
                )
                if result.returncode == 0:
                    return [py, "-m", "streamlit", "run"]
            except Exception:
                pass
    # 4. Current interpreter as last resort
    return [sys.executable, "-m", "streamlit", "run"]


def run_dashboard():
    """Launch the Streamlit dashboard via subprocess."""
    dashboard_path = _SRC / "dashboard.py"
    st_cmd = _find_streamlit()
    cmd = st_cmd + [
        str(dashboard_path),
        "--server.port=8501",
        "--server.address=localhost",
        "--browser.gatherUsageStats=false",
    ]
    logger.info(f"[pipeline] Launching Streamlit: {' '.join(cmd[:3])}…")
    logger.info("[pipeline] Dashboard → http://localhost:8501")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        logger.info("[pipeline] Dashboard stopped.")
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        logger.error(
            f"[pipeline] Could not launch Streamlit: {exc}\n"
            "  Install with: pip3 install streamlit\n"
            "  Or run directly: ~/.../python3.9 -m streamlit run src/dashboard.py"
        )


# ─── Mode: TEST ───────────────────────────────────────────────────────────────

def run_test():
    """Quick smoke test for all modules."""
    import importlib
    test_results = {}

    print("\n" + "═" * 60)
    print("  FakeWatch — System Smoke Test")
    print("═" * 60)

    # Test 1: model.py
    print("\n[1/4] Testing model.py…")
    try:
        from model import classify
        rec = classify({"title": "RBI keeps rates unchanged", "source": "Economic Times", "url": ""})
        assert rec["prediction"] in ("REAL", "FAKE", "MISLEADING")
        assert 0 <= rec["confidence"] <= 100
        print(f"  ✅ model.py OK → prediction={rec['prediction']} conf={rec['confidence']}%")
        test_results["model"] = True
    except Exception as exc:
        print(f"  ❌ model.py FAILED: {exc}")
        test_results["model"] = False

    # Test 2: scraper.py (import + function signature only)
    print("\n[2/4] Testing scraper.py…")
    try:
        from scraper import scrape_all, _clean_text, _fingerprint
        fp = _fingerprint("Test headline")
        assert len(fp) == 32  # MD5 hex
        cleaned = _clean_text("  Hello   World  ")
        assert cleaned == "Hello World"
        print("  ✅ scraper.py imported and helpers OK")
        test_results["scraper"] = True
    except Exception as exc:
        print(f"  ❌ scraper.py FAILED: {exc}")
        test_results["scraper"] = False

    # Test 3: producer.py (import + newsapi fetch)
    print("\n[3/4] Testing producer.py…")
    try:
        from producer import _fingerprint as pf, _clean_text as ct, collect_news
        pf_val = pf("hello world")
        assert len(pf_val) == 32
        print("  ✅ producer.py helpers OK")
        test_results["producer"] = True
    except Exception as exc:
        print(f"  ❌ producer.py FAILED: {exc}")
        test_results["producer"] = False

    # Test 4: consumer.py (import only)
    print("\n[4/4] Testing consumer.py (import)…")
    try:
        import consumer
        assert hasattr(consumer, "process_message")
        assert hasattr(consumer, "run")
        print("  ✅ consumer.py imported OK")
        test_results["consumer"] = True
    except Exception as exc:
        print(f"  ❌ consumer.py FAILED: {exc}")
        test_results["consumer"] = False

    # Summary
    passed = sum(test_results.values())
    total  = len(test_results)
    print("\n" + "─" * 60)
    print(f"  Results: {passed}/{total} passed")
    for module, ok in test_results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"    {status}  {module}.py")
    print("─" * 60 + "\n")

    if passed < total:
        sys.exit(1)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="FakeWatch — Real-Time Fake News Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py demo                        # Offline test
  python pipeline.py test                        # Smoke test all modules
  python pipeline.py producer                    # Start Kafka producer
  python pipeline.py consumer                    # Start Kafka consumer
  python pipeline.py both                        # Producer + consumer together
  python pipeline.py dashboard                   # Launch Streamlit UI

  MODEL_BACKEND=groq GROQ_API_KEY=xxx python pipeline.py demo
  MODEL_BACKEND=sklearn python pipeline.py demo
        """,
    )
    parser.add_argument(
        "mode",
        choices=["producer", "consumer", "both", "demo", "dashboard", "test"],
        help="Pipeline mode to run",
    )
    parser.add_argument(
        "--max-articles", type=int, default=20,
        help="Max articles to process in demo mode (default: 20)",
    )

    args = parser.parse_args()

    banner = f"""
╔══════════════════════════════════════════════════════════════╗
║        FakeWatch · Real-Time Fake News Detection             ║
║        Mode: {args.mode.upper():<48}║
║        Backend: {os.getenv('MODEL_BACKEND','heuristic').upper():<46}║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)

    if args.mode == "demo":
        run_demo(max_articles=args.max_articles)
    elif args.mode == "producer":
        run_producer()
    elif args.mode == "consumer":
        run_consumer()
    elif args.mode == "both":
        run_both()
    elif args.mode == "dashboard":
        run_dashboard()
    elif args.mode == "test":
        run_test()


if __name__ == "__main__":
    main()
