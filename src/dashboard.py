"""
dashboard.py — FakeWatch Streamlit Dashboard
Editorial / newspaper aesthetic · Times New Roman · Light theme
"""

import os
import sys
import json
import time
import datetime
from pathlib import Path

import streamlit as st
import pandas as pd

# ─── Path setup ───────────────────────────────────────────────────────────────
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
OUTPUT_DIR    = _PROJECT_ROOT / "Output"
JSONL_PATH    = OUTPUT_DIR / "results.jsonl"

if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

KAFKA_SERVERS  = os.getenv("KAFKA_SERVERS", "localhost:9092").split(",")
RESULTS_TOPIC  = os.getenv("RESULTS_TOPIC", "news-results")
REFRESH_SECS   = int(os.getenv("REFRESH_SECS", "15"))

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title    = "FakeWatch · News Intelligence",
    page_icon     = "🗞️",
    layout        = "wide",
    initial_sidebar_state = "expanded",
)

# ─── CSS — Editorial Newspaper Style ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700;800&family=Source+Serif+4:wght@300;400;600&display=swap');

/* ── Global reset to ivory/paper background ── */
html, body, [class*="css"] {
    font-family: 'Times New Roman', 'Georgia', serif !important;
    background-color: #f7f4ef !important;
    color: #1a1a2e !important;
}
.stApp {
    background-color: #f7f4ef !important;
    background-image: none !important;
}
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1300px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #1a1a2e !important;
    border-right: 3px solid #c8102e;
}
[data-testid="stSidebar"] * {
    color: #e8e4dc !important;
    font-family: 'Times New Roman', serif !important;
}
[data-testid="stSidebar"] .stCheckbox label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #c8d0d8 !important;
    font-size: 0.85rem !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #e8c068 !important;
}

/* ── Masthead / Banner ── */
.masthead {
    border-top: 5px solid #1a1a2e;
    border-bottom: 2px solid #1a1a2e;
    padding: 1.2rem 0 1rem;
    margin-bottom: 0.5rem;
    text-align: center;
}
.masthead-title {
    font-family: 'Playfair Display', 'Times New Roman', serif;
    font-size: 3.6rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    color: #1a1a2e;
    line-height: 1;
    margin-bottom: 0.25rem;
}
.masthead-sub {
    font-family: 'Times New Roman', serif;
    font-size: 0.92rem;
    color: #555;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    border-top: 1px solid #ccc;
    border-bottom: 1px solid #ccc;
    padding: 0.35rem 0;
    margin-top: 0.4rem;
}
.edition-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'Times New Roman', serif;
    font-size: 0.8rem;
    color: #666;
    padding: 0.4rem 0.2rem 0.6rem;
    border-bottom: 1px solid #ddd;
    margin-bottom: 1rem;
}
.edition-bar .red-label {
    background: #c8102e;
    color: white;
    font-weight: bold;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 0.15rem 0.55rem;
    border-radius: 2px;
}

/* ── Section divider ── */
.section-rule {
    border: none;
    border-top: 2.5px solid #1a1a2e;
    margin: 1.4rem 0 0.8rem;
}
.section-rule-thin {
    border: none;
    border-top: 1px solid #ccc;
    margin: 1rem 0 0.8rem;
}
.section-label {
    font-family: 'Times New Roman', serif;
    font-size: 0.72rem;
    font-weight: bold;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #c8102e;
    margin-bottom: 0.3rem;
}

/* ── KPI / Stat boxes ── */
.stat-box {
    background: #ffffff;
    border: 1px solid #d8d0c4;
    border-top: 4px solid #1a1a2e;
    border-radius: 2px;
    padding: 1.1rem 1rem;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.stat-box.red-top   { border-top-color: #c8102e; }
.stat-box.green-top { border-top-color: #2d7a4f; }
.stat-box.amber-top { border-top-color: #b45309; }
.stat-box.blue-top  { border-top-color: #1d4e89; }
.stat-number {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: #1a1a2e;
    line-height: 1;
}
.stat-label {
    font-family: 'Times New Roman', serif;
    font-size: 0.72rem;
    color: #777;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}

/* ── Scraping control bar ── */
.control-bar {
    background: #ffffff;
    border: 1px solid #d8d0c4;
    border-left: 5px solid #c8102e;
    border-radius: 2px;
    padding: 0.85rem 1.2rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    margin-bottom: 0.5rem;
}
.status-live {
    font-family: 'Times New Roman', serif;
    font-size: 0.8rem;
    color: #2d7a4f;
    font-weight: bold;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.status-stopped {
    font-family: 'Times New Roman', serif;
    font-size: 0.8rem;
    color: #c8102e;
    font-weight: bold;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.status-dot-live {
    display: inline-block; width:9px; height:9px; border-radius:50%;
    background:#2d7a4f; margin-right:5px;
    animation: blink 1.4s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.25} }
.status-dot-off {
    display: inline-block; width:9px; height:9px; border-radius:50%;
    background:#c8102e; margin-right:5px;
}

/* ── News card ── */
.news-card {
    background: #ffffff;
    border: 1px solid #ddd;
    border-radius: 2px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    transition: box-shadow 0.15s, transform 0.15s;
    border-left: 4px solid #ddd;
}
.news-card:hover {
    box-shadow: 0 3px 12px rgba(0,0,0,0.1);
    transform: translateX(2px);
}
.news-card.card-REAL        { border-left-color: #2d7a4f; }
.news-card.card-FAKE        { border-left-color: #c8102e; }
.news-card.card-MISLEADING  { border-left-color: #b45309; }

/* Prediction pill */
.pill {
    display: inline-block;
    padding: 0.18rem 0.7rem;
    border-radius: 2px;
    font-family: 'Times New Roman', serif;
    font-size: 0.7rem;
    font-weight: bold;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.pill-REAL       { background:#2d7a4f; color:#fff; }
.pill-FAKE       { background:#c8102e; color:#fff; }
.pill-MISLEADING { background:#b45309; color:#fff; }

/* Headline link */
.headline-link {
    font-family: 'Playfair Display', 'Times New Roman', serif !important;
    font-size: 1.06rem;
    font-weight: 600;
    color: #1a1a2e !important;
    text-decoration: none;
    line-height: 1.4;
    display: block;
    margin: 0.35rem 0 0.25rem;
    transition: color 0.15s;
}
.headline-link:hover { color: #c8102e !important; }
.headline-plain {
    font-family: 'Playfair Display', 'Times New Roman', serif;
    font-size: 1.06rem;
    font-weight: 600;
    color: #1a1a2e;
    line-height: 1.4;
    margin: 0.35rem 0 0.25rem;
}

.byline {
    font-family: 'Times New Roman', serif;
    font-size: 0.77rem;
    color: #888;
    font-style: italic;
}
.explanation-text {
    font-family: 'Times New Roman', serif;
    font-size: 0.87rem;
    color: #444;
    line-height: 1.5;
    margin-top: 0.3rem;
}

/* Keyword chips */
.kw-chip {
    display: inline-block;
    border: 1px solid #c8102e;
    color: #c8102e;
    font-family: 'Times New Roman', serif;
    font-size: 0.68rem;
    padding: 0.1rem 0.45rem;
    border-radius: 2px;
    margin-right: 0.3rem;
    letter-spacing: 0.04em;
}

/* Confidence bar */
.conf-wrap { background:#eee; border-radius:1px; height:4px; margin:0.3rem 0; }
.conf-fill  { height:4px; border-radius:1px; }

/* Buttons override */
.stButton > button {
    border-radius: 2px !important;
    font-family: 'Times New Roman', serif !important;
    font-weight: bold !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    font-size: 0.78rem !important;
    border: 2px solid #1a1a2e !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background-color: #1a1a2e !important;
    color: #f7f4ef !important;
}
button[kind="primary"] {
    background-color: #c8102e !important;
    color: white !important;
    border-color: #c8102e !important;
}
button[kind="primary"]:hover {
    background-color: #9a0c23 !important;
    border-color: #9a0c23 !important;
}

/* Streamlit caption / metric overrides */
.stCaption { font-family: 'Times New Roman', serif !important; color: #666 !important; }
.stMarkdown p { font-family: 'Times New Roman', serif !important; }
h1,h2,h3,h4 { font-family: 'Playfair Display', serif !important; color: #1a1a2e !important; }

/* ── Two-column news grid ── */
.news-grid-col { padding: 0 0.4rem; }

/* ── Footer ── */
.footer {
    border-top: 2px solid #1a1a2e;
    padding: 0.9rem 0;
    text-align: center;
    font-family: 'Times New Roman', serif;
    font-size: 0.78rem;
    color: #888;
    letter-spacing: 0.05em;
    margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)


# ─── Session state ────────────────────────────────────────────────────────────
for key, default in [
    ("scraping_active", False),
    ("last_scrape_time", None),
    ("scrape_count", 0),
    ("scrape_msg", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Live scrape cycle ────────────────────────────────────────────────────────
def _run_scrape_cycle():
    import csv as _csv
    try:
        from scraper  import scrape_all
        from producer import fetch_newsdata
        from model    import classify

        OUTPUT_DIR.mkdir(exist_ok=True)
        jsonl_path = OUTPUT_DIR / "results.jsonl"
        csv_path   = OUTPUT_DIR / "results.csv"
        _CSV_FIELDS = [
            "timestamp","headline","source","url",
            "prediction","confidence","explanation",
            "keywords","source_score","backend",
        ]
        articles = scrape_all() + fetch_newsdata()
        seen, unique = set(), []
        for a in articles:
            if a.get("title") and a["title"] not in seen:
                seen.add(a["title"])
                unique.append(a)

        new_count = 0
        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as cf, \
             open(jsonl_path, "a", encoding="utf-8") as jf:
            writer = _csv.DictWriter(cf, fieldnames=_CSV_FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            for art in unique:
                rec = classify(art)
                if not rec:
                    continue
                flat = rec.copy()
                flat["keywords"] = "|".join(flat.get("keywords", []))
                writer.writerow(flat)
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new_count += 1
        return new_count, len(unique)
    except Exception as exc:
        return 0, 0


# ─── Data loading ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=5)
def load_results() -> pd.DataFrame:
    if not JSONL_PATH.exists():
        return pd.DataFrame()
    records = []
    try:
        with open(JSONL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
    except Exception:
        pass
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        df = df.sort_values("timestamp", ascending=False)
    return df


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _conf_color(conf: int) -> str:
    if conf >= 80: return "#2d7a4f"
    if conf >= 55: return "#b45309"
    return "#c8102e"

def _now_str() -> str:
    now = datetime.datetime.now()
    return now.strftime("%A, %d %B %Y  ·  %I:%M %p IST")


# ─── MASTHEAD ────────────────────────────────────────────────────────────────
def render_masthead():
    st.markdown(f"""
    <div class="masthead">
        <div class="masthead-title">🗞 FakeWatch</div>
        <div class="masthead-sub">
            India's Real-Time Fake News Intelligence Bulletin
        </div>
    </div>
    <div class="edition-bar">
        <span>{_now_str()}</span>
        <span class="red-label">● Live Intelligence</span>
        <span>Powered by AI · BDA Internal Assessment</span>
    </div>
    """, unsafe_allow_html=True)


# ─── SCRAPING CONTROL BAR ────────────────────────────────────────────────────
def render_controls():
    is_running = st.session_state.scraping_active

    col_dot, col_btn, col_info, col_stop = st.columns([0.03, 0.16, 0.63, 0.18])

    with col_dot:
        dot = '<span class="status-dot-live"></span>' if is_running \
              else '<span class="status-dot-off"></span>'
        st.markdown(
            f'<div style="padding:0.62rem 0">{dot}</div>',
            unsafe_allow_html=True,
        )

    with col_btn:
        if not is_running:
            if st.button("▶  Start Feed", type="primary", use_container_width=True):
                st.session_state.scraping_active = True
                st.session_state.scrape_msg = "Starting first collection cycle…"
                st.rerun()
        else:
            st.markdown(
                '<div style="font-family:\'Times New Roman\',serif;font-size:0.82rem;'
                'color:#2d7a4f;font-weight:bold;padding:0.55rem 0;letter-spacing:0.06em">'
                'COLLECTING LIVE</div>',
                unsafe_allow_html=True,
            )

    with col_info:
        ts = st.session_state.last_scrape_time
        ts_str = f"Last collection: {ts.strftime('%H:%M:%S')}" if ts else "No collection yet"
        cnt    = st.session_state.scrape_count
        st.markdown(
            f'<div style="font-family:\'Times New Roman\',serif;font-size:0.82rem;'
            f'color:#555;padding:0.55rem 0;">'
            f'🕐 {ts_str} &nbsp;·&nbsp; {cnt} records collected</div>',
            unsafe_allow_html=True,
        )

    with col_stop:
        if is_running:
            if st.button("⏹  Stop Feed", type="secondary", use_container_width=True):
                st.session_state.scraping_active = False
                st.session_state.scrape_msg = "Collection stopped."
                st.rerun()

    if st.session_state.scrape_msg:
        st.caption(f"ℹ️  {st.session_state.scrape_msg}")

    if is_running:
        with st.spinner("Collecting and analysing headlines…"):
            new_count, raw_count = _run_scrape_cycle()
        st.session_state.last_scrape_time = datetime.datetime.now()
        st.session_state.scrape_count    += new_count
        st.session_state.scrape_msg = (
            f"Collection complete — {raw_count} headlines gathered, "
            f"{new_count} new records classified and saved."
        )
        st.cache_data.clear()


# ─── STATS ROW ───────────────────────────────────────────────────────────────
def render_stats(df: pd.DataFrame):
    total      = len(df)
    real_cnt   = int((df["prediction"] == "REAL").sum())       if total else 0
    fake_cnt   = int((df["prediction"] == "FAKE").sum())       if total else 0
    misled_cnt = int((df["prediction"] == "MISLEADING").sum()) if total else 0
    avg_conf   = int(df["confidence"].mean())                  if total else 0
    fake_pct   = f"{fake_cnt/total*100:.1f}%" if total else "—"

    cols = st.columns(5)
    defs = [
        (str(total),      "Total Articles",      "stat-box blue-top"),
        (str(real_cnt),   "Verified Real",        "stat-box green-top"),
        (str(fake_cnt),   f"Flagged Fake ({fake_pct})", "stat-box red-top"),
        (str(misled_cnt), "Misleading",           "stat-box amber-top"),
        (f"{avg_conf}%",  "Avg. Confidence",      "stat-box"),
    ]
    for col, (val, label, cls) in zip(cols, defs):
        col.markdown(f"""
        <div class="{cls}">
          <div class="stat-number">{val}</div>
          <div class="stat-label">{label}</div>
        </div>""", unsafe_allow_html=True)


# ─── CHARTS ──────────────────────────────────────────────────────────────────
def render_charts(df: pd.DataFrame):
    if df.empty:
        return

    st.markdown('<div class="section-label">Analysis</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Verdict Distribution**")
        counts = df["prediction"].value_counts().reset_index()
        counts.columns = ["Prediction", "Count"]
        try:
            import plotly.graph_objects as go
            colors = {
                "REAL":       "#2d7a4f",
                "FAKE":       "#c8102e",
                "MISLEADING": "#b45309",
            }
            fig = go.Figure(go.Pie(
                labels=counts["Prediction"], values=counts["Count"],
                hole=0.52,
                marker=dict(
                    colors=[colors.get(p,"#999") for p in counts["Prediction"]],
                    line=dict(color="#f7f4ef", width=2),
                ),
                textfont=dict(family="Times New Roman", size=12),
            ))
            fig.update_layout(
                paper_bgcolor="#ffffff",
                plot_bgcolor ="#ffffff",
                font=dict(family="Times New Roman, serif", color="#1a1a2e"),
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(font=dict(family="Times New Roman", size=11)),
                height=240,
            )
            st.plotly_chart(fig, width="stretch")
        except ImportError:
            st.bar_chart(counts.set_index("Prediction"))

    with col2:
        st.markdown("**Articles by Source**")
        if "source" in df.columns:
            src = df["source"].value_counts().head(6).reset_index()
            src.columns = ["Source", "Count"]
            try:
                import plotly.graph_objects as go
                fig2 = go.Figure(go.Bar(
                    x=src["Count"], y=src["Source"], orientation="h",
                    marker=dict(
                        color=src["Count"],
                        colorscale=[[0,"#d8d0c4"],[1,"#1a1a2e"]],
                        showscale=False,
                    ),
                    text=src["Count"], textposition="outside",
                    textfont=dict(family="Times New Roman", size=11),
                ))
                fig2.update_layout(
                    paper_bgcolor="#ffffff", plot_bgcolor="#f9f7f4",
                    font=dict(family="Times New Roman, serif", color="#1a1a2e"),
                    xaxis=dict(showgrid=False, zeroline=False, title=""),
                    yaxis=dict(showgrid=False, title=""),
                    margin=dict(l=20, r=40, t=20, b=20),
                    height=240,
                )
                st.plotly_chart(fig2, width="stretch")
            except ImportError:
                st.bar_chart(src.set_index("Source"))


# ─── TIMELINE ────────────────────────────────────────────────────────────────
def render_timeline(df: pd.DataFrame):
    if df.empty or "timestamp" not in df.columns:
        return
    try:
        import plotly.graph_objects as go
        df_t = df.dropna(subset=["timestamp"]).copy()
        df_t["hour"] = df_t["timestamp"].dt.floor("h")
        colors = {"REAL":"#2d7a4f","FAKE":"#c8102e","MISLEADING":"#b45309"}
        fig = go.Figure()
        for pred in ["REAL","FAKE","MISLEADING"]:
            sub = df_t[df_t["prediction"]==pred].groupby("hour").size().reset_index(name="n")
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["hour"], y=sub["n"], name=pred,
                fill="tozeroy",
                line=dict(color=colors[pred], width=1.5),
                fillcolor=colors[pred].replace(")", ",0.12)").replace("rgb","rgba"),
                mode="lines",
            ))
        fig.update_layout(
            paper_bgcolor="#ffffff", plot_bgcolor="#f9f7f4",
            font=dict(family="Times New Roman, serif", color="#1a1a2e", size=11),
            xaxis=dict(showgrid=True, gridcolor="#eee", title=""),
            yaxis=dict(showgrid=True, gridcolor="#eee", title="Articles"),
            legend=dict(orientation="h", y=-0.2, font=dict(family="Times New Roman", size=11)),
            margin=dict(l=20, r=20, t=20, b=40),
            height=220,
        )
        st.plotly_chart(fig, width="stretch")
    except ImportError:
        pass


# ─── NEWS FEED CARDS ─────────────────────────────────────────────────────────
def render_feed(df: pd.DataFrame, max_cards: int = 50):
    st.markdown('<div class="section-label">Live Intelligence Feed</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)

    if df.empty:
        st.markdown(
            '<p style="font-family:\'Times New Roman\',serif;color:#888;font-style:italic;">'
            'No records yet. Click <strong>▶ Start Feed</strong> to begin collecting.</p>',
            unsafe_allow_html=True,
        )
        return

    # Two-column newspaper layout
    left_col, right_col = st.columns(2)
    rows  = df.head(max_cards).to_dict("records")
    left  = rows[0::2]
    right = rows[1::2]

    def _card(row):
        pred       = row.get("prediction", "REAL")
        conf       = int(row.get("confidence", 0))
        headline   = str(row.get("headline", ""))
        source     = str(row.get("source",   "Unknown"))
        url        = str(row.get("url", "") or "")
        expl       = str(row.get("explanation", ""))
        ts         = row.get("timestamp")
        ts_str     = ts.strftime("%d %b %Y, %H:%M") if hasattr(ts,"strftime") else str(ts)
        src_score  = int(row.get("source_score", 0))
        keywords   = row.get("keywords", [])
        if isinstance(keywords, str):
            keywords = [k for k in keywords.split("|") if k]
        cc = _conf_color(conf)

        # Clickable or plain headline
        if url.startswith("http"):
            hl_html = (
                f'<a class="headline-link" href="{url}" '
                f'target="_blank" rel="noopener noreferrer">{headline}</a>'
            )
        else:
            hl_html = f'<div class="headline-plain">{headline}</div>'

        kw_html = "".join(f'<span class="kw-chip">{k}</span>' for k in keywords[:3])
        conf_fill = f'background:{cc};width:{conf}%'

        return f"""
        <div class="news-card card-{pred}">
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
            <span class="pill pill-{pred}">{pred}</span>
            <span style="font-family:'Times New Roman',serif;font-size:0.75rem;color:{cc};font-weight:bold">
              {conf}% confidence
            </span>
            <span style="font-family:'Times New Roman',serif;font-size:0.73rem;color:#999;margin-left:auto">
              {source} · ⭐ {src_score}
            </span>
          </div>
          {hl_html}
          <div class="conf-wrap"><div class="conf-fill" style="{conf_fill}"></div></div>
          <div class="explanation-text">{expl[:140]}{'…' if len(expl)>140 else ''}</div>
          {('<div style="margin-top:0.4rem">'+kw_html+'</div>') if kw_html else ''}
          <div class="byline" style="margin-top:0.4rem">🕐 {ts_str}</div>
        </div>"""

    with left_col:
        for row in left:
            st.markdown(_card(row), unsafe_allow_html=True)
    with right_col:
        for row in right:
            st.markdown(_card(row), unsafe_allow_html=True)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
def render_sidebar(df: pd.DataFrame):
    with st.sidebar:
        st.markdown("## 🗞 FakeWatch")
        st.markdown("---")
        st.markdown("### Filter Results")

        show_real       = st.checkbox("✅  Real News",       value=True)
        show_fake       = st.checkbox("🚨  Fake News",       value=True)
        show_misleading = st.checkbox("⚠️   Misleading",      value=True)

        st.markdown("---")
        st.markdown("### Confidence")
        min_conf = st.slider("Min. confidence (%)", 0, 100, 0, step=5)

        st.markdown("---")
        st.markdown("### Source")
        src_opts = ["All"] + (sorted(df["source"].dropna().unique().tolist()) if not df.empty else [])
        selected_src = st.selectbox("Filter by source", src_opts)

        st.markdown("---")
        st.markdown("### Auto-Refresh")
        auto_ref  = st.checkbox("Enable auto-refresh", value=False)
        ref_secs  = st.slider("Interval (seconds)", 10, 120, REFRESH_SECS, step=10) if auto_ref else None

        st.markdown("---")
        st.markdown("### Export")
        if not df.empty:
            st.download_button(
                "⬇  Download CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"fakewatch_{datetime.datetime.utcnow():%Y%m%d_%H%M}.csv",
                mime="text/csv",
            )

        st.markdown("---")
        file_ok   = JSONL_PATH.exists()
        rec_count = sum(1 for _ in open(JSONL_PATH) if _.strip()) if file_ok else 0
        st.markdown(f"**Store:** {'🟢' if file_ok else '🟡'} {rec_count} records")
        st.caption(str(JSONL_PATH.relative_to(_PROJECT_ROOT)))

    allowed = [p for p, s in [("REAL",show_real),("FAKE",show_fake),("MISLEADING",show_misleading)] if s]
    filtered = df.copy()
    if not filtered.empty:
        if "prediction" in filtered.columns:
            filtered = filtered[filtered["prediction"].isin(allowed)]
        if "confidence" in filtered.columns:
            filtered = filtered[filtered["confidence"] >= min_conf]
        if selected_src != "All" and "source" in filtered.columns:
            filtered = filtered[filtered["source"] == selected_src]
    return filtered, ref_secs


# ─── DATA TABLE ──────────────────────────────────────────────────────────────
def render_table(df: pd.DataFrame):
    with st.expander("📋  Full Data Table"):
        cols = [c for c in ["timestamp","headline","source","prediction","confidence","url","explanation"] if c in df.columns]
        st.dataframe(df[cols].head(300), height=380, width="stretch")


# ─── MAIN ────────────────────────────────────────────────────────────────────
def main():
    render_masthead()

    # Scraping controls
    render_controls()

    st.markdown('<hr class="section-rule-thin">', unsafe_allow_html=True)

    df = load_results()
    filtered, ref_secs = render_sidebar(df)

    # Stats row
    st.markdown('<div class="section-label">Today\'s Summary</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    render_stats(filtered)

    st.markdown('<hr class="section-rule-thin">', unsafe_allow_html=True)

    # Charts
    render_charts(filtered)

    # Timeline
    st.markdown('<div class="section-label">Publication Timeline</div>', unsafe_allow_html=True)
    st.markdown('<hr class="section-rule">', unsafe_allow_html=True)
    render_timeline(filtered)

    st.markdown('<hr class="section-rule-thin">', unsafe_allow_html=True)

    # News feed
    render_feed(filtered, max_cards=50)

    st.markdown('<hr class="section-rule-thin">', unsafe_allow_html=True)

    # Raw table
    render_table(filtered)

    # Footer
    st.markdown("""
    <div class="footer">
        FakeWatch · BDA Internal Assessment &nbsp;·&nbsp;
        Real-Time Fake News Detection Pipeline &nbsp;·&nbsp;
        India Headlines
    </div>""", unsafe_allow_html=True)

    # Page auto-refresh
    if ref_secs and not st.session_state.scraping_active:
        time.sleep(ref_secs)
        st.rerun()


if __name__ == "__main__":
    main()
