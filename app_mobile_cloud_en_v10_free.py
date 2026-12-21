import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import datetime
import requests
import io
import time
import json
import plotly.express as px
from collections import Counter

# ==========================================
# 1. Page Configuration & Responsive Design (V11 Free Demo English - Mobile Charts & Sidebar Fix)
# ==========================================
st.set_page_config(
    page_title="AI Customer Sentiment Intelligence (V11 Free Demo) | Developed by Hicham KOSSAI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

def get_secret_safe(key_name, default_val=""):
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name])
        return default_val
    except Exception:
        return default_val

GUMROAD_PURCHASE_URL = get_secret_safe("GUMROAD_PURCHASE_URL", "https://gumroad.com")
GEMINI_API_KEY = get_secret_safe("GEMINI_API_KEY", "")
FREE_MAX_REVIEWS = 15

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.5-flash"
]

EXCLUDED_MODEL_KEYWORDS = ["tts", "audio", "image", "embedding", "aqa", "vision", "veo", "imagen"]

def discover_available_gemini_models(api_key: str):
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key.strip()},
            timeout=10
        )
        if r.status_code == 200:
            found = []
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods", [])
                name = m.get("name", "").replace("models/", "")
                low_name = name.lower()
                if (
                    "generateContent" in methods
                    and "flash" in low_name
                    and not any(bad in low_name for bad in EXCLUDED_MODEL_KEYWORDS)
                ):
                    found.append(name)
            if found:
                found.sort(key=lambda x: (0 if x in ["gemini-2.5-flash", "gemini-2.5-flash-lite"] else 1, x))
                return found
    except Exception:
        pass
    return GEMINI_MODELS

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stButton, .stTextInput, .stSelectbox {
    font-family: 'Inter', sans-serif !important;
}

.main .block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 100% !important;
}

/* Mobile Sidebar Collapse Fix: prevents vertical overlap line on smartphones */
section[data-testid="stSidebar"][aria-expanded="false"] {
    width: 0px !important;
    min-width: 0px !important;
    max-width: 0px !important;
    transform: translateX(-100%) !important;
    overflow: hidden !important;
    visibility: hidden !important;
}

section[data-testid="stSidebar"][aria-expanded="true"] {
    visibility: visible !important;
}

@media (max-width: 768px) {
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: 82vw !important;
        min-width: 260px !important;
        max-width: 320px !important;
    }
    .metric-value { font-size: 1.3rem !important; }
    .metric-card { padding: 12px 8px !important; }
}

.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    border-radius: 16px;
    padding: 20px;
    color: #ffffff;
    margin-bottom: 14px;
    box-shadow: 0 6px 20px rgba(30, 58, 138, 0.25);
}

.status-pill-ok {
    background-color: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #059669;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.88rem;
    font-weight: 700;
    margin-bottom: 8px;
}

.status-pill-demo {
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #d97706;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 0.88rem;
    font-weight: 700;
    margin-bottom: 8px;
}

.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border-radius: 14px;
    padding: 16px 12px;
    text-align: center;
    border: 1px solid #334155;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    margin-bottom: 10px;
}

.metric-title {
    color: #94a3b8;
    font-size: 0.88rem;
    font-weight: 600;
    margin-bottom: 6px;
}

.metric-value {
    color: #f8fafc;
    font-size: 1.55rem;
    font-weight: 800;
}

.metric-sub {
    font-size: 0.78rem;
    margin-top: 4px;
    font-weight: 600;
}

.insight-box-neg {
    background-color: rgba(239, 68, 68, 0.08);
    border-left: 4px solid #ef4444;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
}

.insight-box-pos {
    background-color: rgba(16, 185, 129, 0.08);
    border-left: 4px solid #10b981;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
}

.pro-lock-card {
    background: linear-gradient(135deg, rgba(29, 78, 216, 0.08) 0%, rgba(16, 185, 129, 0.08) 100%);
    border: 2px dashed #3b82f6;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin: 14px 0;
}

.kw-badge-pos {
    display: inline-block;
    background-color: rgba(16, 185, 129, 0.18);
    color: #10b981;
    border: 1px solid rgba(16, 185, 129, 0.4);
    padding: 4px 12px;
    border-radius: 20px;
    margin: 4px;
    font-size: 0.86rem;
    font-weight: 700;
}

.kw-badge-neg {
    display: inline-block;
    background-color: rgba(239, 68, 68, 0.18);
    color: #ef4444;
    border: 1px solid rgba(239, 68, 68, 0.4);
    padding: 4px 12px;
    border-radius: 20px;
    margin: 4px;
    font-size: 0.86rem;
    font-weight: 700;
}

.dev-badge {
    display: inline-block;
    background-color: rgba(56, 189, 248, 0.16);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.4);
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 700;
}

.chart-header-title {
    font-size: 1.05rem;
    font-weight: 800;
    margin-top: 8px;
    margin-bottom: 4px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Google Gemini AI Engine + Lexical Fallback Analyzer
# ==========================================
POS_LEXICON = {
    "great", "excellent", "amazing", "good", "fast", "love", "perfect", "awesome", "best", "nice",
    "super", "happy", "satisfied", "recommend", "fantastic", "wonderful", "smooth", "clean",
    "durable", "authentic", "original", "reliable", "worth", "brilliant", "impressed", "top"
}

NEG_LEXICON = {
    "bad", "poor", "slow", "late", "broken", "damaged", "worst", "fake", "terrible", "waste",
    "scam", "expensive", "overpriced", "weak", "missing", "different", "defective", "refund",
    "problem", "issue", "cheap", "annoying", "overheating", "torn", "useless", "disappointed"
}

def lexical_fallback_sentiment(text: str):
    clean = re.sub(r"[^\w\s]", " ", str(text).lower())
    words = clean.split()
    pos_hits = sum(1 for w in words if w in POS_LEXICON)
    neg_hits = sum(1 for w in words if w in NEG_LEXICON)

    if any(phrase in clean for phrase in ["not good", "do not recommend", "dont recommend", "waste of money", "never buy"]):
        neg_hits += 2

    if pos_hits > neg_hits:
        conf = min(94.0, 74.0 + pos_hits * 6.0)
        stars = 5.0 if pos_hits >= 2 else 4.5
        return "Positive", stars, round(conf, 1)
    elif neg_hits > pos_hits:
        conf = min(94.0, 74.0 + neg_hits * 6.0)
        stars = 1.0 if neg_hits >= 2 else 2.0
        return "Negative", stars, round(conf, 1)
    else:
        return "Neutral", 3.0, 70.0

def call_gemini_batch_chunk(texts_chunk):
    if not GEMINI_API_KEY:
        return None, "GEMINI_API_KEY is not configured."

    numbered_items = [{"id": i, "text": str(t)[:450]} for i, t in enumerate(texts_chunk)]
    prompt = (
        "You are an expert e-commerce customer sentiment analyst fluent in English, French, Spanish, and Arabic.\n"
        "Analyze the following customer reviews and return ONLY a valid JSON Array in the exact same order and count.\n"
        "For each item, return:\n"
        "- id: item index\n"
        '- sentiment: strictly one of: "Positive", "Neutral", or "Negative"\n'
        "- stars: float rating from 1.0 to 5.0\n"
        "- confidence: float percentage from 75.0 to 99.0\n\n"
        f"Reviews:\n{json.dumps(numbered_items, ensure_ascii=False)}"
    )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json"
        }
    }

    last_err = ""
    models_to_try = discover_available_gemini_models(GEMINI_API_KEY)
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY.strip()
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                raw_text = re.sub(r"^```json\s*|\s*```$", "", raw_text).strip()
                parsed_list = json.loads(raw_text)

                if isinstance(parsed_list, list) and len(parsed_list) == len(texts_chunk):
                    results = []
                    for item in parsed_list:
                        sent = str(item.get("sentiment", "Neutral")).strip()
                        if sent not in ["Positive", "Neutral", "Negative"]:
                            low_s = sent.lower()
                            if "pos" in low_s:
                                sent = "Positive"
                            elif "neg" in low_s:
                                sent = "Negative"
                            else:
                                sent = "Neutral"
                        try:
                            st_val = max(1.0, min(5.0, round(float(item.get("stars", 3.0)) * 2) / 2))
                        except Exception:
                            st_val = 5.0 if sent == "Positive" else (1.0 if sent == "Negative" else 3.0)
                        try:
                            cf_val = max(50.0, min(99.9, round(float(item.get("confidence", 90.0)), 1)))
                        except Exception:
                            cf_val = 90.0
                        results.append((sent, st_val, cf_val))
                    return results, None
            elif resp.status_code == 429:
                last_err = "Temporary rate limit reached (429)."
                time.sleep(2)
            else:
                last_err = f"Model notice {model_name}: {resp.status_code}"
        except Exception as e:
            last_err = str(e)
    return None, last_err

def analyze_reviews_batch(texts):
    results = []
    used_real_ai = False
    progress = st.progress(0, text="Analyzing customer reviews with AI...")

    gemini_res, _ = call_gemini_batch_chunk(texts)
    if gemini_res is not None:
        results.extend(gemini_res)
        used_real_ai = True
    else:
        for t in texts:
            results.append(lexical_fallback_sentiment(t))

    progress.progress(1.0, text="Analysis complete!")
    time.sleep(0.2)
    progress.empty()
    return results, used_real_ai

STOP_WORDS = {
    "the", "and", "is", "it", "to", "for", "of", "in", "this", "that", "was", "very",
    "with", "on", "my", "are", "but", "not", "have", "had", "they", "you", "from", "product",
    "item", "order", "store", "bought", "really", "just", "one", "all", "can", "out"
}

def extract_top_keywords(series: pd.Series, top_n: int = 8):
    words = []
    for text in series.dropna():
        cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
        tokens = [w for w in cleaned.split() if len(w) > 2 and w not in STOP_WORDS and not w.isdigit()]
        words.extend(tokens)
    return Counter(words).most_common(top_n)

# ==========================================
# 3. Sample Demo Dataset & Sample Excel Generator
# ==========================================
SAMPLE_DEMO_DATA = [
    ("Smart Watch Pro X1", "Excellent battery life lasts a full week and super fast shipping!"),
    ("Smart Watch Pro X1", "Amazing build quality for the price, highly recommended."),
    ("Smart Watch Pro X1", "Bright display and sleek design, very happy with my purchase."),
    ("Wireless Earbuds Ultra", "Weak sound quality and delivery took way too long."),
    ("Wireless Earbuds Ultra", "Poor build quality, definitely not worth the price."),
    ("Wireless Earbuds Ultra", "Left earbud stopped working after two days, terrible experience."),
    ("Waterproof Laptop Backpack", "Great and practical for travel and daily work, sturdy zippers."),
    ("Waterproof Laptop Backpack", "Very comfortable to carry and clean premium material."),
    ("Fast Charger 65W GaN", "Charges my phone insanely fast and never overheats, 100% authentic."),
    ("Fast Charger 65W GaN", "Works well as expected, though the outer packaging was plain."),
    ("Espresso Coffee Maker", "Masterpiece in the kitchen, rich crema every single morning."),
    ("Portable Blender Pro", "Arrived with a cracked lid and slow customer support response.")
]

def build_sample_excel_bytes():
    sample_df = pd.DataFrame(SAMPLE_DEMO_DATA, columns=["Product Name", "Review Text"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sample_df.to_excel(writer, index=False, sheet_name="Sample_Reviews")
    return buf.getvalue()

SAMPLE_EXCEL_BYTES = build_sample_excel_bytes()

# ==========================================
# 4. Collapsible Sidebar (Free Demo Info, Sample Excel & Upgrade CTA)
# ==========================================
with st.sidebar:
    st.markdown("### 🎁 Free Demo (V11)")
    st.info(f"This free trial lets you analyze up to **{FREE_MAX_REVIEWS} reviews** to experience our AI accuracy.")

    st.markdown("#### 📥 Sample Excel Template")
    st.caption("Download this ready-to-use Excel file and upload it in the «Upload Excel» tab to test:")
    st.download_button(
        label="📊 Download Sample Excel (.xlsx)",
        data=SAMPLE_EXCEL_BYTES,
        file_name="sample_customer_reviews.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.divider()
    st.markdown("**Full Version Features (PRO):**")
    st.markdown("""
    - ✅ Unlimited bulk analysis of thousands of reviews
    - ✅ Save & restore sessions in SQLite database
    - ✅ One-click Executive Action Plan PDF report
    - ✅ Full export to Excel, CSV, and JSON
    """)
    st.link_button("🚀 Upgrade to Full PRO Version", GUMROAD_PURCHASE_URL, type="primary", use_container_width=True)
    st.divider()
    st.markdown("**Developed by:** `Hicham KOSSAI`")

# ==========================================
# 5. Main Header & Live System Status Bar
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h2 style="margin:0 0 6px 0; color:#ffffff;">📊 AI Customer Sentiment Intelligence Platform</h2>
    <p style="margin:0 0 10px 0; color:#dbeafe; font-size:0.95rem;">
        Test the power of AI to understand customer reviews and uncover Star & Danger Zone products for free!
    </p>
    <span class="dev-badge">Developed by Hicham KOSSAI</span>
</div>
""", unsafe_allow_html=True)

st_col1, st_col2, st_col3 = st.columns(3)
with st_col1:
    if GEMINI_API_KEY:
        st.markdown("<div class='status-pill-ok'>✅ Google Gemini AI: Active for Trial</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='status-pill-ok'>✅ Smart Sentiment Engine: Ready to Test</div>", unsafe_allow_html=True)
with st_col2:
    st.markdown(f"<div class='status-pill-demo'>🎁 Free Demo Limit: Up to {FREE_MAX_REVIEWS} Reviews</div>", unsafe_allow_html=True)
with st_col3:
    st.link_button("🔓 Upgrade to Full Version (PRO)", GUMROAD_PURCHASE_URL, type="primary", use_container_width=True)

# ==========================================
# 6. Free Trial Tabs (Instant Sample / Upload / Manual)
# ==========================================
tab_sample, tab_upload, tab_manual = st.tabs([
    "⚡ Instant One-Click Sample Demo",
    f"📂 Upload Excel or CSV (First {FREE_MAX_REVIEWS} Reviews)",
    f"✍️ Manual Entry (Up to {FREE_MAX_REVIEWS} Reviews)"
])

with tab_sample:
    st.info("💡 Don't have a review file handy? Click the button below to analyze a real e-commerce sample dataset instantly:")
    if st.button("⚡ Run Instant Demo Analysis (12 Real Reviews)", type="primary", use_container_width=True):
        prods = [x[0] for x in SAMPLE_DEMO_DATA]
        txts = [x[1] for x in SAMPLE_DEMO_DATA]
        analyzed, used_ai = analyze_reviews_batch(txts)
        res_df = pd.DataFrame({
            "Product": prods,
            "Review Text": txts,
            "Sentiment": [x[0] for x in analyzed],
            "Rating (Stars)": [x[1] for x in analyzed],
            "Confidence %": [x[2] for x in analyzed]
        })
        st.session_state.demo_results_df = res_df
        st.session_state.was_truncated = False
        st.rerun()

with tab_upload:
    dl_col1, dl_col2 = st.columns([2, 1])
    with dl_col1:
        st.caption("💡 Upload your own Excel/CSV file, or download our sample Excel template to test:")
    with dl_col2:
        st.download_button(
            label="📥 Download Sample Excel",
            data=SAMPLE_EXCEL_BYTES,
            file_name="sample_customer_reviews.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key="dl_sample_main_tab_en"
        )

    uploaded_file = st.file_uploader(f"Upload reviews file (.xlsx or .csv) — analyzes first {FREE_MAX_REVIEWS} reviews for free:", type=["xlsx", "xls", "csv"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                try:
                    raw_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    raw_df = pd.read_csv(uploaded_file, encoding="latin1")
            else:
                raw_df = pd.read_excel(uploaded_file)

            raw_df = raw_df.dropna(how="all")
            total_in_file = len(raw_df)
            cols = list(raw_df.columns)

            review_guesses = ["review", "comment", "body", "text", "content", "feedback", "opinion"]
            product_guesses = ["product", "product_name", "item", "title", "sku", "name"]

            default_rev_idx = 0
            for i, c in enumerate(cols):
                if any(g in str(c).lower() for g in review_guesses):
                    default_rev_idx = i
                    break

            default_prod_idx = 0
            has_prod_col = False
            for i, c in enumerate(cols):
                if any(g in str(c).lower() for g in product_guesses):
                    default_prod_idx = i + 1
                    has_prod_col = True
                    break

            c_m1, c_m2 = st.columns(2)
            with c_m1:
                rev_col = st.selectbox("📝 Review Text Column:", cols, index=default_rev_idx)
            with c_m2:
                prod_options = ["(No Product Column — Storewide)"] + cols
                prod_col = st.selectbox("📦 Product Name Column:", prod_options, index=default_prod_idx if has_prod_col else 0)

            if total_in_file > FREE_MAX_REVIEWS:
                st.warning(f"📌 Your file contains **{total_in_file}** reviews. In the Free Demo, only the first **{FREE_MAX_REVIEWS}** reviews will be analyzed.")

            if st.button("🚀 Start Free Analysis Now", type="primary", use_container_width=True):
                limited_df = raw_df.head(FREE_MAX_REVIEWS)
                texts_to_analyze = limited_df[rev_col].fillna("").astype(str).tolist()
                if prod_col == "(No Product Column — Storewide)":
                    products_list = ["Store Product"] * len(texts_to_analyze)
                else:
                    products_list = limited_df[prod_col].fillna("Unspecified Product").astype(str).tolist()

                analyzed, _ = analyze_reviews_batch(texts_to_analyze)
                res_df = pd.DataFrame({
                    "Product": products_list,
                    "Review Text": texts_to_analyze,
                    "Sentiment": [x[0] for x in analyzed],
                    "Rating (Stars)": [x[1] for x in analyzed],
                    "Confidence %": [x[2] for x in analyzed]
                })
                res_df = res_df[res_df["Review Text"].str.strip() != ""].reset_index(drop=True)
                st.session_state.demo_results_df = res_df
                st.session_state.was_truncated = total_in_file > FREE_MAX_REVIEWS
                st.session_state.original_count = total_in_file
                st.rerun()
        except Exception as e:
            st.error(f"Error reading file: {e}")

with tab_manual:
    manual_prod = st.text_input("📦 Product Name:", value="Sample Product")
    manual_texts = st.text_area(
        f"✍️ Enter customer reviews (one per line — up to {FREE_MAX_REVIEWS} lines):",
        height=130,
        placeholder="Excellent product and super fast shipping!\nPoor quality and way too expensive.\nGreat customer service and smooth checkout."
    )
    if st.button("🔍 Analyze Manual Reviews for Free", type="primary", use_container_width=True):
        all_lines = [line.strip() for line in manual_texts.split("\n") if line.strip()]
        if all_lines:
            lines = all_lines[:FREE_MAX_REVIEWS]
            analyzed, _ = analyze_reviews_batch(lines)
            res_df = pd.DataFrame({
                "Product": [manual_prod.strip() or "Sample Product"] * len(lines),
                "Review Text": lines,
                "Sentiment": [x[0] for x in analyzed],
                "Rating (Stars)": [x[1] for x in analyzed],
                "Confidence %": [x[2] for x in analyzed]
            })
            st.session_state.demo_results_df = res_df
            st.session_state.was_truncated = len(all_lines) > FREE_MAX_REVIEWS
            st.session_state.original_count = len(all_lines)
            st.rerun()
        else:
            st.warning("Please enter at least one review.")

# ==========================================
# 7. Demo Results Dashboard + Upgrade Gate to Full PRO Version
# ==========================================
if "demo_results_df" in st.session_state and st.session_state.demo_results_df is not None and len(st.session_state.demo_results_df) > 0:
    df = st.session_state.demo_results_df.copy()
    st.divider()

    if st.session_state.get("was_truncated", False):
        orig_c = st.session_state.get("original_count", FREE_MAX_REVIEWS)
        st.warning(f"⚠️ Showing results for the first **{FREE_MAX_REVIEWS}** reviews out of **{orig_c}**. Upgrade to the Full PRO Version to analyze your entire dataset at once!")

    # KPI Metric Cards
    total_cnt = len(df)
    pos_cnt = int((df["Sentiment"] == "Positive").sum())
    neu_cnt = int((df["Sentiment"] == "Neutral").sum())
    neg_cnt = int((df["Sentiment"] == "Negative").sum())

    pos_pct = round((pos_cnt / total_cnt) * 100, 1) if total_cnt else 0
    neu_pct = round((neu_cnt / total_cnt) * 100, 1) if total_cnt else 0
    neg_pct = round((neg_cnt / total_cnt) * 100, 1) if total_cnt else 0
    avg_rating = round(float(df["Rating (Stars)"].mean()), 2) if total_cnt else 0.0

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Analyzed Reviews</div><div class='metric-value'>{total_cnt} / {FREE_MAX_REVIEWS}</div><div class='metric-sub' style='color:#38bdf8;'>Free Demo Limit</div></div>", unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Overall Rating</div><div class='metric-value'>⭐ {avg_rating} / 5</div><div class='metric-sub' style='color:#facc15;'>Average Stars</div></div>", unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Positive 😊</div><div class='metric-value' style='color:#10b981;'>{pos_cnt} ({pos_pct}%)</div><div class='metric-sub' style='color:#10b981;'>Satisfaction Rate</div></div>", unsafe_allow_html=True)
    with m4:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Neutral 😐</div><div class='metric-value' style='color:#f59e0b;'>{neu_cnt} ({neu_pct}%)</div><div class='metric-sub' style='color:#f59e0b;'>Balanced Feedback</div></div>", unsafe_allow_html=True)
    with m5:
        st.markdown(f"<div class='metric-card'><div class='metric-title'>Negative 😡</div><div class='metric-value' style='color:#ef4444;'>{neg_cnt} ({neg_pct}%)</div><div class='metric-sub' style='color:#ef4444;'>Needs Action</div></div>", unsafe_allow_html=True)

    # Praise & Complaint Drivers
    st.markdown("### 💡 AI Insights: Praise & Complaint Drivers")
    ins_c1, ins_c2 = st.columns(2)
    pos_kws = extract_top_keywords(df[df["Sentiment"] == "Positive"]["Review Text"], top_n=6)
    neg_kws = extract_top_keywords(df[df["Sentiment"] == "Negative"]["Review Text"], top_n=6)

    with ins_c1:
        badges_pos = "".join([f"<span class='kw-badge-pos'>{w} ({c})</span>" for w, c in pos_kws]) if pos_kws else "<span style='color:#94a3b8;'>Not enough positive keywords</span>"
        st.markdown(f"<div class='insight-box-pos'><div style='font-weight:700; color:#10b981; margin-bottom:8px;'>✅ Top Praise Keywords:</div><div>{badges_pos}</div></div>", unsafe_allow_html=True)
    with ins_c2:
        badges_neg = "".join([f"<span class='kw-badge-neg'>{w} ({c})</span>" for w, c in neg_kws]) if neg_kws else "<span style='color:#94a3b8;'>No complaints recorded 🎉</span>"
        st.markdown(f"<div class='insight-box-neg'><div style='font-weight:700; color:#ef4444; margin-bottom:8px;'>⚠️ Top Complaint Drivers:</div><div>{badges_neg}</div></div>", unsafe_allow_html=True)

    # ==========================================
    # 8. Enterprise Analytical Charts (1 + 2) - V11 Mobile Non-Overlapping Fix
    # ==========================================
    st.markdown("### 📈 Enterprise Analytical Charts")
    prod_agg = df.groupby("Product", as_index=False).agg(
        Avg_Rating=("Rating (Stars)", "mean"),
        Review_Count=("Rating (Stars)", "count")
    )
    prod_agg["Avg_Rating"] = prod_agg["Avg_Rating"].round(2)

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("<div class='chart-header-title'>1. Product Rating Comparison (Top & Bottom)</div>", unsafe_allow_html=True)
        sorted_prods = prod_agg.sort_values(by=["Avg_Rating", "Review_Count"], ascending=[True, True])
        sorted_prods["Status"] = np.where(sorted_prods["Avg_Rating"] >= 3.5, "Strong Performance (≥ 3.5 ⭐)", "Needs Improvement (< 3.5 ⭐)")

        fig_top_bottom = px.bar(
            sorted_prods,
            x="Avg_Rating",
            y="Product",
            orientation="h",
            color="Status",
            text="Avg_Rating",
            color_discrete_map={
                "Strong Performance (≥ 3.5 ⭐)": "#10B981",
                "Needs Improvement (< 3.5 ⭐)": "#EF4444"
            },
            range_x=[0, 5.5]
        )
        fig_top_bottom.update_traces(textposition="outside")
        fig_top_bottom.update_layout(
            font=dict(family="Inter"),
            title=None,
            margin=dict(t=42, b=115, l=10, r=10),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                title_text=""
            )
        )
        st.plotly_chart(fig_top_bottom, use_container_width=True, config={"displayModeBar": "hover"})

    with ch2:
        st.markdown("<div class='chart-header-title'>2. Strategic Scatter Quadrant Matrix</div>", unsafe_allow_html=True)
        med_reviews = float(prod_agg["Review_Count"].median()) if len(prod_agg) > 0 else 1.0
        def classify_quadrant(row):
            high_vol = row["Review_Count"] >= med_reviews
            high_sat = row["Avg_Rating"] >= 3.5
            if high_vol and high_sat:
                return "🌟 Star Products (High Volume & High Rating)"
            elif high_vol and not high_sat:
                return "🚨 Danger Zone (High Volume & Complaints)"
            elif not high_vol and high_sat:
                return "💎 Hidden Gems (High Rating & Low Volume)"
            else:
                return "⚠️ Weak / Stagnant Products"

        prod_agg["Strategic_Quadrant"] = prod_agg.apply(classify_quadrant, axis=1)
        fig_scatter = px.scatter(
            prod_agg,
            x="Review_Count",
            y="Avg_Rating",
            color="Strategic_Quadrant",
            size="Review_Count",
            hover_name="Product",
            color_discrete_map={
                "🌟 Star Products (High Volume & High Rating)": "#10B981",
                "🚨 Danger Zone (High Volume & Complaints)": "#EF4444",
                "💎 Hidden Gems (High Rating & Low Volume)": "#2563EB",
                "⚠️ Weak / Stagnant Products": "#F59E0B"
            },
            range_y=[0.5, 5.4]
        )
        fig_scatter.add_hline(y=3.5, line_dash="dash", line_color="#94a3b8")
        fig_scatter.add_vline(x=med_reviews, line_dash="dash", line_color="#94a3b8")
        fig_scatter.update_layout(
            font=dict(family="Inter"),
            title=None,
            margin=dict(t=42, b=145, l=10, r=10),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                title_text=""
            )
        )
        st.plotly_chart(fig_scatter, use_container_width=True, config={"displayModeBar": "hover"})

    # Preview Data Table
    st.markdown("### 📝 Analyzed Reviews Preview")
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Upgrade Gate Card
    st.markdown("""
    <div class="pro-lock-card">
        <h3 style="margin:0 0 8px 0;">🔒 Unlock Full Platform Capabilities (PRO Version)</h3>
        <p style="margin:0 0 12px 0; font-size:0.95rem;">
            Impressed by the AI accuracy? Upgrade now to unlock:<br>
            <strong>1. Unlimited Bulk Analysis</strong> of thousands of reviews •
            <strong>2. Executive Action Plan PDF</strong> ready for decision-making •
            <strong>3. SQLite Session History</strong> •
            <strong>4. Full Data Export</strong> to Excel, CSV, and JSON.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.link_button("🚀 Get Your Full License Key Now & Start Immediately", GUMROAD_PURCHASE_URL, type="primary", use_container_width=True)
