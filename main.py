import streamlit as st
import pickle
import numpy as np

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=Crimson+Text:ital,wght@0,400;0,600;1,400&display=swap');

/* ── Root & Background ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #0a0e1a !important;
}
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 20% 50%, rgba(16,42,80,0.6) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 20%, rgba(10,25,55,0.5) 0%, transparent 55%),
        linear-gradient(160deg, #0a0e1a 0%, #0d1929 50%, #080c18 100%) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { display: none; }

/* ── Animated ocean waves at bottom ── */
body::after {
    content: '';
    position: fixed;
    bottom: 0; left: 0; right: 0;
    height: 120px;
    background: linear-gradient(transparent, rgba(10,30,70,0.4));
    pointer-events: none;
    z-index: 0;
}

/* ── Main container ── */
.main-wrapper {
    max-width: 680px;
    margin: 0 auto;
    padding: 0 1rem;
}

/* ── Hero Header ── */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.ship-icon {
    font-size: 4rem;
    display: block;
    margin-bottom: 0.5rem;
    filter: drop-shadow(0 0 20px rgba(100,160,255,0.5));
    animation: float 3s ease-in-out infinite;
}
@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-8px); }
}
.hero h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.8rem !important;
    font-weight: 900 !important;
    color: #e8d9b0 !important;
    letter-spacing: -0.5px;
    line-height: 1.1;
    margin: 0.3rem 0 !important;
    text-shadow: 0 0 40px rgba(232,217,176,0.3);
}
.hero-sub {
    font-family: 'Crimson Text', serif;
    font-style: italic;
    color: #7a9abf;
    font-size: 1.1rem;
    margin-top: 0.4rem;
}
.divider {
    width: 80px;
    height: 2px;
    background: linear-gradient(90deg, transparent, #c4a35a, transparent);
    margin: 1.5rem auto;
}

/* ── Section Labels ── */
.section-label {
    font-family: 'Playfair Display', serif;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #c4a35a;
    margin-bottom: 1rem;
    margin-top: 2rem;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(196,163,90,0.4), transparent);
}

/* ── Cards ── */
.card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(196,163,90,0.15);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
    transition: border-color 0.3s ease;
}
.card:hover {
    border-color: rgba(196,163,90,0.35);
}

/* ── Streamlit widget overrides ── */
label, .stRadio label, [data-testid="stWidgetLabel"] {
    font-family: 'Crimson Text', serif !important;
    font-size: 1.05rem !important;
    color: #a8c0d8 !important;
}
.stNumberInput input, .stSelectbox select {
    background: rgba(10,20,40,0.8) !important;
    border: 1px solid rgba(196,163,90,0.2) !important;
    border-radius: 8px !important;
    color: #e8d9b0 !important;
    font-family: 'Crimson Text', serif !important;
    font-size: 1.05rem !important;
}
.stNumberInput input:focus {
    border-color: rgba(196,163,90,0.6) !important;
    box-shadow: 0 0 15px rgba(196,163,90,0.1) !important;
}
.stRadio [data-testid="stMarkdownContainer"] p {
    color: #c8d8e8 !important;
    font-family: 'Crimson Text', serif !important;
    font-size: 1rem !important;
}

/* ── Predict Button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #c4a35a 0%, #a07830 100%) !important;
    color: #0a0e1a !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.85rem 2rem !important;
    font-family: 'Playfair Display', serif !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    margin-top: 1rem !important;
    text-transform: uppercase !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(196,163,90,0.35) !important;
}

/* ── Result Cards ── */
.result-survived {
    background: linear-gradient(135deg, rgba(20,80,50,0.4), rgba(10,50,30,0.3));
    border: 1px solid rgba(50,200,100,0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: fadeInUp 0.5s ease;
}
.result-died {
    background: linear-gradient(135deg, rgba(80,15,15,0.4), rgba(50,10,10,0.3));
    border: 1px solid rgba(200,50,50,0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    animation: fadeInUp 0.5s ease;
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
.result-title {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 900;
    margin-bottom: 0.5rem;
}
.result-desc {
    font-family: 'Crimson Text', serif;
    font-style: italic;
    font-size: 1.1rem;
    opacity: 0.8;
}

/* ── Passenger Summary ── */
.summary-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 1rem 0;
}
.summary-item {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(196,163,90,0.1);
    border-radius: 8px;
    padding: 0.8rem;
    text-align: center;
}
.summary-val {
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    color: #e8d9b0;
    font-weight: 700;
}
.summary-key {
    font-family: 'Crimson Text', serif;
    font-size: 0.8rem;
    color: #7a9abf;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 2px;
}

/* ── Fact card ── */
.fact-box {
    background: rgba(196,163,90,0.05);
    border-left: 3px solid #c4a35a;
    border-radius: 0 8px 8px 0;
    padding: 1rem 1.2rem;
    margin: 1.5rem 0;
    font-family: 'Crimson Text', serif;
    font-style: italic;
    color: #a8c0d8;
    font-size: 1rem;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 2rem 0;
    font-family: 'Crimson Text', serif;
    color: rgba(120,150,180,0.4);
    font-size: 0.85rem;
    border-top: 1px solid rgba(196,163,90,0.08);
    margin-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

# ─── Hero Section ────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <span class="ship-icon">🚢</span>
    <h1>Titanic Survival<br>Predictor</h1>
    <p class="hero-sub">April 15, 1912 — Would you have survived?</p>
    <div class="divider"></div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="fact-box">
    "She sank with 1,517 souls aboard. Only 710 survived. 
    Your class, age, and gender were more than just statistics — they were destiny."
</div>
""", unsafe_allow_html=True)

# ─── Input Form ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">🎫 Passenger Details</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger Class 🎩", 
        options=[1, 2, 3], 
        format_func=lambda x: {1: "1st Class — Luxury", 2: "2nd Class — Comfort", 3: "3rd Class — Economy"}[x]
    )
with col2:
    gender = st.selectbox("Gender", ["male", "female"],
        format_func=lambda x: "👨 Male" if x == "male" else "👩 Female"
    )

col3, col4 = st.columns(2)
with col3:
    age = st.number_input("Age (years) 🎂", min_value=0, max_value=100, value=28)
with col4:
    fare = st.number_input("Ticket Fare (£) 🎟️", min_value=0, max_value=500, value=32)

st.markdown('<div class="section-label">👨‍👩‍👧 Family Aboard</div>', unsafe_allow_html=True)

col5, col6 = st.columns(2)
with col5:
    sibsp = st.number_input("Siblings / Spouse 💍", min_value=0, max_value=10, value=0,
        help="Number of siblings or spouses aboard")
with col6:
    parch = st.number_input("Parents / Children 👶", min_value=0, max_value=6, value=0,
        help="Number of parents or children aboard")

st.markdown('<div class="section-label">⚓ Boarding Station</div>', unsafe_allow_html=True)

embarked = st.radio("Port of Embarkation", ["S", "C", "Q"],
    format_func=lambda x: {
        "S": "🇬🇧 Southampton (England)", 
        "C": "🇫🇷 Cherbourg (France)", 
        "Q": "🇮🇪 Queenstown (Ireland)"
    }[x],
    horizontal=True
)

# ─── Passenger Summary ───────────────────────────────────────────────────────
family_size = sibsp + parch
travel_status = "Solo" if family_size == 0 else f"Group of {family_size + 1}"
fare_tier = "Budget" if fare < 15 else "Standard" if fare < 50 else "Premium"

st.markdown(f"""
<div class="summary-grid">
    <div class="summary-item">
        <div class="summary-val">{age}</div>
        <div class="summary-key">Age</div>
    </div>
    <div class="summary-item">
        <div class="summary-val">{travel_status}</div>
        <div class="summary-key">Travel</div>
    </div>
    <div class="summary-item">
        <div class="summary-val">{fare_tier}</div>
        <div class="summary-key">Fare Tier</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Prediction ──────────────────────────────────────────────────────────────
user_input = [[pclass, gender, age, sibsp, parch, fare, embarked]]

if st.button("⚓ Predict My Fate"):
    try:
        with open("pipe.pkl", "rb") as f:
            pipe = pickle.load(f)

        res = pipe.predict(user_input)

        if res[0] == 1:
            st.balloons()
            st.markdown("""
            <div class="result-survived">
                <div class="result-title" style="color:#4ade80;">✦ You Survived ✦</div>
                <div class="result-desc" style="color:#86efac;">
                    Against the odds, you made it onto a lifeboat.<br>
                    You lived to tell the tale of that fateful night.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-died">
                <div class="result-title" style="color:#f87171;">✦ Lost at Sea ✦</div>
                <div class="result-desc" style="color:#fca5a5;">
                    The icy waters of the North Atlantic claimed you.<br>
                    <em>"Tapak Gaya"</em> — you became part of history.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Survival probability if model supports it
        try:
            proba = pipe.predict_proba(user_input)[0]
            survive_pct = int(proba[1] * 100)
            died_pct = 100 - survive_pct

            st.markdown('<div class="section-label">📊 Survival Probability</div>', unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("🟢 Survival Chance", f"{survive_pct}%")
            with col_b:
                st.metric("🔴 Death Chance", f"{died_pct}%")
            st.progress(survive_pct / 100)
        except:
            pass  # model doesn't support predict_proba

    except FileNotFoundError:
        st.warning("⚠️ `pipe.pkl` not found. Place your trained model file in the same directory.")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# ─── Historical Context ──────────────────────────────────────────────────────
with st.expander("📜 Historical Survival Statistics"):
    st.markdown("""
    | Group | Survival Rate |
    |---|---|
    | 1st Class Passengers | ~63% |
    | 2nd Class Passengers | ~47% |
    | 3rd Class Passengers | ~24% |
    | Women & Children | ~75% |
    | Men | ~19% |
    | Crew | ~24% |
    """)
    st.caption("Source: British Board of Trade inquiry, 1912")

with st.expander("ℹ️ About This Model"):
    st.markdown("""
    This predictor uses a **machine learning pipeline** trained on the famous 
    Titanic dataset from Kaggle. Features used:
    - **Pclass** — Socioeconomic status (proxy)
    - **Sex** — Gender of passenger  
    - **Age** — Age in years
    - **SibSp** — Siblings/spouse aboard
    - **Parch** — Parents/children aboard
    - **Fare** — Ticket price paid
    - **Embarked** — Port of embarkation
    """)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🚢 RMS Titanic · April 14–15, 1912 · North Atlantic Ocean<br>
    Built with Streamlit · ML Prediction App
</div>
""", unsafe_allow_html=True)
