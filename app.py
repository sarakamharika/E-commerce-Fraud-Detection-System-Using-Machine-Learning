import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
import hashlib
import uuid
from datetime import datetime, time as dt_time
from geopy.distance import geodesic

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="FraudGuard - Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

USERS_FILE = "users.json"
MODEL_PATH = "notebooks/models/fraud_model_ieee.pkl"
XGBOOST_PATH = "notebooks/models/fraud_model_xgboost.pkl"
STACKING_PATH = "notebooks/models/fraud_model_stacking.pkl"
FEATURES_PATH = "notebooks/models/feature_columns.txt"
PLOTS_PATH = "notebooks/fraud_detection_plots"

# ---------------- LOCATION DATA (Indian cities + Major world cities) ----------------
LOCATIONS = [
    # Indian Cities
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata",
    "Pune", "Ahmedabad", "Jaipur", "Surat", "Lucknow", "Kanpur",
    "Nagpur", "Indore", "Thane", "Bhopal", "Visakhapatnam", "Pimpri-Chinchwad",
    "Patna", "Vadodara", "Ghaziabad", "Ludhiana", "Agra", "Nashik",
    "Faridabad", "Meerut", "Rajkot", "Varanasi", "Srinagar", "Aurangabad",
    "Dhanbad", "Amritsar", "Allahabad", "Ranchi", "Howrah", "Coimbatore",
    "Jabalpur", "Gwalior", "Vijayawada", "Jodhpur", "Madurai", "Raipur",
    "Kota", "Chandigarh", "Guwahati", "Solapur", "Hubli", "Tiruchirappalli",
    # Major Cities - Other Countries
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix", "Philadelphia",
    "San Antonio", "San Diego", "Dallas", "San Jose", "London", "Paris",
    "Tokyo", "Sydney", "Dubai", "Singapore", "Toronto", "Berlin", "Madrid",
    "Rome", "Hong Kong", "Shanghai", "Beijing", "Seoul", "Bangkok",
    "Kuala Lumpur", "Istanbul", "Moscow", "São Paulo", "Mexico City",
    "Amsterdam", "Frankfurt", "Toronto", "Vancouver", "Melbourne",
]
LOCATIONS = sorted(set(LOCATIONS))

# ---------------- STYLES (Navy Blue Theme) ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

* {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background: 
        radial-gradient(ellipse 120% 100% at 50% -10%, rgba(25, 65, 120, 0.4), transparent 45%),
        radial-gradient(ellipse 80% 50% at 90% 30%, rgba(46, 204, 113, 0.08), transparent 35%),
        radial-gradient(ellipse 70% 50% at 10% 70%, rgba(80, 140, 220, 0.1), transparent 35%),
        linear-gradient(160deg, #0e2b55 0%, #0A1F44 30%, #11345e 55%, #0A1F44 80%, #071a3a 100%) !important;
    background-attachment: fixed !important;
}

.main .block-container {
    padding: 1.5rem 2rem !important;
    max-width: 1200px !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Hero Section - high contrast for visibility */
.hero-section {
    background: linear-gradient(135deg, #1a3a6e 0%, #102A56 100%);
    padding: 50px 40px;
    border-radius: 24px;
    text-align: center;
    margin: 30px 0;
    border: 2px solid rgba(46, 204, 113, 0.4);
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
}

.hero-icon {
    font-size: 100px;
    margin-bottom: 15px;
}

.hero-title {
    color: #FFFFFF !important;
    font-size: 42px !important;
    font-weight: 800 !important;
    margin: 15px 0 10px 0 !important;
    text-shadow: 0 2px 4px rgba(0,0,0,0.3);
}

.hero-subtitle {
    color: #FFFFFF !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    margin-bottom: 8px !important;
}

.hero-description {
    color: #E8EDF5 !important;
    font-size: 16px !important;
    line-height: 1.6 !important;
    max-width: 450px;
    margin: 0 auto 25px auto !important;
}

/* Welcome Card */
.welcome-card {
    background: linear-gradient(135deg, #102A56 0%, #0A1F44 100%);
    padding: 30px 25px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
    border: 1px solid rgba(46, 204, 113, 0.15);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2);
}

.welcome-card h1 {
    color: #FFFFFF !important;
    font-size: 26px;
    font-weight: 700;
    margin-bottom: 6px;
}

.welcome-card p {
    color: #FFFFFF !important;
    font-size: 14px;
    font-weight: 400;
    line-height: 1.5;
}

/* Auth Card */
.auth-card {
    background: #102A56;
    padding: 30px 25px;
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    margin: 15px 0;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2);
}

.auth-header {
    text-align: center;
    margin-bottom: 20px;
}

.auth-header h2 {
    color: #FFFFFF;
    font-size: 24px;
    font-weight: 600;
    margin-bottom: 5px;
}

.auth-header p {
    color: #FFFFFF !important;
    font-size: 13px;
    margin: 0;
}

/* Input Fields */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div,
.stTimeInput > div > div {
    border-radius: 10px;
    border: 2px solid rgba(255, 255, 255, 0.2);
    background-color: #0A1F44 !important;
    color: #FFFFFF !important;
}

.stTextInput input::placeholder,
.stNumberInput input::placeholder,
input::placeholder {
    color: rgba(255, 255, 255, 0.75) !important;
    opacity: 1;
}
input::-webkit-input-placeholder {
    color: rgba(255, 255, 255, 0.75) !important;
}
input::-moz-placeholder {
    color: rgba(255, 255, 255, 0.75) !important;
}

.stTextInput label, .stNumberInput label, .stSelectbox label, .stTimeInput label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #2ECC71 0%, #27AE60 100%) !important;
    color: white !important;
    border-radius: 10px;
    height: 48px;
    font-size: 15px;
    font-weight: 600;
    border: none !important;
    width: 100%;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(46, 204, 113, 0.3);
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(46, 204, 113, 0.4);
}

.secondary-btn button {
    background: transparent !important;
    color: #2ECC71 !important;
    border: 2px solid #2ECC71 !important;
}

.secondary-btn button:hover {
    background: rgba(46, 204, 113, 0.1) !important;
}

.text-btn button {
    background: transparent !important;
    color: #2ECC71 !important;
    border: none !important;
    text-decoration: underline;
    height: auto !important;
    padding: 5px 10px !important;
}

/* Dashboard Cards */
.dashboard-card {
    background: #102A56;
    padding: 25px 20px;
    border-radius: 18px;
    margin: 15px 0;
    border: 1px solid rgba(255, 255, 255, 0.06);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2);
    transition: all 0.3s ease;
}

.dashboard-card:hover {
    border-color: rgba(46, 204, 113, 0.2);
}

.dashboard-card h3 {
    color: #FFFFFF;
    font-size: 18px;
    font-weight: 600;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.dashboard-card p {
    color: #FFFFFF !important;
    font-size: 14px;
    margin: 0;
}

/* Feature Items with Icons */
.feature-item {
    background: rgba(10, 31, 68, 0.6);
    padding: 16px 20px;
    border-radius: 12px;
    margin: 10px 0;
    display: flex;
    align-items: center;
    gap: 12px;
    border-left: 4px solid #2ECC71;
}

.feature-item p {
    margin: 0;
    color: #FFFFFF !important;
    font-size: 14px;
}

/* User Header */
.user-header {
    background: #102A56;
    padding: 20px 25px;
    border-radius: 16px;
    margin-bottom: 20px;
    border: 1px solid rgba(255, 255, 255, 0.06);
}

.user-header h3 {
    color: #FFFFFF;
    font-size: 20px;
    font-weight: 600;
    margin: 0;
}

.user-header p {
    color: #DCE3F0;
    font-size: 13px;
    margin: 5px 0 0 0;
}

/* Transaction Card */
.transaction-card {
    background: #102A56;
    padding: 25px 20px;
    border-radius: 18px;
    margin: 15px 0;
    border: 1px solid rgba(255, 255, 255, 0.06);
}

.transaction-card h3,
.transaction-card label,
.transaction-card p,
.main h3,
[data-testid="stMarkdown"] h3 {
    color: #FFFFFF !important;
}
.transaction-card h3 {
    font-size: 19px;
    font-weight: 600;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Result Cards */
.result-safe {
    background: linear-gradient(135deg, rgba(46, 204, 113, 0.2) 0%, rgba(39, 174, 96, 0.2) 100%);
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin: 15px 0;
    border: 2px solid #2ECC71;
}

.result-safe h2 {
    color: #2ECC71;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 6px;
}

.result-safe p {
    color: #FFFFFF !important;
    font-size: 14px;
}

.result-fraud {
    background: linear-gradient(135deg, rgba(231, 76, 60, 0.2) 0%, rgba(192, 57, 43, 0.2) 100%);
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin: 15px 0;
    border: 2px solid #E74C3C;
}

.result-fraud h2 {
    color: #E74C3C;
    font-size: 22px;
    font-weight: 700;
    margin-bottom: 6px;
}

.result-fraud p {
    color: #FFFFFF !important;
    font-size: 14px;
}

/* Fraud Risk Score - Prominent Display */
.fraud-risk-score {
    background: linear-gradient(135deg, #102A56 0%, #0A1F44 100%);
    padding: 40px;
    border-radius: 24px;
    text-align: center;
    margin: 0 0 30px 0;
    border: 2px solid;
}

.fraud-risk-score.safe {
    border-color: #2ECC71;
    box-shadow: 0 0 30px rgba(46, 204, 113, 0.2);
}

.fraud-risk-score.fraud {
    border-color: #E74C3C;
    box-shadow: 0 0 30px rgba(231, 76, 60, 0.2);
}

.fraud-risk-score .score-label {
    color: #DCE3F0;
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 10px;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.fraud-risk-score .score-value {
    font-size: 72px;
    font-weight: 800;
    line-height: 1;
}

.fraud-risk-score.safe .score-value {
    color: #2ECC71;
}

.fraud-risk-score.fraud .score-value {
    color: #E74C3C;
}

.fraud-risk-score .score-status {
    font-size: 18px;
    font-weight: 600;
    margin-top: 10px;
}

/* Summary Card */
.summary-card {
    background: #102A56;
    padding: 24px;
    border-radius: 14px;
    margin: 15px 0;
    border: 1px solid rgba(255, 255, 255, 0.15);
}

.summary-card h4 {
    color: #FFFFFF !important;
}

.summary-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.15);
    gap: 16px;
}

.summary-item:last-child { border-bottom: none; }

.summary-label { color: #FFFFFF !important; font-size: 14px; font-weight: 600; }
.summary-value { color: #DCE3F0 !important; font-size: 14px; font-weight: 600; background: rgba(255,255,255,0.08); padding: 4px 10px; border-radius: 6px; }

/* Info Box */
.info-box {
    background: rgba(46, 204, 113, 0.15);
    border-left: 4px solid #2ECC71;
    padding: 14px;
    border-radius: 8px;
    margin: 12px 0;
}

.info-box p {
    color: #FFFFFF !important;
    font-size: 14px;
    margin: 0;
    line-height: 1.6;
}

/* Warning Box */
.warning-box {
    background: rgba(231, 76, 60, 0.15);
    border-left: 4px solid #E74C3C;
    padding: 14px;
    border-radius: 8px;
    margin: 12px 0;
}

.warning-box p {
    color: #FFFFFF !important;
    font-size: 14px;
    margin: 0;
    line-height: 1.6;
}

/* Dashboard Section Icons */
.section-icon {
    font-size: 32px;
    width: 50px;
    height: 50px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(46, 204, 113, 0.15);
    border-radius: 12px;
}

.stCheckbox label { color: #FFFFFF !important; font-weight: 600 !important; }
.stCheckbox span { color: #FFFFFF !important; }
.stCheckbox label span { color: #FFFFFF !important; }
.stCheckbox label div { color: #FFFFFF !important; }
.stCheckbox label p { color: #FFFFFF !important; }
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label span,
[data-testid="stCheckbox"] label div,
[data-testid="stCheckbox"] label p { color: #FFFFFF !important; }
.block-container h3, .block-container h1, .block-container h2 { color: #FFFFFF !important; }
.stAlert { border-radius: 10px; border: none; }
</style>
""", unsafe_allow_html=True)

# ---------------- HELPERS ----------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w") as f:
            json.dump({}, f)
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)

def get_current_date():
    return datetime.now().strftime("%B %d, %Y")

def calculate_distance(loc1, loc2):
    """Calculate distance between two locations in km using approximate coordinates."""
    location_coords = {
        # Indian cities
        "mumbai": (19.0760, 72.8777), "delhi": (28.7041, 77.1025),
        "bangalore": (12.9716, 77.5946), "hyderabad": (17.3850, 78.4867),
        "chennai": (13.0827, 80.2707), "kolkata": (22.5726, 88.3639),
        "pune": (18.5204, 73.8567), "ahmedabad": (23.0225, 72.5714),
        "jaipur": (26.9124, 75.7873), "surat": (21.1702, 72.8311),
        "lucknow": (26.8467, 80.9462), "kanpur": (26.4499, 80.3319),
        "nagpur": (21.1458, 79.0882), "indore": (22.7196, 75.8577),
        "thane": (19.2183, 72.9781), "bhopal": (23.2599, 77.4126),
        "visakhapatnam": (17.6868, 83.2185), "patna": (25.5941, 85.1376),
        "vadodara": (22.3072, 73.1812), "ghaziabad": (28.6692, 77.4538),
        "ludhiana": (30.9010, 75.8573), "agra": (27.1767, 78.0081),
        "nashik": (19.9975, 73.7898), "faridabad": (28.4089, 77.3178),
        "meerut": (28.9845, 77.7064), "rajkot": (22.3039, 70.8022),
        "varanasi": (25.3176, 82.9739), "srinagar": (34.0837, 74.7973),
        "aurangabad": (19.8762, 75.3433), "amritsar": (31.6340, 74.8723),
        "coimbatore": (11.0168, 76.9558), "jabalpur": (23.1815, 79.9864),
        "gwalior": (26.2183, 78.1828), "vijayawada": (16.5062, 80.6480),
        "jodhpur": (26.2389, 73.0243), "madurai": (9.9252, 78.1198),
        "raipur": (21.2514, 81.6296), "kota": (25.2138, 75.8648),
        "chandigarh": (30.7333, 76.7794), "guwahati": (26.1445, 91.7362),
        # Major world cities
        "new york": (40.7128, -74.0060), "los angeles": (34.0522, -118.2437),
        "chicago": (41.8781, -87.6298), "houston": (29.7604, -95.3698),
        "phoenix": (33.4484, -112.0740), "philadelphia": (39.9526, -75.1652),
        "san antonio": (29.4241, -98.4936), "san diego": (32.7157, -117.1611),
        "dallas": (32.7767, -96.7970), "san jose": (37.3382, -121.8863),
        "london": (51.5074, -0.1278), "paris": (48.8566, 2.3522),
        "tokyo": (35.6762, 139.6503), "sydney": (-33.8688, 151.2093),
        "dubai": (25.2048, 55.2708), "singapore": (1.3521, 103.8198),
        "toronto": (43.6532, -79.3832), "berlin": (52.5200, 13.4050),
        "madrid": (40.4168, -3.7038), "rome": (41.9028, 12.4964),
        "hong kong": (22.3193, 114.1694), "shanghai": (31.2304, 121.4737),
        "beijing": (39.9042, 116.4074), "seoul": (37.5665, 126.9780),
        "bangkok": (13.7563, 100.5018), "kuala lumpur": (3.1390, 101.6869),
        "istanbul": (41.0082, 28.9784), "moscow": (55.7558, 37.6173),
        "mexico city": (19.4326, -99.1332), "amsterdam": (52.3676, 4.9041),
        "frankfurt": (50.1109, 8.6821), "vancouver": (49.2827, -123.1207),
        "melbourne": (-37.8136, 144.9631),
    }
    loc1_clean = loc1.lower().strip()
    loc2_clean = loc2.lower().strip()
    loc1_coords = location_coords.get(loc1_clean)
    loc2_coords = location_coords.get(loc2_clean)
    if loc1_coords and loc2_coords:
        return geodesic(loc1_coords, loc2_coords).km
    return 0

def enhanced_fraud_detection(amount, time_seconds, current_loc, last_loc, transaction_type, models, feature_columns):
    fraud_score = 0
    fraud_reasons = []
    distance = 0
    if current_loc and last_loc:
        distance = calculate_distance(current_loc, last_loc)
        if distance > 1000:
            fraud_score += 40
            fraud_reasons.append(f"Suspicious location jump ({distance:.0f} km)")
        elif distance > 500:
            fraud_score += 20
            fraud_reasons.append(f"Moderate location jump ({distance:.0f} km)")
    if amount > 50000:
        fraud_score += 45
        fraud_reasons.append(f"Extremely high transaction amount (${amount:,.2f})")
    elif amount > 10000:
        fraud_score += 35
        fraud_reasons.append(f"Very high transaction amount (${amount:,.2f})")
    elif amount > 5000:
        fraud_score += 25
        fraud_reasons.append(f"High transaction amount (${amount:,.2f})")
    elif amount > 1000:
        fraud_score += 15
        fraud_reasons.append(f"Elevated transaction amount (${amount:,.2f})")
    hour = time_seconds // 3600
    if 1 <= hour <= 5:
        fraud_score += 20
        fraud_reasons.append(f"Unusual transaction time ({hour:02d}:00 - Late night)")
        if amount > 5000:
            fraud_score += 15
            fraud_reasons.append("High-value transaction during unusual hours")
    if 0 <= hour <= 3:
        fraud_score += 10
        fraud_reasons.append("Transaction during peak fraud hours (midnight-3AM)")
    international_keywords = ["india", "china", "russia", "nigeria", "pakistan", "mumbai", "delhi", "beijing", "moscow"]
    if current_loc and any(keyword in current_loc.lower() for keyword in international_keywords):
        if amount > 1000:
            fraud_score += 20
            fraud_reasons.append("International location with significant amount")
        if amount > 10000:
            fraud_score += 15
            fraud_reasons.append("High-value international transaction")
    if transaction_type == "Debit" and amount > 5000:
        fraud_score += 10
        fraud_reasons.append("Large debit transaction (higher fraud risk)")
    try:
        if models and feature_columns:
            features_dict = {}
            for feat in feature_columns:
                if 'Amount' in feat and feat != 'AmountCategory':
                    features_dict[feat] = amount
                elif feat == 'LogAmount':
                    features_dict[feat] = np.log1p(amount)
                elif 'Hour' in feat:
                    features_dict[feat] = hour
                elif feat == 'IsNightTime':
                    features_dict[feat] = 1 if (hour >= 22 or hour <= 6) else 0
                elif feat == 'IsLateNight':
                    features_dict[feat] = 1 if (1 <= hour <= 5) else 0
                elif feat == 'IsPeakFraudHour':
                    features_dict[feat] = 1 if (0 <= hour <= 3) else 0
                elif feat == 'IsHighAmount':
                    features_dict[feat] = 1 if amount > 1000 else 0
                elif feat == 'IsVeryHighAmount':
                    features_dict[feat] = 1 if amount > 5000 else 0
                elif feat == 'IsExtremeAmount':
                    features_dict[feat] = 1 if amount > 10000 else 0
                elif feat == 'C4':
                    features_dict[feat] = 2 if distance > 1000 else (1 if distance > 500 else 0)
                elif feat == 'C2':
                    features_dict[feat] = min(int(amount / 200), 8)
                elif feat == 'C1':
                    features_dict[feat] = min(int(amount / 100), 10)
                else:
                    features_dict[feat] = 0
            df = pd.DataFrame([features_dict])[feature_columns]
            # Use both XGBoost and Stacking models - combine their predictions
            probas = []
            for name, model in models:
                pred = model.predict(df)[0]
                proba = model.predict_proba(df)[0][1] * 100
                probas.append(proba)
                if pred == 1:
                    fraud_reasons.append(f"{name} flagged as suspicious ({proba:.1f}%)")
            if probas:
                ml_probability = sum(probas) / len(probas)
                if any(p > 50 for p in probas):
                    fraud_score += 15
                elif ml_probability > 40 and not fraud_reasons:
                    fraud_score += 10
                    fraud_reasons.append(f"ML ensemble risk ({ml_probability:.1f}% avg)")
    except Exception as e:
        print(f"ML prediction error: {e}")
    fraud_score = min(100, fraud_score)
    is_fraud = fraud_score > 50
    return is_fraud, fraud_score, fraud_reasons, distance

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_model():
    """Load XGBoost and Stacking models for dual-model detection. Fallback to single model if needed."""
    models = []
    try:
        if os.path.exists(XGBOOST_PATH):
            models.append(("XGBoost", joblib.load(XGBOOST_PATH)))
        if os.path.exists(STACKING_PATH):
            models.append(("Stacking", joblib.load(STACKING_PATH)))
        if not models and os.path.exists(MODEL_PATH):
            models.append(("Legacy", joblib.load(MODEL_PATH)))
        with open(FEATURES_PATH, 'r') as f:
            features = [line.strip() for line in f.readlines()]
        return models, features
    except (FileNotFoundError, Exception):
        return [], None

# ---------------- SESSION STATE ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "page" not in st.session_state:
    st.session_state.page = "get_started"
if "current_view" not in st.session_state:
    st.session_state.current_view = "dashboard"
if "fraud_result" not in st.session_state:
    st.session_state.fraud_result = None

# ---------------- GET STARTED PAGE ----------------
def get_started_page():
    st.markdown("""
    <div class='hero-section'>
        <div class='hero-icon'>🛡️</div>
        <h1 class='hero-title'>FraudGuard</h1>
        <p class='hero-subtitle'>AI-Powered Transaction Security</p>
        <p class='hero-description'>Protect your transactions with XGBoost and Stacking Classifier powered fraud detection. Real-time analysis, location tracking, and intelligent risk scoring.</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Get Started", key="get_started_btn"):
        st.session_state.page = "login"
        st.rerun()

# ---------------- LOGIN PAGE ----------------
def login_page():
    st.markdown("""
    <div class='welcome-card'>
        <h1>🛡️ FraudGuard</h1>
        <p>Secure your transactions with intelligent fraud detection</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
    st.markdown("<div class='auth-header'><h2>Login</h2></div>", unsafe_allow_html=True)
    nav_col1, nav_col2 = st.columns([2, 1])
    with nav_col1:
        st.markdown("<p style='color:#FFFFFF; margin:0 0 15px 0;'>Don't have an account?</p>", unsafe_allow_html=True)
    with nav_col2:
        if st.button("Sign up", key="goto_signup_header"):
            st.session_state.page = "signup"
            st.rerun()
    email = st.text_input("Email", placeholder="your@email.com", key="login_email")
    password = st.text_input("Password", type="password", placeholder="••••••••", key="login_password")
    col1, col2 = st.columns([1, 1])
    with col1:
        remember = st.checkbox("Remember me")
    with col2:
        if st.button("Forgot Password?", key="forgot_pwd_btn"):
            st.session_state.page = "forgot_password"
            st.rerun()
    if st.button("Login", key="login_btn"):
        users = load_users()
        if email in users and users[email]["password"] == hash_password(password):
            st.session_state.logged_in = True
            st.session_state.user = email
            st.session_state.user_name = users[email].get("name", "User")
            st.success("✅ Login successful!")
            st.rerun()
        else:
            st.error("❌ Invalid email or password")
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- FORGOT PASSWORD PAGE ----------------
def forgot_password_page():
    st.markdown("""
    <div class='welcome-card'>
        <h1>🛡️ FraudGuard</h1>
        <p>Reset your password</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
    st.markdown("""
    <div class='auth-header'>
        <h2>Forgot Password</h2>
        <p>Enter your email to reset your password</p>
    </div>
    """, unsafe_allow_html=True)
    reset_email = st.text_input("Email", placeholder="your@email.com", key="reset_email")
    new_password = st.text_input("New Password", type="password", placeholder="••••••••", key="new_password")
    confirm_password = st.text_input("Confirm Password", type="password", placeholder="••••••••", key="confirm_password")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Reset Password", key="reset_btn"):
            users = load_users()
            if reset_email in users:
                if not new_password or len(new_password) < 6:
                    st.error("❌ Password must be at least 6 characters")
                elif new_password != confirm_password:
                    st.error("❌ Passwords do not match")
                else:
                    users[reset_email]["password"] = hash_password(new_password)
                    save_users(users)
                    st.success("✅ Password reset successfully! Please login.")
                    st.session_state.page = "login"
                    st.rerun()
            else:
                st.info("If this email exists, a reset link would be sent. For this demo, please use a registered email.")
    with col2:
        if st.button("← Back to Login", key="back_login"):
            st.session_state.page = "login"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- SIGNUP PAGE ----------------
def signup_page():
    st.markdown("""
    <div class='welcome-card'>
        <h1>🛡️ FraudGuard</h1>
        <p>Create your secure account</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
    st.markdown("<div class='auth-header'><h2>Sign Up</h2></div>", unsafe_allow_html=True)
    nav_col1, nav_col2 = st.columns([2, 1])
    with nav_col1:
        st.markdown("<p style='color:#FFFFFF; margin:0 0 15px 0;'>Already have an account?</p>", unsafe_allow_html=True)
    with nav_col2:
        if st.button("Login", key="goto_login_header"):
            st.session_state.page = "login"
            st.rerun()
    name = st.text_input("Full Name", placeholder="John Doe", key="signup_name")
    email = st.text_input("Email", placeholder="john@email.com", key="signup_email")
    col1, col2 = st.columns([1, 3])
    with col1:
        st.text_input("Code", value="+91", disabled=True, key="country_code")
    with col2:
        phone = st.text_input("Phone", placeholder="9876543210", key="signup_phone", label_visibility="collapsed")
    password = st.text_input("Password", type="password", placeholder="••••••••", key="signup_password")
    if st.button("Sign Up", key="signup_btn"):
        if not name or not email or not password:
            st.error("❌ Please fill in all required fields")
            return
        if len(password) < 6:
            st.error("❌ Password must be at least 6 characters")
            return
        users = load_users()
        if email in users:
            st.error("❌ Account already exists with this email")
            return
        users[email] = {"name": name, "phone": phone if phone else "", "password": hash_password(password)}
        save_users(users)
        st.success("✅ Account created successfully!")
        st.session_state.page = "login"
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
def dashboard():
    current_date = get_current_date()
    st.markdown(f"""
    <div class='user-header'>
        <h3>Welcome back, {st.session_state.user_name}! 👋</h3>
        <p>{current_date}</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<h2 style='color:#FFFFFF; margin-bottom:20px;'>📊 Dashboard</h2>", unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div class='dashboard-card'>
            <h3><span class='section-icon'>⚡</span> Real-time Analysis</h3>
            <p>Instant transaction scanning with AI-powered detection</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='dashboard-card'>
            <h3><span class='section-icon'>📍</span> Location Tracking</h3>
            <p>Detect suspicious location jumps across transactions</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='dashboard-card'>
            <h3><span class='section-icon'>🤖</span> ML-Powered</h3>
            <p>XGBoost & Stacking Classifier for accurate predictions</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div class='dashboard-card'>
            <h3><span class='section-icon'>🔒</span> Secure</h3>
            <p>Encrypted data storage and privacy-first design</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🔍 Start Analysis", key="start_analysis"):
            st.session_state.current_view = "fraud_detection"
            st.rerun()
    with col2:
        if st.button("Logout", key="logout_btn"):
            st.session_state.logged_in = False
            st.session_state.page = "login"
            st.session_state.current_view = "dashboard"
            st.session_state.fraud_result = None
            st.rerun()

# ---------------- FRAUD DETECTION PAGE ----------------
def fraud_detection_page():
    models, feature_columns = load_model()
    current_date = get_current_date()
    
    st.markdown(f"""
    <div class='user-header'>
        <h3>Welcome back, {st.session_state.user_name}! 👋</h3>
        <p>{current_date}</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='transaction-card'>", unsafe_allow_html=True)
    st.markdown("<h3 style='color:#FFFFFF !important; font-weight:700 !important;'>💳 Transaction Details</h3>", unsafe_allow_html=True)

    transaction_id = st.text_input(
        "Transaction ID",
        value=st.session_state.get("transaction_id", f"TXN-{uuid.uuid4().hex[:12].upper()}"),
        help="Unique identifier for this transaction",
        key="txn_id"
    )
    st.session_state.transaction_id = transaction_id

    col1, col2 = st.columns(2)
    with col1:
        transaction_type = st.selectbox("Transaction Type", ["Credit", "Debit"], key="tx_type")
        amount = st.number_input("Amount ($)", min_value=0.0, step=0.01, format="%.2f", key="amount")
        current_loc_sel = st.selectbox(
            "Current Transaction Location",
            options=["Select location..."] + LOCATIONS + ["Other (enter below)"],
            help="Select where this transaction occurred",
            key="current_loc"
        )
        if current_loc_sel == "Other (enter below)":
            current_location = st.text_input("Enter current location", key="current_loc_custom", placeholder="e.g. New York")
        else:
            current_location = current_loc_sel if current_loc_sel and current_loc_sel != "Select location..." else ""

    with col2:
        category = st.selectbox("Category", ["Travel", "Shopping", "Entertainment", "Bills", "Healthcare", "Education", "Other"], key="category")
        transaction_time = st.time_input("Transaction Time", value=dt_time(12, 0), key="tx_time")
        last_loc_sel = st.selectbox(
            "Last Transaction Location",
            options=["Select location..."] + LOCATIONS + ["Other (enter below)"],
            help="Select where your previous transaction occurred",
            key="last_loc"
        )
        if last_loc_sel == "Other (enter below)":
            last_location = st.text_input("Enter last location", key="last_loc_custom", placeholder="e.g. India")
        else:
            last_location = last_loc_sel if last_loc_sel and last_loc_sel != "Select location..." else ""

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
        <p>ℹ️ Using XGBoost and Stacking Classifier with intelligent fraud rules for maximum accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

    col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])
    with col_btn1:
        check_fraud = st.button("🔍 Analyze Transaction", key="analyze_btn")
    with col_btn2:
        back = st.button("Back", key="back_btn")
    with col_btn3:
        logout = st.button("Logout", key="logout_fraud")

    if check_fraud:
        if amount == 0:
            st.warning("⚠️ Please enter a transaction amount greater than 0")
        else:
            with st.spinner("Analyzing transaction..."):
                import time as time_module
                time_module.sleep(1.5)
                time_in_seconds = transaction_time.hour * 3600 + transaction_time.minute * 60 + transaction_time.second
                is_fraud, fraud_score, fraud_reasons, distance = enhanced_fraud_detection(
                    amount, time_in_seconds, current_location, last_location,
                    transaction_type, models, feature_columns if feature_columns else []
                )
            st.session_state.fraud_result = {
                "transaction_id": transaction_id,
                "is_fraud": is_fraud,
                "fraud_score": fraud_score,
                "fraud_reasons": fraud_reasons,
                "distance": distance,
                "amount": amount,
                "transaction_type": transaction_type,
                "category": category,
                "transaction_time": transaction_time,
                "current_location": current_location,
                "last_location": last_location,
            }
            st.session_state.current_view = "results"
            st.rerun()

    if back:
        st.session_state.current_view = "dashboard"
        st.rerun()
    if logout:
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.session_state.current_view = "dashboard"
        st.session_state.fraud_result = None
        st.rerun()

# ---------------- RESULTS PAGE ----------------
def results_page():
    r = st.session_state.fraud_result
    if r is None:
        st.session_state.current_view = "fraud_detection"
        st.rerun()
        return
    
    current_date = get_current_date()
    st.markdown(f"""
    <div class='user-header'>
        <h3>Welcome back, {st.session_state.user_name}! 👋</h3>
        <p>{current_date}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # FRAUD RISK SCORE - Prominently at top
    score_class = "fraud" if r["is_fraud"] else "safe"
    status_text = "FRAUD RISK DETECTED" if r["is_fraud"] else "TRANSACTION SAFE"
    st.markdown(f"""
    <div class='fraud-risk-score {score_class}'>
        <div class='score-label'>Fraud Risk Score</div>
        <div class='score-value'>{r["fraud_score"]}%</div>
        <div class='score-status' style='color:{'#E74C3C' if r['is_fraud'] else '#2ECC71'};'>{status_text}</div>
    </div>
    """, unsafe_allow_html=True)

    if r["is_fraud"]:
        st.markdown("""
        <div class='result-fraud'>
            <h2>🚨 Fraudulent Transaction</h2>
            <p>This transaction has been flagged for review</p>
        </div>
        """, unsafe_allow_html=True)
        if r["fraud_reasons"]:
            reasons_text = "<br>".join([f"• {reason}" for reason in r["fraud_reasons"]])
            st.markdown(f"""
            <div class='warning-box'>
                <p><strong>Fraud Indicators:</strong><br>{reasons_text}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='result-safe'>
            <h2>✅ Transaction Safe</h2>
            <p>This transaction appears legitimate and secure</p>
        </div>
        """, unsafe_allow_html=True)

    location_jump = r["distance"] > 100
    txn_id = str(r["transaction_id"])
    txn_type = str(r["transaction_type"])
    txn_category = str(r["category"])
    txn_amount = f"${r['amount']:.2f}"
    txn_time = r["transaction_time"].strftime("%I:%M %p")
    curr_loc = str(r["current_location"]) if r["current_location"] else "Not provided"
    last_loc = str(r["last_location"]) if r["last_location"] else "Not provided"
    loc_jump_val = "Yes" if location_jump else "No"
    if r["distance"] > 0:
        loc_jump_val += f" ({r['distance']:.0f} km)"

    st.markdown(f"""
    <div class='summary-card'>
        <h4 style='color:#FFFFFF !important; margin-bottom:12px; font-size:16px;'>📋 Transaction Summary</h4>
        <div class='summary-item'>
            <span class='summary-label'>Transaction ID</span>
            <span class='summary-value'>{txn_id}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Transaction Type</span>
            <span class='summary-value'>{txn_type}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Category</span>
            <span class='summary-value'>{txn_category}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Amount</span>
            <span class='summary-value'>{txn_amount}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Time</span>
            <span class='summary-value'>{txn_time}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Current Transaction Location</span>
            <span class='summary-value'>{curr_loc}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Last Transaction Location</span>
            <span class='summary-value'>{last_loc}</span>
        </div>
        <div class='summary-item'>
            <span class='summary-label'>Location Jump</span>
            <span class='summary-value'>{loc_jump_val}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        if st.button("🔍 Analyze Another", key="analyze_another"):
            st.session_state.current_view = "fraud_detection"
            st.session_state.fraud_result = None
            st.rerun()
    with col2:
        if st.button("📊 Back to Dashboard", key="back_dash"):
            st.session_state.current_view = "dashboard"
            st.session_state.fraud_result = None
            st.rerun()
    with col3:
        if st.button("Logout", key="logout_results"):
            st.session_state.logged_in = False
            st.session_state.page = "login"
            st.session_state.current_view = "dashboard"
            st.session_state.fraud_result = None
            st.rerun()

# ---------------- MAIN ROUTER ----------------
if st.session_state.page == "get_started":
    get_started_page()
elif st.session_state.page == "forgot_password":
    forgot_password_page()
elif not st.session_state.logged_in:
    if st.session_state.page == "login":
        login_page()
    else:
        signup_page()
else:
    if st.session_state.current_view == "dashboard":
        dashboard()
    elif st.session_state.current_view == "results":
        results_page()
    else:
        fraud_detection_page()
