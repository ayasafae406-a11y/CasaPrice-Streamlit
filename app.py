"""CasaPrice — Streamlit demo for Casablanca apartment price estimation.

Run with: streamlit run app.py

The bundled .joblib object is a fitted scikit-learn Pipeline that already
contains preprocessing (imputation, encoding, scaling), degree-2 polynomial
features on numerical inputs, and LinearRegression.
Do not load .joblib files from untrusted sources.
"""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "casablanca_apartment_best_model.joblib"
INPUT_COLUMNS = [
    "surface_m2",
    "chambres",
    "age_annees",
    "etage",
    "quartier",
    "ascenseur",
    "parking",
]

# Measured once on an independent, 20% held-out dataset in the Colab notebook.
# These are descriptive test metrics; NOT an error bound on any individual home.
TEST_MAE_MAD = 131_859
TEST_RMSE_MAD = 165_764
TEST_R2 = 0.935

st.set_page_config(
    page_title="CasaPrice | Casablanca apartment estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading the trained price model…")
def load_model():
    """Load the trusted model artifact once per Streamlit server process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. Keep it next to app.py."
        )
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict"):
        raise TypeError("The loaded file does not contain a prediction model.")
    fitted_features = list(getattr(model, "feature_names_in_", []))
    if fitted_features and fitted_features != INPUT_COLUMNS:
        raise ValueError(
            "Incompatible model: its input columns do not match this app."
        )
    return model


def get_neighborhoods(model) -> list[str]:
    """Use exactly the neighborhoods learned by the fitted encoder."""
    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["onehot"]
    )
    return sorted(str(v) for v in encoder.categories_[0] if pd.notna(v))


def format_mad(value: float) -> str:
    """Round to the nearest whole dirham and group thousands with spaces."""
    return f"{round(float(value)):,}".replace(",", " ")


def translated_choice(value: str) -> str:
    return "Yes" if value == "Oui" else "No"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172c3b; --muted:#687b8c; --teal:#0d887e; --mint:#e0f5f0; --line:#e3edf0; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
[data-testid="stAppViewContainer"] { background: #f5f8f9; }
[data-testid="stHeader"] { background: rgba(245,248,249,.86); }
.block-container { max-width: 1220px; padding-top: 2.0rem; padding-bottom: 3.3rem; }
h1, h2, h3, .stMarkdown h2 { font-family:'Manrope', sans-serif; color:var(--ink); }
/* Page heading */
.brandline { display:flex; align-items:center; gap:.55rem; color:#166c71;
  font-weight:800; font-size:.84rem; letter-spacing:.16em; text-transform:uppercase; }
.brand-mark { display:inline-flex; align-items:center; justify-content:center;
  width:30px; height:30px; border-radius:11px; color:white;
  background:linear-gradient(135deg,#0e807c,#1cc5a6); font-size:16px; }
.hero { background:linear-gradient(110deg,#112c3b 0%, #17485b 54%, #087f7a 100%);
 border-radius:24px; padding:2.25rem 2.4rem 2.0rem; margin:1rem 0 1.4rem;
 color:#ffffff; position:relative; overflow:hidden; box-shadow:0 16px 44px rgba(14,55,67,.12); }
.hero:after { content:""; position:absolute; right:-72px; bottom:-195px; width:390px;
 height:390px; border:1px solid rgba(255,255,255,.14); border-radius:50%; box-shadow:
 0 0 0 65px rgba(255,255,255,.025), 0 0 0 130px rgba(255,255,255,.025); pointer-events:none; }
.eyebrow { font-size:.78rem; color:#b1eee0; text-transform:uppercase;
 letter-spacing:.19em; font-weight:800; margin-bottom:.55rem; }
.hero h1 { font-size:clamp(1.85rem,3.2vw,3rem); color:white !important;
 line-height:1.14; font-weight:800; margin:.15rem 0 .8rem; letter-spacing:-.045em; }
.hero p { color:#d8eaed; font-size:1.02rem; max-width:630px;
 line-height:1.65; margin:0; }
.hero-tags { display:flex; gap:.5rem; flex-wrap:wrap; margin-top:1.25rem; }
.hero-tags span { color:#e2f9f2; border:1px solid rgba(215,255,244,.28);
 background:rgba(255,255,255,.07); padding:.31rem .7rem; border-radius:999px;
 font-size:.75rem; font-weight:700; }
.card-heading { font-weight:800; font-family:'Manrope',sans-serif;
 color:#1a3442; font-size:1.2rem; margin:0 0 .22rem; }
.card-sub { font-size:.86rem; color:var(--muted); margin-bottom:1.12rem; }
.result-card { background:white; border:1px solid var(--line); border-radius:20px;
 padding:1.65rem; box-shadow:0 12px 38px rgba(14,53,61,.045); margin-bottom:1rem; }
.result-kicker { color:#32857d; text-transform:uppercase; font-weight:800; letter-spacing:.13em;
 font-size:.76rem; margin-bottom:.75rem; }
.price { color:#123c47; font-family:'Manrope',sans-serif; font-size:clamp(2.15rem,3.1vw,3.25rem);
 font-weight:800; letter-spacing:-.07em; margin-bottom:.20rem; line-height:1.13; }
.price span { color:#5a8188; font-size:1.05rem; letter-spacing:0; font-weight:700; }
.result-note { color:#738893; font-size:.82rem; line-height:1.45; }
.line { height:1px; background:#e9eff0; margin:1.3rem 0; }
.info-grid { display:grid; grid-template-columns:1fr 1fr; gap:1.0rem; }
.small-label { font-size:.75rem; color:#798b96; font-weight:700; margin-bottom:.32rem; }
.small-value { font-size:1.22rem; color:#1a3847; font-weight:800; font-family:'Manrope',sans-serif; }
.ready-illustration { width:68px; height:68px; border-radius:20px; background:#e5f5f0;
 display:flex; align-items:center; justify-content:center; font-size:2.05rem; margin-bottom:1.15rem; }
.ready-title { color:#183846; font-size:1.35rem; font-weight:800; margin-bottom:.45rem; }
.ready-text { color:#72858e; font-size:.9rem; line-height:1.65; }
.benchmark { background:#eaf5f3; border:1px solid #cee8e3; border-radius:18px;
 padding:1.1rem 1.25rem; margin-bottom:.7rem; }
.benchmark-title { color:#245d60; font-size:.83rem; font-weight:800; margin-bottom:.68rem; }
.benchmark-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; }
.benchmark-number { color:#103c44; font-size:1.11rem; font-weight:800; font-family:'Manrope',sans-serif; }
.benchmark-label { color:#56807c; font-size:.7rem; font-weight:700; margin-top:.1rem; }
.caption-bottom { font-size:.77rem; color:#788b92; line-height:1.6; padding-top:.6rem; }
.footer { border-top:1px solid #dde7e9; margin-top:2.0rem; padding-top:1.1rem;
 color:#7b8c96; font-size:.79rem; }
/* Form / controls */
[data-testid="stForm"] { background:#ffffff; border:1px solid var(--line);
 border-radius:20px; padding:1.4rem 1.5rem 1.25rem;
 box-shadow:0 12px 38px rgba(14,53,61,.045); }
[data-testid="stForm"] label { color:#344e5b; font-size:.88rem; font-weight:700; }
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {
 background:linear-gradient(100deg,#087d79,#12a98e) !important;
 color:#ffffff !important; border:0 !important; border-radius:11px !important;
 font-weight:800 !important; min-height:3.1rem !important;
 box-shadow:0 5px 16px rgba(8,132,112,.21); }
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {
 filter:brightness(1.07); transform:translateY(-1px); }
[data-testid="stDownloadButton"] button { border-radius:11px; border:1px solid #a4cbc5;
 color:#187369; background:#fff; font-weight:700; min-height:2.75rem; }
div[data-baseweb="select"] > div, [data-testid="stNumberInput"] input {
 border-radius:9px !important; }
@media (max-width:700px) {
 .block-container { padding:1.0rem .88rem 2rem; }
 .hero { padding:1.5rem; border-radius:18px; }
 .hero h1 { font-size:1.95rem; }
 [data-testid="stForm"] { padding:1rem; }
 .result-card { padding:1.1rem; }
 .benchmark-grid { gap:.4rem; }
 .benchmark-number { font-size:.94rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    "<div class='brandline'><span class='brand-mark'>⌂</span> CASA<span style='color:#122f3e'>PRICE</span> / REAL ESTATE AI</div>",
    unsafe_allow_html=True,
)
st.markdown(
    """<section class="hero">
      <div class="eyebrow">Casablanca · Morocco</div>
      <h1>Estimate your apartment's value.</h1>
      <p>Explore a data-driven apartment price estimate in seconds. Choose the
      property details, then let our trained polynomial regression model do the work.</p>
      <div class="hero-tags"><span>7 property features</span><span>Degree-2 polynomial model</span><span>Prices in MAD</span></div>
    </section>""",
    unsafe_allow_html=True,
)

try:
    model = load_model()
    neighborhoods = get_neighborhoods(model)
except (FileNotFoundError, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.info("Make sure app.py and casablanca_apartment_best_model.joblib are in the same folder, then restart Streamlit.")
    st.stop()

left, right = st.columns([1.20, 0.95], gap="large")

with left:
    with st.form("apartment_form", clear_on_submit=False, border=False):
        st.markdown("<div class='card-heading'>Apartment details</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='card-sub'>Complete the seven fields below to estimate a selling price.</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            surface_m2 = st.number_input(
                "Surface area (m²)", min_value=25, max_value=300,
                value=110, step=1, help="Usable surface area; 25–300 m² matches the model's training filters.",
            )
            chambres = st.selectbox("Bedrooms", options=[1, 2, 3, 4, 5], index=2)
            age_annees = st.slider(
                "Building age (years)", min_value=0, max_value=35, value=15,
                help="0 means a newly constructed building.",
            )
        with c2:
            quartier = st.selectbox(
                "Neighborhood", options=neighborhoods,
                index=neighborhoods.index("Maarif") if "Maarif" in neighborhoods else 0,
                help="Neighborhoods are taken directly from the fitted model.",
            )
            etage = st.selectbox(
                "Floor", options=list(range(0, 9)), index=3,
                format_func=lambda floor: "Ground floor (0)" if floor == 0 else f"Floor {floor}",
            )
            ascenseur = st.selectbox(
                "Elevator", options=["Oui", "Non"],
                format_func=translated_choice,
            )
            parking = st.selectbox(
                "Parking", options=["Oui", "Non"],
                format_func=translated_choice,
            )
        submitted = st.form_submit_button(
            "Estimate my apartment price  →", type="primary", use_container_width=True
        )

    if submitted:
        features = {
            "surface_m2": float(surface_m2),
            "chambres": int(chambres),
            "age_annees": float(age_annees),
            "etage": int(etage),
            "quartier": quartier,
            "ascenseur": ascenseur,
            "parking": parking,
        }
        new_apartment = pd.DataFrame([features], columns=INPUT_COLUMNS)
        try:
            predicted_price = float(model.predict(new_apartment)[0])
            if not math.isfinite(predicted_price) or predicted_price <= 0:
                raise ValueError("The model returned an invalid price for these inputs.")
            st.session_state["latest_valuation"] = {
                "features": features,
                "price": predicted_price,
            }
        except (ValueError, TypeError, RuntimeError) as exc:
            st.error(f"Prediction failed: {exc}")

with right:
    st.markdown("<div class='card-heading' style='margin:.15rem 0 .7rem'>Your valuation</div>", unsafe_allow_html=True)
    estimate = st.session_state.get("latest_valuation")
    if estimate:
        price = estimate["price"]
        saved_features = estimate["features"]
        unit_price = price / saved_features["surface_m2"]
        st.markdown(
            f"""<section class="result-card">
              <div class="result-kicker">Estimated apartment price</div>
              <div class="price">{format_mad(price)} <span>MAD</span></div>
              <div class="result-note">Prediction based on the last submitted property details</div>
              <div class="line"></div>
              <div class="info-grid">
                <div><div class="small-label">Estimated price per m²</div>
                     <div class="small-value">{format_mad(unit_price)} MAD</div></div>
                <div><div class="small-label">Selected neighborhood</div>
                     <div class="small-value" style="font-size:1.04rem">{saved_features['quartier']}</div></div>
              </div>
            </section>""",
            unsafe_allow_html=True,
        )
        export_row = {**saved_features, "predicted_price_mad": round(price)}
        st.download_button(
            label="↓ Download estimate as CSV",
            data=pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8-sig"),
            file_name="casaprice_apartment_estimate.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.markdown(
            """<section class="result-card">
              <div class="ready-illustration">🏡</div>
              <div class="ready-title">Your estimate starts here</div>
              <div class="ready-text">Select the property characteristics on the left and
              click <b>Estimate my apartment price</b> to see your result in MAD,
              including the estimated price per square meter.</div>
            </section>""",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""<section class="benchmark">
          <div class="benchmark-title">Model quality · held-out test set</div>
          <div class="benchmark-grid">
            <div><div class="benchmark-number">{TEST_R2:.3f}</div>
                 <div class="benchmark-label">R² score</div></div>
            <div><div class="benchmark-number">{format_mad(TEST_MAE_MAD)}</div>
                 <div class="benchmark-label">MAE (MAD)</div></div>
            <div><div class="benchmark-number">{format_mad(TEST_RMSE_MAD)}</div>
                 <div class="benchmark-label">RMSE (MAD)</div></div>
          </div>
        </section>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='caption-bottom'>Model metrics were measured on 72 held-out apartments. "
        "They describe average test performance, not the error or certainty of a specific estimate.</div>",
        unsafe_allow_html=True,
    )

st.divider()
with st.expander("ℹ️  How does the estimate work?", expanded=False):
    st.write(
        "The app uses the fitted **polynomial regression model (degree 2)** selected in the "
        "Casablanca apartment-price workshop. It takes seven raw inputs: surface area, "
        "bedrooms, building age, floor, neighborhood, elevator and parking."
    )
    st.write(
        "The saved scikit-learn pipeline automatically imputes missing values, "
        "encodes categorical variables, scales numeric inputs and constructs "
        "degree-2 polynomial terms for the four numeric features before predicting a price."
    )
    st.write(
        "The degree-2 model had the best 5-fold cross-validation RMSE among multiple "
        "linear regression and polynomial models with degrees 2–5."
    )

st.markdown(
    "<div class='footer'>CasaPrice · Educational machine learning deployment demo · "
    "Results are indicative estimates, not property appraisals or guaranteed market prices.</div>",
    unsafe_allow_html=True,
)
