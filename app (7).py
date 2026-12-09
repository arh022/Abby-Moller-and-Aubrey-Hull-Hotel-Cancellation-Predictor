# Streamlit ML web app: Bailey Hotel Group Overbooking & Cancellation Predictor
# ANOP 330 Final Project | Abby Moller and Aubrey Hull
#
# How the pieces fit together:
#   - The notebook trains the model and saves model.pkl with pickle.dump.
#   - model.pkl is a dictionary: {"model": fitted Decision Tree, "features": 18 column names in training order}.
#   - This app opens model.pkl and predicts the cancellation probability for ONE booking.
#   - The Decision Tree needs no scaling, so raw user inputs go straight to the model.
#   - All styling (CSS, cards, colors) is cosmetic only: the prediction logic is unchanged.

import streamlit as st
import pandas as pd
import pickle

# --- Page setup (must be the first Streamlit command) ---
st.set_page_config(
    page_title="Bailey Hotel Group Cancellation Predictor",
    page_icon="🏨",
    layout="centered",
)

# --- Theme accent color (teal instead of Streamlit's default red) ---
ACCENT = "#1b8a9a"
try:
    st._config.set_option("theme.primaryColor", ACCENT)
except Exception:
    pass  # purely cosmetic; ignore if this Streamlit version does not allow it

# --- Custom styling (works in both light and dark mode) ---
st.markdown(
    f"""
    <style>
    /* Clean up Streamlit chrome */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .block-container {{padding-top: 2.5rem; max-width: 820px;}}

    /* Soft teal tint fading down from the top of the page */
    [data-testid="stAppViewContainer"] {{
        background-image: linear-gradient(180deg, rgba(27,138,154,0.10) 0%, rgba(27,138,154,0) 460px);
        background-repeat: no-repeat;
    }}

    /* Header banner */
    .hero {{
        position: relative;
        background:
            radial-gradient(circle at 12% 25%, rgba(255,255,255,0.18) 0, rgba(255,255,255,0) 38%),
            radial-gradient(circle at 90% 85%, rgba(255,255,255,0.14) 0, rgba(255,255,255,0) 42%),
            linear-gradient(135deg, #0b3d6b 0%, {ACCENT} 100%);
        padding: 2.3rem 1.5rem 2.2rem 1.5rem;
        border-radius: 22px;
        color: white;
        text-align: center;
        margin-bottom: 1.4rem;
        box-shadow: 0 14px 34px rgba(11, 61, 107, 0.30);
    }}
    .hero .icon {{
        width: 64px; height: 64px;
        margin: 0 auto 0.8rem auto;
        border-radius: 50%;
        background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.38);
        display: flex; align-items: center; justify-content: center;
        font-size: 2rem;
    }}
    .hero h1 {{ margin: 0; padding: 0; font-size: 2.2rem; font-weight: 800; color: white; letter-spacing: 0.02em; }}
    .hero p  {{ margin: 0.5rem 0 0 0; font-size: 1.05rem; opacity: 0.92; color: white; letter-spacing: 0.05em; }}

    /* Section labels with a teal accent bar */
    .section-label {{
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: {ACCENT};
        border-left: 4px solid {ACCENT};
        padding-left: 0.6rem;
        margin: 0.4rem 0 0.8rem 0;
    }}

    /* Cards, expanders and alerts: rounder and softer */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border-radius: 18px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    }}
    div[data-testid="stExpander"] {{ border-radius: 14px; }}
    div[data-testid="stAlert"] {{ border-radius: 14px; }}

    /* Property choice as two selectable cards */
    [data-testid="stRadioOption"] {{
        border: 1.5px solid rgba(128,128,128,0.35);
        border-radius: 12px;
        padding: 0.6rem 1rem;
        background: rgba(128,128,128,0.04);
        transition: border-color .15s, background .15s;
    }}
    [data-testid="stRadioOption"]:hover {{ border-color: {ACCENT}; }}
    [data-testid="stRadioOption"][data-selected="true"] {{
        border-color: {ACCENT};
        background: rgba(27,138,154,0.12);
        box-shadow: 0 0 0 1px {ACCENT} inset;
    }}

    /* Teal controls, so nothing flashes red on first load */
    [data-testid="stSlider"] [role="group"] > div > div:first-child {{ filter: grayscale(1) sepia(1) hue-rotate(144deg) saturate(3.5) brightness(0.9); }}
    [data-testid="stSlider"] div[data-rac][style*="position: absolute"] {{ background-color: {ACCENT} !important; }}
    [data-testid="stCheckbox"] label[data-selected="true"] > span + div {{
        background-color: {ACCENT} !important; border-color: {ACCENT} !important;
    }}
    [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
        background-color: {ACCENT} !important; border-color: {ACCENT} !important;
    }}
    div[data-testid="stSliderThumbValue"] {{ color: {ACCENT} !important; }}

    /* Metric cards */
    div[data-testid="stMetric"] {{
        background: rgba(27,138,154,0.07);
        border: 1px solid rgba(27,138,154,0.25);
        border-radius: 14px;
        padding: 0.8rem 1rem;
    }}
    div[data-testid="stMetricValue"] > div {{ white-space: normal; overflow: visible; text-overflow: clip; }}

    /* Result card with a ring that fills to the cancellation probability */
    .result-card {{
        border-radius: 20px;
        padding: 1.4rem 1.2rem 1.4rem 1.2rem;
        text-align: center;
        border: 2px solid;
        margin: 0.4rem 0 0.8rem 0;
    }}
    .result-card .label {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.09em; opacity: 0.8; margin-bottom: 0.6rem; }}
    .ring-wrap {{ position: relative; width: 190px; height: 190px; margin: 0 auto 0.5rem auto; }}
    .ring {{
        position: absolute; inset: 0; border-radius: 50%;
        background: conic-gradient(var(--c) calc(var(--pct) * 1%), rgba(128,128,128,0.20) 0);
        -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
        mask: radial-gradient(farthest-side, transparent calc(100% - 18px), #000 calc(100% - 17px));
    }}
    .ring-text {{ position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }}
    .ring-text .big {{ font-size: 2.6rem; font-weight: 800; line-height: 1; }}
    .badge {{
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        color: white;
        font-weight: 700;
        margin-top: 0.4rem;
    }}

    /* Risk gauge: green -> amber -> red bar with a marker for this booking */
    .gauge {{ margin: 0.3rem 0 1.2rem 0; }}
    .gauge-bar {{
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: linear-gradient(90deg, #16a34a 0%, #d97706 50%, #dc2626 100%);
    }}
    .gauge-marker {{
        position: absolute; top: -5px;
        width: 24px; height: 24px;
        margin-left: -12px;
        border-radius: 50%;
        background: white;
        border: 4px solid #111827;
        box-shadow: 0 2px 6px rgba(0,0,0,0.35);
    }}
    .gauge-tick {{
        position: absolute; top: -6px;
        width: 3px; height: 26px;
        margin-left: -1.5px;
        background: rgba(255,255,255,0.95);
        border-left: 1px solid rgba(0,0,0,0.45);
        border-right: 1px solid rgba(0,0,0,0.45);
    }}
    .gauge-scale {{
        display: flex; justify-content: space-between;
        font-size: 0.78rem; opacity: 0.75; margin-top: 0.55rem;
    }}

    /* Main button */
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0b3d6b 0%, {ACCENT} 100%);
        border: none;
        color: white;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.8rem 1rem;
        border-radius: 14px;
        box-shadow: 0 6px 18px rgba(11, 61, 107, 0.32);
        transition: transform .12s, filter .12s;
    }}
    div.stButton > button[kind="primary"]:hover {{ filter: brightness(1.12); transform: translateY(-1px); }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Open the file and load the model ---
with open("model.pkl", "rb") as file:
    bundle = pickle.load(file)

loaded_model = bundle["model"]
feature_cols = bundle["features"]  # exact column names and order used in training

# --- Property names (change them here and everywhere else updates) ---
CITY_HOTEL = "The Mattriott (City)"
RESORT_HOTEL = "Bailey Beach Club (Resort)"

# --- Plain-English labels for the two dropdowns ---
# Each KEY is the exact category name used when the model was trained. Do NOT change the keys,
# or the app will no longer match the model's columns.
# Each value is (friendly label shown in the dropdown, one-line explanation shown under it).
MARKET_SEGMENTS = {
    "Online TA": (
        "Online travel site",
        "Booked on a travel website such as Expedia or Booking.com (an online travel agency).",
    ),
    "Direct": (
        "Direct with the hotel",
        "The guest booked straight with the hotel (phone, email, walk-in, or the hotel's own website), with no middleman.",
    ),
    "Offline TA/TO": (
        "Travel agent or tour operator (not online)",
        "Booked through a traditional travel agent or tour company, usually by phone, email, or in person.",
    ),
    "Corporate": (
        "Corporate / business account",
        "Booked through a company's business travel account or a negotiated corporate rate.",
    ),
    "Groups": (
        "Group booking",
        "Part of a block of rooms for a group, such as a wedding party, tour group, conference, or team.",
    ),
    "Complementary": (
        "Complimentary (free) stay",
        "A free or comped stay, such as a promotion, reward, or goodwill gesture.",
    ),
    "Aviation": (
        "Airline crew / aviation",
        "Rooms booked for airline crews or through an airline or aviation contract.",
    ),
    "Undefined": (
        "Not sure / other",
        "Choose this if you don't know how the booking was made.",
    ),
}

DEPOSIT_TYPES = {
    "No Deposit": (
        "No deposit",
        "The guest did not pay anything upfront to hold the booking.",
    ),
    "Non Refund": (
        "Non-refundable deposit (full stay paid)",
        "The guest paid a deposit equal to or greater than the full cost of the stay, and it is not refunded.",
    ),
    "Refundable": (
        "Partial deposit (less than full stay)",
        "The guest paid a deposit that is less than the total cost of the stay.",
    ),
}

# --- Header ---
st.markdown(
    """
    <div class="hero">
        <div class="icon">🏨</div>
        <h1>Bailey Hotel Group</h1>
        <p>Cancellation &amp; Overbooking Predictor</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "Enter a booking's details for **The Mattriott** (City) or **Bailey Beach Club** (Resort) "
    "to estimate cancellation risk and guide daily overbooking decisions."
)

# --- Booking inputs (bounded to sensible ranges based on the training data) ---
with st.container(border=True):
    st.markdown('<div class="section-label">🏨 Property</div>', unsafe_allow_html=True)
    hotel_choice = st.radio(
        "Property",
        [CITY_HOTEL, RESORT_HOTEL],
        horizontal=True,
        label_visibility="collapsed",
    )
    is_city_hotel = 1 if hotel_choice == CITY_HOTEL else 0

    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="section-label">🛏️ Stay details</div>', unsafe_allow_html=True)
        lead_time = st.slider("Lead time (days before arrival)", 0, 365, 30)
        total_nights = st.slider("Total nights", 1, 30, 2)
        adr = st.number_input("Average daily rate ($ ADR)", min_value=10.0, max_value=500.0, value=100.0, step=5.0)

    with col2:
        st.markdown('<div class="section-label">💳 Booking details</div>', unsafe_allow_html=True)
        previous_cancellations = st.slider("Previous cancellations", 0, 10, 0)
        deposit_type = st.selectbox(
            "Deposit type",
            options=list(DEPOSIT_TYPES.keys()),
            format_func=lambda key: DEPOSIT_TYPES[key][0],
        )
        st.caption(f"ℹ️ {DEPOSIT_TYPES[deposit_type][1]}")

        market_segment = st.selectbox(
            "How was the booking made? (Market segment)",
            options=list(MARKET_SEGMENTS.keys()),
            format_func=lambda key: MARKET_SEGMENTS[key][0],
        )
        st.caption(f"ℹ️ {MARKET_SEGMENTS[market_segment][1]}")

    st.markdown("---")
    st.markdown('<div class="section-label">👤 Guest profile</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="large")
    with g1:
        is_repeated_guest = int(st.checkbox("Repeat guest (has stayed with us before)"))
        used_company = int(st.checkbox("Company / corporate booking", help="A company is listed on the booking."))
    with g2:
        has_agent = int(st.checkbox("Booked through a travel agent", value=True))
        country_grouped = int(
            st.checkbox(
                "Guest is from a top-5 country",
                value=True,
            )
        )
        st.caption("(Portugal, United Kingdom, France, Spain, Germany)")

# Optimal cost cutoff from the notebook (Phase 5) = 0.35
with st.expander("⚙️ Decision threshold (advanced)"):
    threshold = st.slider(
        "Flag as Likely Cancellation at or above this probability",
        0.05, 0.95, 0.35, 0.05,
    )
    st.markdown(
        "The threshold is the cancellation probability (0.35 means 35%) at or above which a booking is marked "
        "**\"Add to buffer\"**; anything below it is marked **\"Hold the room.\"** "
        "Lower it to count more bookings as likely cancellations (more extra rooms sold, but more risk of "
        "overselling), or raise it to count fewer (fewer extra rooms, but more risk of empty rooms)."
    )

predict_clicked = st.button("Predict Cancellation Risk", type="primary", use_container_width=True)

# --- Prediction ---
if predict_clicked:

    # Start with one row of zeros that has the exact 18 training columns in the exact training order.
    # This guarantees the model sees the same layout it was trained on.
    new_booking = pd.DataFrame(0, index=[0], columns=feature_cols)

    # Fill in the numeric and yes/no inputs
    new_booking["lead_time"] = lead_time
    new_booking["has_agent"] = has_agent
    new_booking["total_nights"] = total_nights
    new_booking["adr"] = adr
    new_booking["previous_cancellations"] = previous_cancellations
    new_booking["is_repeated_guest"] = is_repeated_guest
    new_booking["is_city_hotel"] = is_city_hotel
    new_booking["used_company"] = used_company
    new_booking["country_grouped"] = country_grouped

    # Rebuild the dummy variables exactly as get_dummies(drop_first=True) did in the notebook.
    # "No Deposit" and "Aviation" were the dropped (baseline) categories, so they have no column:
    # choosing them leaves every dummy at 0, which is correct.
    for dummy_col in [f"deposit_type_{deposit_type}", f"market_segment_{market_segment}"]:
        if dummy_col in new_booking.columns:
            new_booking[dummy_col] = 1

    # Output 1: predicted probability of cancellation (class 1 = canceled)
    prob_cancel = loaded_model.predict_proba(new_booking)[0, 1]

    # Risk tier label per Tech Spec (High / Medium / Low), with a color for each
    if prob_cancel >= 0.65:
        risk_level, color = "High Risk", "#dc2626"
    elif prob_cancel >= 0.35:
        risk_level, color = "Medium Risk", "#d97706"
    else:
        risk_level, color = "Low Risk", "#16a34a"

    # Dollar translation: total booking value and the expected share of it at risk
    booking_value = adr * total_nights
    revenue_at_risk = prob_cancel * booking_value

    st.markdown("---")
    st.markdown('<div class="section-label">📋 Result</div>', unsafe_allow_html=True)

    # Colored result card showing the probability and risk tier
    st.markdown(
        f"""
        <div class="result-card" style="border-color:{color}; background-color:{color}1A;">
            <div class="label">Probability of cancellation</div>
            <div class="ring-wrap">
                <div class="ring" style="--pct:{prob_cancel * 100:.1f}; --c:{color};"></div>
                <div class="ring-text"><div class="big" style="color:{color};">{prob_cancel:.1%}</div></div>
            </div>
            <span class="badge" style="background-color:{color};">{risk_level}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Risk gauge: dark dot = this booking, white line = decision threshold
    marker_pos = min(max(prob_cancel * 100, 1), 99)
    st.markdown(
        f"""
        <div class="gauge">
            <div class="gauge-bar">
                <div class="gauge-tick" style="left:{threshold * 100:.0f}%;"></div>
                <div class="gauge-marker" style="left:{marker_pos:.1f}%;"></div>
            </div>
            <div class="gauge-scale">
                <span>0% (will stay)</span>
                <span>⏐ white line = {threshold:.0%} threshold</span>
                <span>100% (will cancel)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Business metrics in dollars
    m1, m2, m3 = st.columns(3)
    m1.metric("💵 Booking value", f"${booking_value:,.0f}", help="ADR × total nights")
    m2.metric("📉 Expected revenue at risk", f"${revenue_at_risk:,.0f}", help="Cancellation probability × booking value")
    m3.metric(
        "🎯 Suggested action",
        "Add to buffer" if prob_cancel >= threshold else "Hold the room",
        help=(
            "Add to buffer: this guest will probably cancel, so count their room as likely to open up "
            "when deciding how many extra rooms to sell (the overbooking buffer). "
            "Hold the room: this guest will probably show up, so keep their room reserved and leave it out of the buffer."
        ),
    )

    st.write("")

    # Output 2: actionable recommendation using the decision threshold
    if prob_cancel >= threshold:
        st.error(
            f"**Likely to cancel (≥ {threshold:.0%} threshold):** "
            "Count this room as probably opening up, so it can be part of your overbooking buffer "
            "(extra rooms you sell beyond capacity). You can also contact the guest to confirm "
            "or ask for an upfront deposit."
        )
    else:
        st.success(
            f"**Likely to keep the reservation (< {threshold:.0%} threshold):** "
            "Don't count on this room opening up. Keep it held for this guest and leave it out of "
            "your overbooking buffer."
        )

    # Prediction breakdown bar chart
    with st.expander("📊 Prediction breakdown"):
        chart_data = pd.DataFrame(
            {"Probability": [prob_cancel, 1 - prob_cancel]},
            index=["Canceled", "Kept Reservation"],
        )
        st.bar_chart(chart_data)

    # What to do with the result (Tech Spec, Section 7)
    st.info(
        "**What is the overbooking buffer?** It is the number of extra rooms you sell beyond your physical "
        "capacity because some guests are expected to cancel. "
        "**Planning tip:** to estimate it for an arrival date, add up the cancellation probabilities of all "
        "open bookings for that date. The total is the expected number of cancellations."
    )

st.markdown("---")
st.caption("Developed by Abby Moller and Aubrey Hull | Powered by Streamlit")
