import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from itertools import combinations
from scipy.optimize import minimize
import requests


# ---------------------------------------------------------
# MUTUAL FUND DATA SOURCE: MFNAV.IN
# The provider states that raw NAV/scheme data may be used
# commercially. Data is unofficial and supplied without SLA.
# ---------------------------------------------------------
MFNAV_BASE = "https://mfnav.in/api"


@st.cache_data(ttl=86400, show_spinner=False)
def search_mfnav_schemes(query):
    if not query or len(query.strip()) < 3:
        return []
    response = requests.get(
        f"{MFNAV_BASE}/funds/search",
        params={"q": query.strip(), "page": 1, "page_size": 100},
        timeout=20
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("results", [])


@st.cache_data(ttl=86400, show_spinner=False)
def get_mfnav_history(scheme_code, years=5):
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.DateOffset(years=int(years))
    rows = []
    page = 1

    while page <= 10:
        response = requests.get(
            f"{MFNAV_BASE}/nav/{scheme_code}",
            params={
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "page": page,
                "page_size": 1000
            },
            timeout=25
        )
        response.raise_for_status()
        payload = response.json()
        batch = payload.get("data", [])
        rows.extend(batch)
        if len(batch) < 1000:
            break
        page += 1

    frame = pd.DataFrame(rows)
    if frame.empty or not {"nav_date", "nav"}.issubset(frame.columns):
        return pd.DataFrame(columns=["Date", "NAV"])
    frame["Date"] = pd.to_datetime(frame["nav_date"], errors="coerce")
    frame["NAV"] = pd.to_numeric(frame["nav"], errors="coerce")
    frame = frame.dropna(subset=["Date", "NAV"])
    frame = frame[frame["NAV"] > 0].sort_values("Date")
    return frame[["Date", "NAV"]].drop_duplicates("Date", keep="last")

# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Northstar | Investment Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# PREMIUM FINTECH DESIGN SYSTEM
# Presentation-only styling: investment calculations and
# data workflows below remain unchanged.
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #0B1F33;
    --navy2: #123B55;
    --teal: #12B8A6;
    --teal-dark: #078779;
    --ink: #172B3D;
    --muted: #687C8F;
    --line: #DCE6ED;
    --paper: #FFFFFF;
    --canvas: #EAF1F6;
}

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
.stApp {
    background:
      radial-gradient(ellipse at 4% 0%, rgba(18,184,166,.24), transparent 30%),
      radial-gradient(ellipse at 98% 12%, rgba(43,104,153,.22), transparent 32%),
      linear-gradient(135deg, #DCEAF2 0%, #F2F6F9 44%, #E1ECF3 100%);
}
[data-testid="stAppViewContainer"] { background: transparent; }
[data-testid="stHeader"] { background: rgba(220,234,242,.88); }
[data-testid="stMain"] .block-container { background: rgba(255,255,255,.48); border: 1px solid rgba(255,255,255,.72); border-radius: 26px; box-shadow: 0 18px 55px rgba(19,49,71,.07); margin-top: 1.1rem; padding-left: 2.1rem; padding-right: 2.1rem; }
.block-container { max-width: 1480px; padding-top: 1.25rem; padding-bottom: 3.5rem; }
[data-testid="stMainBlockContainer"] { position: relative; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] { gap: 1.15rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1F33, #123B55); }

/* Large branded masthead */
.brand-hero {
    min-height: 205px;
    background: linear-gradient(112deg, #091B2D 0%, #103650 53%, #087E79 100%);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 25px;
    padding: 34px 42px;
    margin: 0 0 30px 0;
    color: #fff;
    box-shadow: 0 18px 45px rgba(11,31,51,.20);
    position: relative;
    overflow: hidden;
}
.brand-hero:before {
    content: ""; position: absolute; width: 370px; height: 370px;
    border: 1px solid rgba(255,255,255,.13); border-radius: 50%;
    right: 4%; top: -210px;
    box-shadow: 0 0 0 30px rgba(255,255,255,.035), 0 0 0 65px rgba(255,255,255,.025), 0 0 0 105px rgba(255,255,255,.018);
}
.brand-hero:after {
    content: ""; position: absolute; width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(18,184,166,.32), transparent 68%);
    right: 18%; bottom: -110px; border-radius: 50%;
}
.brand-kicker { color:#8DE9DE; font-size:.72rem; font-weight:800; letter-spacing:.2em; text-transform:uppercase; margin-bottom:12px; position:relative; z-index:1; }
.brand-title { color:#fff; font-family:'Manrope',sans-serif; font-size:2.55rem; line-height:1.1; font-weight:800; letter-spacing:-.045em; margin:0; position:relative; z-index:1; }
.brand-subtitle { color:#D6E6EE; font-size:1rem; margin-top:12px; max-width:690px; position:relative; z-index:1; }

h1, h2, h3, h4 { font-family:'Manrope',sans-serif !important; color:var(--navy) !important; letter-spacing:-.035em; }
h1 { font-weight:800 !important; }
h2, h3 { font-weight:750 !important; }
p, .stMarkdown, label { color:var(--ink); }
[data-testid="stCaptionContainer"] p { color:var(--muted); font-size:.84rem; }

/* Main navigation */
[data-testid="stTabs"] { margin-top: .5rem; }
[data-testid="stTabs"] [role="tablist"] {
    gap: 9px; border-bottom: 1px solid #D2DEE7; padding: 0 4px 10px;
}
[data-testid="stTabs"] button[role="tab"] {
    background: rgba(255,255,255,.72); border: 1px solid #D8E3EB;
    border-radius: 12px; padding: 13px 19px; color:#53697B;
    font-weight:750; transition:all .18s ease;
}
[data-testid="stTabs"] button[role="tab"]:hover { border-color:#8CCFC8; color:var(--teal-dark); background:#fff; }
[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(135deg, #0D2A40, #15536A); color:#fff !important;
    border:1px solid #15536A; box-shadow:0 7px 18px rgba(13,42,64,.17);
}
[data-testid="stTabs"] button[aria-selected="true"] p { color:#fff !important; }

/* Cards, metrics and data surfaces */
[data-testid="stMetric"] {
    background:linear-gradient(145deg, #FFFFFF 0%, #F4FAFC 100%);
    border:1px solid #DCE7EE; border-radius:17px; padding:18px 20px;
    box-shadow:0 8px 22px rgba(19,49,71,.065); min-height:112px;
}
[data-testid="stMetricLabel"] { color:var(--muted) !important; font-weight:650; }
[data-testid="stMetricValue"] { color:var(--navy) !important; font-family:'Manrope',sans-serif; font-weight:800; letter-spacing:-.035em; }
[data-testid="stMetricDelta"] { font-weight:650; }
[data-testid="stDataFrame"], [data-testid="stTable"] {
    background:#fff; border:1px solid #DCE6ED; border-radius:15px;
    overflow:hidden; box-shadow:0 6px 18px rgba(19,49,71,.045);
}
[data-testid="stPlotlyChart"] {
    background:rgba(255,255,255,.94); border:1px solid #DCE6ED;
    border-radius:17px; padding:10px; box-shadow:0 7px 20px rgba(19,49,71,.05);
}

/* Form controls */
.stButton > button {
    background:linear-gradient(110deg, #0C8F86, #13B8A7); color:#fff;
    border:0; border-radius:11px; padding:.68rem 1.25rem;
    font-weight:750; box-shadow:0 6px 15px rgba(12,143,134,.19); transition:all .18s ease;
}
.stButton > button:hover { background:linear-gradient(110deg, #08796F, #0C9E91); color:#fff; border:0; transform:translateY(-1px); box-shadow:0 9px 20px rgba(12,143,134,.25); }
.stButton > button:focus { box-shadow:0 0 0 .2rem rgba(18,184,166,.2); }
input, textarea, [data-baseweb="select"] > div {
    border-radius:10px !important;
}
[data-testid="stNumberInput"], [data-testid="stSelectbox"], [data-testid="stSlider"], [data-testid="stRadio"] { margin-bottom:.35rem; }
[data-testid="stAlert"] { border-radius:13px; border:1px solid rgba(20,70,90,.08); }
[data-testid="stExpander"] {
    background:rgba(255,255,255,.94); border:1px solid #D2E0E9; border-radius:14px;
    box-shadow:0 5px 16px rgba(19,49,71,.035);
}
.assessment-card {
    display:flex; align-items:center; justify-content:space-between; gap:20px;
    padding:19px 22px; margin:16px 0 12px; border-radius:16px;
    background:linear-gradient(110deg,#102D43,#15566A);
    border:1px solid rgba(255,255,255,.18);
    box-shadow:0 10px 24px rgba(11,31,51,.14); color:#fff;
}
.assessment-card .eyebrow { color:#8DE9DE; text-transform:uppercase; letter-spacing:.15em; font-size:.68rem; font-weight:800; }
.assessment-card .headline { color:#fff; font-family:'Manrope',sans-serif; font-size:1.12rem; font-weight:800; margin:4px 0; }
.assessment-card .detail { color:#D5E5EC; font-size:.88rem; line-height:1.5; }
.assessment-card .stars { color:#FFD166; font-size:1.45rem; letter-spacing:.12em; white-space:nowrap; font-weight:800; }
@media (max-width: 768px) {
    [data-testid="stMain"] .block-container { padding-left:1rem; padding-right:1rem; }
    .assessment-card { align-items:flex-start; flex-direction:column; }
}
hr { border-color:#D5E1E9 !important; margin:1.6rem 0 !important; }

/* Give section headings a little visual hierarchy */
[data-testid="stVerticalBlock"] > [data-testid="stMarkdownContainer"] h2,
[data-testid="stVerticalBlock"] > [data-testid="stMarkdownContainer"] h3 { margin-top:.35rem; }
@media (max-width: 768px) {
    .block-container { padding-left:1rem; padding-right:1rem; }
    .brand-hero { padding:25px 23px; min-height:180px; }
    .brand-title { font-size:1.85rem; }
    [data-testid="stTabs"] button[role="tab"] { padding:10px 12px; }
}
</style>
<div class="brand-hero">
  <div class="brand-kicker">PERSONAL FINANCE &nbsp; • &nbsp; RESEARCH &nbsp; • &nbsp; PLANNING</div>
  <div class="brand-title">NORTHSTAR <span style="color:#8DE9DE">/</span> Investment Studio</div>
  <div class="brand-subtitle">Make informed decisions with a clearer view of your investments. Plan thoughtfully. Explore confidently.</div>
</div>
""", unsafe_allow_html=True)

# Use a clean, consistent chart theme throughout the application.
px.defaults.template = "plotly_white"

# ---------------------------------------------------------
# STOCK SELECTOR - ORIGINAL FEATURE
# ---------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def download_stock_history(tickers):
    """Download weekly adjusted prices in small batches to reduce Yahoo request failures."""
    frames = []
    for start in range(0, len(tickers), 10):
        batch = list(tickers[start:start + 10])
        try:
            raw = yf.download(
                batch,
                period="3y",
                interval="1wk",
                auto_adjust=True,
                group_by="column",
                progress=False,
                threads=False
            )
        except Exception:
            continue

        if raw is None or raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            level0 = raw.columns.get_level_values(0)
            level1 = raw.columns.get_level_values(1)
            if "Close" in level0:
                close = raw["Close"]
            elif "Close" in level1:
                close = raw.xs("Close", axis=1, level=1)
            else:
                continue
        else:
            if "Close" not in raw.columns:
                continue
            close = raw[["Close"]].copy()
            if len(batch) == 1:
                close.columns = [batch[0]]

        if isinstance(close, pd.Series):
            close = close.to_frame(name=batch[0])
        close.columns = [str(c) for c in close.columns]
        frames.append(close)

    if not frames:
        return pd.DataFrame()

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    prices = prices.sort_index()
    return prices.apply(pd.to_numeric, errors="coerce")


def run_stock_selector():
    st.header("NSE Stock Selector")
    st.write(
        "Builds an illustrative five-stock portfolio from a curated list of "
        "NSE-listed large companies using historical adjusted prices."
    )
    st.info(
        "This is a research and learning tool, not a live buy/sell signal. "
        "The stock list is curated and may not match the latest NIFTY 50 constituents."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        investment = st.number_input(
            "How much do you want to invest? (₹)",
            min_value=1000, max_value=100000000, value=100000,
            step=5000, key="stock_investment_amount"
        )
    with c2:
        risk_level = st.selectbox(
            "Your risk comfort",
            ["Low", "Moderate", "High"], index=1, key="stock_risk_profile"
        )
    with c3:
        horizon = st.selectbox(
            "Investment horizon",
            [1, 3, 5, 7, 10], index=2, format_func=lambda x: f"{x} years",
            key="stock_horizon"
        )

    st.caption(
        "The risk choice changes how strongly the optimiser penalises volatility. "
        "It does not guarantee that the resulting portfolio will stay within a loss limit."
    )

    stocks = [
        "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS",
        "ASIANPAINT.NS", "AXISBANK.NS", "BSE.NS",
        "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
        "BEL.NS", "BHARTIARTL.NS", "CIPLA.NS",
        "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS",
        "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS",
        "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
        "HINDUNILVR.NS", "ICICIBANK.NS", "ITC.NS",
        "INFY.NS", "INDIGO.NS", "JSWSTEEL.NS",
        "JIOFIN.NS", "KOTAKBANK.NS", "LT.NS",
        "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS",
        "NTPC.NS", "NESTLEIND.NS", "ONGC.NS",
        "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS",
        "SHRIRAMFIN.NS", "SBIN.NS", "SUNPHARMA.NS",
        "TCS.NS", "TATACONSUM.NS", "TMPV.NS",
        "TATASTEEL.NS", "TECHM.NS", "TITAN.NS",
        "TRENT.NS", "ULTRACEMCO.NS"
    ]

    if st.button("Find my five-stock portfolio", type="primary", key="optimise_stocks"):
        try:
            with st.spinner("Downloading up to three years of weekly stock prices..."):
                prices = download_stock_history(tuple(stocks))

            if prices.empty:
                st.error(
                    "Market data could not be downloaded. Yahoo Finance may be "
                    "temporarily unavailable or rate-limiting requests. Please try again later."
                )
                return

            prices = prices.resample("W-FRI").last()
            valid_columns = prices.columns[prices.notna().sum() >= 80]
            prices = prices[valid_columns]

            if prices.shape[1] < 5:
                st.error(
                    f"Only {prices.shape[1]} stocks had enough price history. "
                    "The selector needs at least five. Please try again later."
                )
                return

            returns = prices.pct_change(fill_method=None)
            # Remove assets with too many missing weekly observations.
            valid_columns = returns.columns[returns.notna().mean() >= 0.90]
            returns = returns[valid_columns].dropna(how="any")

            if len(returns) < 60 or returns.shape[1] < 5:
                st.error(
                    "There are not enough common weekly observations across the "
                    "available stocks to build a reliable comparison."
                )
                return

            mean_returns = returns.mean() * 52
            covariance = returns.cov() * 52
            individual_risk = returns.std() * np.sqrt(52)
            stock_screen = pd.DataFrame({
                "Historical annual return (%)": mean_returns * 100,
                "Historical annual volatility (%)": individual_risk * 100
            })
            stock_screen["Sharpe ratio"] = (
                stock_screen["Historical annual return (%)"] - 6.0
            ) / stock_screen["Historical annual volatility (%)"].replace(0, np.nan)
            stock_screen = stock_screen.replace([np.inf, -np.inf], np.nan).dropna()

            shortlist = stock_screen.sort_values("Sharpe ratio", ascending=False).head(12)
            shortlist_symbols = shortlist.index.tolist()
            if len(shortlist_symbols) < 5:
                st.error("Fewer than five stocks passed the data-quality checks.")
                return

            # Lower penalty = more return-seeking; higher penalty = more volatility-averse.
            risk_penalty = {"Low": 8.0, "Moderate": 4.0, "High": 1.5}[risk_level]

            def portfolio_risk(weights, cov):
                variance = float(weights @ cov @ weights)
                return np.sqrt(max(variance, 0.0))

            best = None
            tested = 0
            progress = st.progress(0)
            combos = list(combinations(shortlist_symbols, 5))

            for i, combo in enumerate(combos):
                selected_mu = mean_returns.loc[list(combo)].values
                selected_cov = covariance.loc[list(combo), list(combo)].values

                def objective(weights):
                    annual_variance = float(weights @ selected_cov @ weights)
                    expected_return = float(weights @ selected_mu)
                    return risk_penalty * annual_variance - expected_return

                result = minimize(
                    objective,
                    np.ones(5) / 5,
                    method="SLSQP",
                    bounds=[(0.05, 0.60)] * 5,
                    constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
                    options={"maxiter": 300, "ftol": 1e-10}
                )
                tested += 1
                if result.success and np.isfinite(result.x).all():
                    weights = np.clip(result.x, 0, 1)
                    weights = weights / weights.sum()
                    exp_return = float(weights @ selected_mu)
                    risk = portfolio_risk(weights, selected_cov)
                    utility = exp_return - risk_penalty * (risk ** 2)
                    if best is None or utility > best["utility"]:
                        best = {
                            "stocks": list(combo),
                            "weights": weights,
                            "return": exp_return,
                            "risk": risk,
                            "utility": utility
                        }
                progress.progress((i + 1) / len(combos))

            progress.empty()

            if best is None:
                st.error(
                    "The optimiser could not find a valid portfolio from the available "
                    "data. Try again later; no result has been fabricated."
                )
                return

            portfolio = pd.DataFrame({
                "Stock": best["stocks"],
                "Allocation (%)": best["weights"] * 100,
                "Investment amount (₹)": best["weights"] * investment
            }).sort_values("Allocation (%)", ascending=False)

            st.success(f"Portfolio generated using {len(returns)} common weekly observations.")
            st.subheader("Your five-stock allocation")
            st.dataframe(
                portfolio.round(2),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Allocation (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Investment amount (₹)": st.column_config.NumberColumn(format="₹%.0f")
                }
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Historical annualised return", f"{best['return'] * 100:.2f}%")
            m2.metric("Historical annualised volatility", f"{best['risk'] * 100:.2f}%")
            m3.metric("Amount allocated", f"₹{investment:,.0f}")

            # Mechanical value illustration based on the model's historical arithmetic return.
            safe_rate = max(best["return"], -0.95)
            projected = investment * ((1 + safe_rate) ** horizon)
            st.subheader(f"If you invested ₹{investment:,.0f} for {horizon} years")
            st.metric("Illustrative value at the historical return rate", f"₹{projected:,.0f}")
            st.caption(
                "This is a mathematical illustration using the portfolio's historical "
                "annualised average return. It is not a forecast or expected guaranteed "
                "value. Actual outcomes can be lower, including a loss of capital."
            )

            left, right = st.columns(2)
            with left:
                pie = px.pie(
                    portfolio, names="Stock", values="Allocation (%)",
                    title="Portfolio allocation"
                )
                st.plotly_chart(pie, use_container_width=True)
            with right:
                corr = returns[best["stocks"]].corr()
                heatmap = px.imshow(
                    corr, text_auto=".2f", color_continuous_scale="RdBu",
                    zmin=-1, zmax=1, title="Selected stocks – correlation"
                )
                st.plotly_chart(heatmap, use_container_width=True)

            st.subheader("Top stocks from the historical screen")
            st.dataframe(shortlist.round(2), use_container_width=True)

            st.caption(
                f"Screened {len(stock_screen)} stocks and tested {tested} five-stock "
                "combinations. Prices are weekly adjusted prices retrieved from Yahoo "
                "Finance. Annualisation uses 52 weeks and a 6% reference rate for the "
                "screening Sharpe ratio. The curated stock universe may be outdated. "
                "Past returns and volatility are not reliable predictions of future results."
            )

        except Exception as e:
            st.error(f"Stock selector encountered an error: {e}")
            st.info(
                "If this continues, share the full error message. It may be caused by "
                "a temporary Yahoo Finance data issue or a change in its response format."
            )

# ---------------------------------------------------------
# MUTUAL FUND EXPLORER - MILESTONE 1
# ---------------------------------------------------------
def _cagr_from_series(series, years):
    series = series.dropna().sort_index()
    if len(series) < 2:
        return None
    end_date = series.index.max()
    start_date = end_date - pd.DateOffset(years=years)
    period = series[series.index >= start_date]
    if len(period) < 2:
        return None
    actual_years = (period.index[-1] - period.index[0]).days / 365.25
    if actual_years <= 0 or period.iloc[0] <= 0:
        return None
    return ((float(period.iloc[-1]) / float(period.iloc[0])) ** (1 / actual_years) - 1) * 100


def _future_value(amount, annual_rate, years, contribution):
    months = int(years * 12)
    monthly_rate = (1 + annual_rate / 100) ** (1 / 12) - 1
    if contribution == "Lump sum":
        return amount * (1 + annual_rate / 100) ** years, amount
    if monthly_rate == 0:
        return amount * months, amount * months
    # Monthly SIP assumed at the end of each month.
    return amount * (((1 + monthly_rate) ** months - 1) / monthly_rate), amount * months


def run_mutual_fund_explorer():
    st.header("Mutual Fund Investment Calculator")
    st.write(
        "Search for an Indian mutual fund, review its historical performance, "
        "and estimate what an investment could become. No file uploads required."
    )
    st.info(
        "Data is retrieved from an independent NAV aggregator and should be "
        "verified with the AMC/AMFI before investing. Historical returns are "
        "not guaranteed future returns."
    )

    query = st.text_input(
        "Search mutual fund",
        placeholder="e.g. Parag Parikh Flexi Cap",
        key="mf_auto_search"
    )
    if not query or len(query.strip()) < 3:
        st.caption("Enter at least 3 letters of a fund name to search.")
        return

    try:
        with st.spinner("Searching mutual fund schemes..."):
            matches = search_mfnav_schemes(query)
        if not matches:
            st.warning("No matching schemes found. Try another search.")
            return

        labels = {
            f"{item.get('scheme_name', 'Unknown')} | {item.get('plan_type', '')} | Code: {item.get('scheme_code')}": item
            for item in matches if item.get("scheme_code")
        }
        if not labels:
            st.warning("The search provider did not return usable scheme details.")
            return

        chosen_label = st.selectbox("Choose the exact scheme", list(labels.keys()), key="mf_auto_scheme")
        chosen = labels[chosen_label]
        st.caption("Check that you select the correct plan and option (for example, Direct Plan – Growth).")

        if st.button("Analyse this mutual fund", key="load_mf_auto_nav"):
            with st.spinner("Loading historical NAV..."):
                history = get_mfnav_history(chosen["scheme_code"], years=10)
            if history.empty:
                st.error("No historical NAV data was returned for this scheme.")
                st.session_state.pop("mf_auto_loaded_code", None)
            else:
                st.session_state["mf_auto_loaded_code"] = chosen["scheme_code"]
                st.session_state["mf_auto_loaded_data"] = history
                st.session_state["mf_auto_loaded_name"] = chosen.get("scheme_name", chosen_label)

        if st.session_state.get("mf_auto_loaded_code") != chosen["scheme_code"]:
            st.caption("Click **Analyse this mutual fund** to load its performance.")
            return

        history = st.session_state.get("mf_auto_loaded_data")
        fund_name = st.session_state.get("mf_auto_loaded_name", chosen.get("scheme_name", "Selected fund"))
        if history is None or history.empty:
            st.warning("Historical data is not available. Please try again.")
            return

        series = history.set_index("Date")["NAV"].astype(float).sort_index()
        st.subheader(fund_name)
        c1, c2, c3 = st.columns(3)
        for col, years in zip([c1, c2, c3], [1, 3, 5]):
            value = _cagr_from_series(series, years)
            col.metric(f"{years}-year historical CAGR", f"{value:.2f}%" if value is not None else "Not enough data")

        chart_data = history.copy()
        fig = px.line(chart_data, x="Date", y="NAV", title="Historical NAV movement")
        fig.update_layout(xaxis_title="Date", yaxis_title="NAV (₹)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "NAV is the per-unit value of the fund, not the return percentage. "
            "Use the CAGR figures above to understand historical growth."
        )

        st.divider()
        st.subheader("What if I invest in this fund?")
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Investment amount (₹)", min_value=500, max_value=100000000,
                                     value=100000, step=5000, key="mf_calc_amount")
            contribution = st.radio("Investment type", ["Lump sum", "Monthly SIP"],
                                    horizontal=True, key="mf_calc_type")
        with col2:
            horizon = st.slider("How long will you stay invested?", 1, 30, 5, key="mf_calc_horizon")
            basis = st.selectbox("Use which past performance as the illustration?",
                                  ["5-year CAGR", "3-year CAGR", "1-year CAGR"], key="mf_calc_basis")

        years = {"5-year CAGR": 5, "3-year CAGR": 3, "1-year CAGR": 1}[basis]
        historical_rate = _cagr_from_series(series, years)
        if historical_rate is None:
            st.warning(f"This scheme does not have enough data for its {years}-year CAGR. Choose a shorter period.")
            return

        # A transparent range around the selected historical CAGR, not a forecast.
        base_rate = float(historical_rate)
        low_rate = max(-20.0, base_rate - 3.0)
        high_rate = min(30.0, base_rate + 3.0)
        low_value, invested = _future_value(amount, low_rate, horizon, contribution)
        base_value, _ = _future_value(amount, base_rate, horizon, contribution)
        high_value, _ = _future_value(amount, high_rate, horizon, contribution)

        st.write(f"Illustration uses the fund's historical {years}-year CAGR of **{base_rate:.2f}%**.")
        a, b, c = st.columns(3)
        a.metric("Lower scenario", f"₹{low_value:,.0f}")
        b.metric("At historical CAGR", f"₹{base_value:,.0f}")
        c.metric("Higher scenario", f"₹{high_value:,.0f}")
        st.metric("Total amount you would invest", f"₹{invested:,.0f}")
        st.caption(
            f"The lower and higher scenarios use {low_rate:.2f}% and {high_rate:.2f}% "
            "annual returns (3 percentage points below/above the selected historical CAGR). "
            "They are sensitivity illustrations, not confidence intervals or forecasts. "
            "SIP calculations assume deposits at each month-end. Taxes, expense ratio changes, "
            "exit load and inflation are not included."
        )
        if base_rate < 0:
            st.warning("The selected historical period had a negative CAGR. Past performance can change and losses are possible.")
        st.subheader("Historical NAV data")
        with st.expander("View recent NAV records"):
            st.dataframe(history.tail(15).sort_values("Date", ascending=False), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Could not retrieve mutual fund information right now: {e}")
        st.caption("The external data provider may be temporarily unavailable. No upload is required.")

def run_gold_etf_explorer():
    st.header("Gold ETF Investment Calculator")
    st.write(
        "Choose an Indian Gold ETF, automatically load its available market-price history, "
        "and estimate a possible investment value. No CSV upload required."
    )
    etfs = {
        "Nippon India ETF Gold BeES": "GOLDBEES.NS",
        "HDFC Gold ETF": "HDFCGOLD.NS",
        "SBI Gold ETF": "SBIGOLD.NS",
        "Kotak Gold ETF": "GOLD1.NS",
        "Axis Gold ETF": "AXISGOLD.NS",
        "ICICI Prudential Gold ETF": "GOLDIETF.NS"
    }
    selected_name = st.selectbox("Select Gold ETF", list(etfs.keys()), key="gold_auto_choice")
    ticker = etfs[selected_name]
    st.caption(f"Market data symbol: {ticker} · Source: Yahoo Finance via yfinance. Availability may vary.")

    if st.button("Load ETF performance", key="load_gold_history"):
        with st.spinner("Downloading ETF price history..."):
            try:
                data = yf.download(ticker, period="10y", auto_adjust=True, progress=False)
                if data.empty:
                    st.error("No market data was returned for this ETF. Try another ETF.")
                    st.session_state.pop("gold_auto_data", None)
                else:
                    prices = data["Close"]
                    if isinstance(prices, pd.DataFrame):
                        prices = prices.iloc[:, 0]
                    prices = prices.dropna()
                    prices.index = pd.to_datetime(prices.index)
                    st.session_state["gold_auto_data"] = prices
                    st.session_state["gold_auto_ticker"] = ticker
                    st.session_state["gold_auto_name"] = selected_name
            except Exception as e:
                st.error(f"Could not download ETF prices: {e}")

    if st.session_state.get("gold_auto_ticker") != ticker:
        st.caption("Click **Load ETF performance** to fetch the latest available history.")
        return
    prices = st.session_state.get("gold_auto_data")
    if prices is None or prices.empty:
        st.warning("No price history is available for the selected ETF.")
        return

    c1, c2, c3 = st.columns(3)
    for col, years in zip([c1, c2, c3], [1, 3, 5]):
        value = _cagr_from_series(prices, years)
        col.metric(f"{years}-year CAGR", f"{value:.2f}%" if value is not None else "Not enough data")

    chart = px.line(x=prices.index, y=prices.values, title=f"{selected_name} – Historical market price")
    chart.update_layout(xaxis_title="Date", yaxis_title="Price (₹)")
    st.plotly_chart(chart, use_container_width=True)
    st.caption("ETF market price can differ from NAV. Returns can be affected by tracking error, expenses, liquidity and bid–ask spreads.")

    st.divider()
    st.subheader("What if I invest in this Gold ETF?")
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("Investment amount (₹)", min_value=500, max_value=100000000,
                                 value=100000, step=5000, key="gold_calc_amount")
        contribution = st.radio("Investment type", ["Lump sum", "Monthly SIP"],
                                horizontal=True, key="gold_calc_type")
    with col2:
        horizon = st.slider("Investment horizon (years)", 1, 30, 5, key="gold_calc_horizon")
        basis = st.selectbox("Historical return period", ["5-year CAGR", "3-year CAGR", "1-year CAGR"],
                             key="gold_calc_basis")

    years = {"5-year CAGR": 5, "3-year CAGR": 3, "1-year CAGR": 1}[basis]
    rate = _cagr_from_series(prices, years)
    if rate is None:
        st.warning("Not enough price history for this period. Choose a shorter period.")
        return
    low_rate, high_rate = rate - 3, rate + 3
    low, invested = _future_value(amount, low_rate, horizon, contribution)
    base, _ = _future_value(amount, rate, horizon, contribution)
    high, _ = _future_value(amount, high_rate, horizon, contribution)
    st.write(f"Historical {years}-year CAGR used for the central illustration: **{rate:.2f}%**.")
    a, b, c = st.columns(3)
    a.metric("Lower scenario", f"₹{low:,.0f}")
    b.metric("At historical CAGR", f"₹{base:,.0f}")
    c.metric("Higher scenario", f"₹{high:,.0f}")
    st.metric("Total amount invested", f"₹{invested:,.0f}")
    st.caption(
        f"Scenarios assume {low_rate:.2f}%, {rate:.2f}% and {high_rate:.2f}% annual returns. "
        "These are mechanical illustrations based on historical performance, not forecasts. "
        "Gold can fall in value and does not generate interest or dividends."
    )

def run_multi_asset_builder():
    st.header("Multi-Asset Portfolio Builder")
    st.write(
        "Build a simple allocation across equity mutual funds, debt mutual funds and gold. "
        "Enter percentages and see an illustrative future value. No files or data uploads."
    )
    amount = st.number_input("Investment amount (₹)", min_value=1000, max_value=100000000,
                             value=100000, step=5000, key="multi_amount")
    contribution = st.radio("Investment type", ["Lump sum", "Monthly SIP"],
                            horizontal=True, key="multi_type")
    horizon = st.slider("Investment horizon (years)", 1, 30, 5, key="multi_horizon")
    st.caption("Set allocations so they add up to 100%.")
    c1, c2, c3 = st.columns(3)
    with c1:
        equity = st.number_input("Equity mutual funds (%)", 0, 100, 50, key="multi_equity")
    with c2:
        debt = st.number_input("Debt mutual funds (%)", 0, 100, 35, key="multi_debt")
    with c3:
        gold = st.number_input("Gold ETF (%)", 0, 100, 15, key="multi_gold")

    total = equity + debt + gold
    if total != 100:
        st.error(f"Your allocation currently totals {total}%. Please make it exactly 100%.")
        return

    assumptions = {"equity": 10.0, "debt": 6.5, "gold": 7.0}
    weighted_rate = (equity * assumptions["equity"] +
                     debt * assumptions["debt"] +
                     gold * assumptions["gold"]) / 100
    st.subheader("Your allocation")
    alloc = pd.DataFrame({
        "Asset class": ["Equity mutual funds", "Debt mutual funds", "Gold ETF"],
        "Allocation (%)": [equity, debt, gold],
        "Amount per contribution (₹)": [amount * equity / 100, amount * debt / 100, amount * gold / 100]
    })
    st.dataframe(alloc, use_container_width=True, hide_index=True)
    value, invested = _future_value(amount, weighted_rate, horizon, contribution)
    st.metric("Illustrative annual return assumption", f"{weighted_rate:.2f}%")
    st.metric("Illustrative future value", f"₹{value:,.0f}")
    st.metric("Total amount invested", f"₹{invested:,.0f}")
    fig = px.pie(alloc, names="Asset class", values="Allocation (%)", title="Your portfolio allocation")
    st.plotly_chart(fig, use_container_width=True)
    st.warning(
        "The return assumptions (equity 10%, debt 6.5%, gold 7%) are fixed planning "
        "inputs, not live forecasts or fund-specific expected returns. Actual returns "
        "can be negative and may differ materially. This tool does not select or recommend "
        "individual schemes."
    )

def run_simple_investment_planner():
    st.header("Simple Investment Planner")
    st.write(
        "Enter your amount, risk comfort, return target and time horizon. "
        "The planner will show an illustrative asset allocation and a possible "
        "range of future values."
    )

    left, right = st.columns(2)
    with left:
        amount = st.number_input(
            "Investment amount (₹)",
            min_value=1000,
            max_value=100000000,
            value=100000,
            step=5000,
            key="planner_amount"
        )
        contribution = st.radio(
            "How will you invest?",
            ["Lump sum", "Monthly SIP"],
            horizontal=True,
            key="planner_contribution"
        )
        risk_level = st.selectbox(
            "How much risk can you tolerate?",
            ["Low", "Moderate", "High"],
            index=1,
            key="planner_risk"
        )
    with right:
        target_return = st.slider(
            "Your target annual return (%)",
            min_value=0,
            max_value=150,
            value=12,
            step=1,
            key="planner_target"
        )
        horizon = st.slider(
            "Investment horizon (years)",
            min_value=1,
            max_value=30,
            value=5,
            key="planner_horizon"
        )

    # Illustrative long-term planning assumptions, not forecasts.
    allocation_profiles = {
        "Low": [
            ("Diversified equity mutual funds", 20, 9.0, 11.0,
             "Broad-market index or diversified equity funds"),
            ("Debt mutual funds", 60, 6.0, 7.0,
             "High-quality short-duration or target-maturity debt funds"),
            ("Gold ETF", 10, 6.0, 8.0,
             "A liquid, physically backed Gold ETF"),
            ("Liquid / money-market allocation", 10, 4.0, 5.0,
             "Liquid fund or suitable cash equivalent")
        ],
        "Moderate": [
            ("Diversified equity mutual funds", 50, 10.0, 12.0,
             "Broad-market index or diversified equity funds"),
            ("Debt mutual funds", 35, 6.0, 7.0,
             "High-quality short-duration or target-maturity debt funds"),
            ("Gold ETF", 10, 6.0, 8.0,
             "A liquid, physically backed Gold ETF"),
            ("Liquid / money-market allocation", 5, 4.0, 5.0,
             "Liquid fund or suitable cash equivalent")
        ],
        "High": [
            ("Diversified equity mutual funds", 75, 10.0, 12.0,
             "Broad-market index or diversified equity funds"),
            ("Debt mutual funds", 10, 6.0, 7.0,
             "High-quality short-duration or target-maturity debt funds"),
            ("Gold ETF", 10, 6.0, 8.0,
             "A liquid, physically backed Gold ETF"),
            ("Liquid / money-market allocation", 5, 4.0, 5.0,
             "Liquid fund or suitable cash equivalent")
        ]
    }

    profile = allocation_profiles[risk_level]
    low_return = sum(row[1] * row[2] for row in profile) / 100
    high_return = sum(row[1] * row[3] for row in profile) / 100

    st.divider()
    st.subheader("Your illustrative investment plan")
    st.caption(
        f"{risk_level} risk profile · {horizon}-year horizon · "
        f"{contribution}"
    )

    allocation = pd.DataFrame([
        {
            "Where the money goes": row[0],
            "Allocation (%)": row[1],
            "Amount (₹)": amount * row[1] / 100,
            "What to look for": row[4]
        }
        for row in profile
    ])
    st.dataframe(
        allocation,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Amount (₹)": st.column_config.NumberColumn(format="₹%.0f")
        }
    )

    st.subheader("What could the investment become?")
    periods = int(horizon * 12)
    monthly_low = (1 + low_return / 100) ** (1 / 12) - 1
    monthly_high = (1 + high_return / 100) ** (1 / 12) - 1

    if contribution == "Lump sum":
        projected_low = amount * (1 + low_return / 100) ** horizon
        projected_high = amount * (1 + high_return / 100) ** horizon
        invested_total = amount
        st.write(f"Starting investment: **₹{amount:,.0f}**")
    else:
        projected_low = amount * (((1 + monthly_low) ** periods - 1) / monthly_low)
        projected_high = amount * (((1 + monthly_high) ** periods - 1) / monthly_high)
        invested_total = amount * periods
        st.write(f"Monthly investment: **₹{amount:,.0f}**")
        st.write(f"Total amount invested: **₹{invested_total:,.0f}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Illustrative annual return range", f"{low_return:.1f}%–{high_return:.1f}%")
    c2.metric("Possible value – lower estimate", f"₹{projected_low:,.0f}")
    c3.metric("Possible value – upper estimate", f"₹{projected_high:,.0f}")

    if target_return > high_return:
        target_gap = target_return - high_return
        st.warning(
            f"Your target of {target_return}% is {target_gap:.1f} percentage points "
            f"above this profile's illustrative upper estimate of {high_return:.1f}%. "
            "A High-risk profile means the investment value may rise and fall more sharply; "
            "it does not mean the model can produce or promise your target. "
            "This planner does not calculate a strategy capable of achieving very high "
            "targets such as 50% or 120%."
        )
        st.caption(
            "The return range comes from the fixed assumptions shown in this planner. "
            "It is an illustration, not a forecast, probability range or maximum possible market return."
        )
    elif target_return > low_return:
        st.info(
            "Your target falls within the illustrative range, but actual returns "
            "may be lower or negative over some periods."
        )
    else:
        st.success(
            "Your target is at or below this profile's illustrative return range. "
            "This does not mean the target will be achieved."
        )

    # A transparent plan-alignment signal, not a rating of any fund or guarantee.
    if target_return > high_return:
        fit_title = "Stretch target — review the return expectation"
        fit_detail = (
            f"Your {target_return}% target is above the model's illustrative range "
            f"({low_return:.1f}%–{high_return:.1f}%). The selected risk profile does not "
            "support that estimate. Higher risk can also mean larger losses; it does not "
            "automatically create higher returns."
        )
        fit_stars = "★★☆☆☆"
    elif horizon <= 3 and risk_level != "Low":
        fit_title = "Caution — short horizon with market risk"
        fit_detail = (
            "A short holding period can expose an equity-heavy portfolio to "
            "losses when you need the money. Consider whether the timing is flexible."
        )
        fit_stars = "★★☆☆☆"
    else:
        fit_title = "Reasonable plan alignment"
        fit_detail = (
            "Your target is not above this profile's illustrative range and the "
            "selected risk and time horizon are not triggering the model's caution. "
            "This is a planning-fit signal, not a judgement that an investment is safe or suitable."
        )
        fit_stars = "★★★★☆"

    st.markdown(
        f"""
        <div class="assessment-card">
          <div>
            <div class="eyebrow">Northstar plan-fit indicator</div>
            <div class="headline">{fit_title}</div>
            <div class="detail">{fit_detail}</div>
          </div>
          <div class="stars" aria-label="Plan alignment indicator">{fit_stars}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.caption("The stars indicate alignment between your inputs and this calculator's assumptions. They do not rate a security, fund, or guarantee returns.")

    st.subheader("Understand the risk")
    if risk_level == "Low":
        st.write(
            "This mix prioritises debt and liquid investments. It can still lose "
            "value due to interest-rate, credit and inflation risks."
        )
    elif risk_level == "Moderate":
        st.write(
            "This mix balances diversified equity with debt and a small gold "
            "allocation. Equity values can fall sharply, including over multi-year periods."
        )
    else:
        st.write(
            "This mix relies heavily on equity. It has higher potential growth "
            "but can experience substantial temporary and permanent losses."
        )

    if horizon <= 3 and risk_level != "Low":
        st.warning(
            "A short horizon and market-linked investments can be a difficult "
            "combination. Consider whether you can delay withdrawals if markets fall."
        )

    st.caption(
        "How the estimate is calculated: each risk profile has a preset mix of equity, "
        "debt, gold and liquid investments. The model applies an illustrative return "
        "range to each category and combines them using the portfolio percentages. "
        "Choosing High increases the equity allocation, but it does not guarantee a "
        "higher return. SIP assumes contributions at the end of each month. Values "
        "exclude taxes, fund expenses, exit loads and inflation. Returns are not "
        "guaranteed; actual results can be lower or negative. This is an educational "
        "illustration, not a personalised regulated investment recommendation."
    )


# ---------------------------------------------------------
# APP NAVIGATION
# ---------------------------------------------------------
planner_tab, advanced_tab = st.tabs([
    "✨ Simple Investment Planner",
    "🛠️ Advanced Research Tools"
])

with planner_tab:
    run_simple_investment_planner()

with advanced_tab:
    st.subheader("Advanced research tools")
    st.caption(
        "Explore stock screening, mutual fund performance, Gold ETF returns and simple multi-asset projections. No file uploads are needed."
    )


    stock_tab, mutual_fund_tab, gold_etf_tab, multi_asset_tab = st.tabs([
        "▥ Stock Selector",
        "▤ Mutual Fund Explorer",
        "◈ Gold ETF Explorer",
        "✣ Multi-Asset Builder"
    ])

    with stock_tab:
        run_stock_selector()

    with mutual_fund_tab:
        run_mutual_fund_explorer()

    with gold_etf_tab:
        run_gold_etf_explorer()

    with multi_asset_tab:
        run_multi_asset_builder()

st.divider()
st.caption(
    "Educational research tool only. It is not investment advice. "
    "Historical performance does not guarantee future results. "
    "Verify data quality, source permissions, scheme details, and all calculations "
    "before relying on any output."
)
