
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from itertools import combinations
from scipy.optimize import minimize

# PAGE SETTINGS
st.set_page_config(
    page_title="NSE Smart Stock Selector",
    layout="wide"
)

st.title("NSE Smart Stock Selector")
st.subheader("NIFTY 50 Portfolio Optimisation")

# INVESTMENT INPUTS
st.sidebar.header("Investment Preferences")

target = st.sidebar.number_input(
    "Expected Annual Return (%)", 1.0, 50.0, 15.0
)

risk_limit = st.sidebar.number_input(
    "Maximum Annual Risk (%)", 1.0, 60.0, 16.0
)

investment = st.sidebar.number_input(
    "Investment Amount (₹)", 1000, 10000000, 100000,
    step=10000
)

# RISK-FREE RATE ASSUMPTION FOR SCREENING
risk_free = 6.0

# NIFTY 50 STOCK UNIVERSE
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

# MAIN APPLICATION
if st.button("Optimise My Portfolio"):

    with st.spinner("Downloading and analysing NIFTY 50 data..."):

        try:

            # DOWNLOAD TWO YEARS OF DATA
            data = yf.download(
                stocks,
                period="2y",
                auto_adjust=True,
                progress=False,
                threads=True
            )

            if data.empty:
                st.error("Unable to download market data.")
                st.stop()

            prices = data["Close"]

            # REMOVE STOCKS WITH INSUFFICIENT DATA
            prices = prices.dropna(axis=1, thresh=200)

            daily_returns = prices.pct_change().dropna(how="all")

            # REMOVE INCOMPLETE DATA
            daily_returns = daily_returns.dropna(axis=1)

            if len(daily_returns.columns) < 5:
                st.error("Insufficient stock data for optimisation.")
                st.stop()

            # ANNUALISED RETURNS AND RISK
            mean_returns = daily_returns.mean() * 252
            covariance = daily_returns.cov() * 252
            correlation = daily_returns.corr()

            # INDIVIDUAL STOCK SCREENING
            individual_risk = daily_returns.std() * np.sqrt(252)

            stock_screen = pd.DataFrame({
                "Annual Return (%)": mean_returns * 100,
                "Annual Risk (%)": individual_risk * 100
            })

            stock_screen["Sharpe Ratio"] = (
                (stock_screen["Annual Return (%)"] - risk_free)
                / stock_screen["Annual Risk (%)"]
            )

            # SELECT TOP 12 STOCKS
            stock_screen = stock_screen.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            shortlist = stock_screen.sort_values(
                "Sharpe Ratio", ascending=False
            ).head(12)

            shortlisted_stocks = shortlist.index.tolist()

            if len(shortlisted_stocks) < 5:
                st.error("Less than five suitable stocks available.")
                st.stop()

            # DISPLAY SCREENING RESULTS
            st.header("NIFTY 50 Stock Screening")

            st.write(
                "The following 12 stocks have the highest "
                "historical individual Sharpe ratios."
            )

            st.dataframe(
                shortlist.round(2),
                use_container_width=True
            )

            # PORTFOLIO RISK FUNCTION
            def portfolio_risk(weights, cov):
                return np.sqrt(weights @ cov @ weights)

            target_decimal = target / 100
            risk_decimal = risk_limit / 100

            # SEARCH FIVE-STOCK COMBINATIONS
            candidates = []

            combinations_to_test = list(
                combinations(shortlisted_stocks, 5)
            )

            progress = st.progress(0)

            for number, combo in enumerate(combinations_to_test):

                selected_returns = mean_returns.loc[
                    list(combo)
                ].values

                selected_cov = covariance.loc[
                    list(combo), list(combo)
                ].values

                def objective(w):
                    return portfolio_risk(w, selected_cov) ** 2

                constraints = [
                    {
                        "type": "eq",
                        "fun": lambda w: np.sum(w) - 1
                    },
                    {
                        "type": "ineq",
                        "fun": lambda w: np.dot(
                            w, selected_returns
                        ) - target_decimal
                    }
                ]

                result = minimize(
                    objective,
                    np.ones(5) / 5,
                    method="SLSQP",
                    bounds=[(0.01, 0.92)] * 5,
                    constraints=constraints
                )

                if result.success:

                    weights = result.x

                    portfolio_return = np.dot(
                        weights, selected_returns
                    )

                    portfolio_volatility = portfolio_risk(
                        weights, selected_cov
                    )

                    candidates.append({
                        "stocks": list(combo),
                        "weights": weights,
                        "return": portfolio_return,
                        "risk": portfolio_volatility
                    })

                progress.progress(
                    (number + 1) / len(combinations_to_test)
                )

            progress.empty()

            # PORTFOLIO RESULTS
            st.header("Portfolio Results")

            st.write(
                f"Tested {len(combinations_to_test)} "
                "five-stock combinations."
            )

            if not candidates:
                st.error(
                    "No five-stock combination could achieve "
                    "your expected return. Try lowering your "
                    "return requirement."
                )
                st.stop()

            suitable = [
                p for p in candidates
                if p["risk"] <= risk_decimal
            ]

            if suitable:

                best = min(
                    suitable,
                    key=lambda p: p["risk"]
                )

                st.success(
                    "Portfolio meets both your investment requirements!"
                )

            else:

                best = min(
                    candidates,
                    key=lambda p: p["risk"]
                )

                st.warning(
                    "Return requirement achieved, but risk "
                    "exceeds your maximum permitted level."
                )

            # FIVE SELECTED STOCKS
            portfolio = pd.DataFrame({
                "Stock": best["stocks"],
                "Investment Weight (%)": best["weights"] * 100,
                "Investment Amount (₹)": best["weights"] * investment
            })

            st.subheader("Your Selected Five Stocks")

            st.dataframe(
                portfolio.round(2),
                use_container_width=True,
                hide_index=True
            )

            # KEY METRICS
            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Expected Portfolio Return",
                f"{best['return'] * 100:.2f}%"
            )

            col2.metric(
                "Expected Portfolio Risk",
                f"{best['risk'] * 100:.2f}%"
            )

            col3.metric(
                "Investment Amount",
                f"₹{investment:,.0f}"
            )

            # PORTFOLIO ALLOCATION
            st.header("Investment Allocation")

            fig1 = px.pie(
                portfolio,
                names="Stock",
                values="Investment Weight (%)",
                title="Portfolio Allocation"
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

            # CORRELATION MATRIX
            st.header("Stock Correlation Matrix")

            selected_corr = correlation.loc[
                best["stocks"], best["stocks"]
            ]

            fig2 = px.imshow(
                selected_corr,
                text_auto=".2f",
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
                title="Selected Stock Correlation"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            # EFFICIENT FRONTIER
            st.header("Efficient Frontier")

            selected_returns = mean_returns.loc[
                best["stocks"]
            ].values

            selected_cov = covariance.loc[
                best["stocks"], best["stocks"]
            ].values

            # MINIMUM VARIANCE PORTFOLIO
            min_result = minimize(
                lambda w: portfolio_risk(w, selected_cov) ** 2,
                np.ones(5) / 5,
                method="SLSQP",
                bounds=[(0.01, 0.92)] * 5,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda w: np.sum(w) - 1
                    }
                ]
            )

            if min_result.success:

                min_weights = min_result.x

                min_return = np.dot(
                    min_weights, selected_returns
                )

                # MAXIMUM FEASIBLE RETURN
                max_weights = np.ones(5) * 0.01
                remaining = 1 - np.sum(max_weights)

                for i in np.argsort(selected_returns)[::-1]:

                    addition = min(
                        remaining,
                        0.92 - max_weights[i]
                    )

                    max_weights[i] += addition
                    remaining -= addition

                    if remaining < 1e-9:
                        break

                max_return = np.dot(
                    max_weights, selected_returns
                )

                frontier_points = []

                for required_return in np.linspace(
                    min_return, max_return, 35
                ):

                    constraints = [
                        {
                            "type": "eq",
                            "fun": lambda w: np.sum(w) - 1
                        },
                        {
                            "type": "eq",
                            "fun": lambda w, r=required_return:
                            np.dot(w, selected_returns) - r
                        }
                    ]

                    result = minimize(
                        lambda w: portfolio_risk(
                            w, selected_cov
                        ) ** 2,
                        min_weights.copy(),
                        method="SLSQP",
                        bounds=[(0.01, 0.92)] * 5,
                        constraints=constraints,
                        options={"maxiter": 500}
                    )

                    if result.success:

                        frontier_points.append({
                            "Risk (%)": portfolio_risk(
                                result.x, selected_cov
                            ) * 100,
                            "Return (%)": np.dot(
                                result.x, selected_returns
                            ) * 100
                        })

                if frontier_points:

                    frontier = pd.DataFrame(frontier_points)

                    fig3 = go.Figure()

                    fig3.add_trace(go.Scatter(
                        x=frontier["Risk (%)"],
                        y=frontier["Return (%)"],
                        mode="lines+markers",
                        name="Efficient Frontier"
                    ))

                    fig3.add_trace(go.Scatter(
                        x=[best["risk"] * 100],
                        y=[best["return"] * 100],
                        mode="markers",
                        marker=dict(
                            size=17,
                            symbol="star",
                            color="red"
                        ),
                        name="Selected Portfolio"
                    ))

                    fig3.update_layout(
                        title="Risk vs Expected Return",
                        xaxis_title="Annual Portfolio Risk (%)",
                        yaxis_title="Expected Annual Return (%)"
                    )

                    st.plotly_chart(
                        fig3,
                        use_container_width=True
                    )

            # FINAL ASSESSMENT
            st.header("Portfolio Assessment")

            if best["risk"] <= risk_decimal:

                st.success(
                    "Portfolio meets both investment constraints."
                )

            else:

                st.warning(
                    "Portfolio exceeds your maximum risk requirement."
                )

            st.caption(
                "Historical data is used for all estimates. "
                "The screening assumes a 6% risk-free rate. "
                "Past performance does not guarantee future returns. "
                "This is an educational research application."
            )

        except Exception as e:

            st.error(f"Application Error: {e}")
