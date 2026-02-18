# --- Imports ---
# os: lets us read environment variables (like our API key)
# requests: makes HTTP calls to external APIs (Polygon.io)
# numpy: math library we use for beta calculation (covariance, etc.)
# datetime/timedelta: handles dates so we can calculate "1 year ago"
# flask stuff: Flask is the web framework, render_template serves HTML,
#   jsonify converts Python dicts to JSON responses, request reads query params
# dotenv: loads our .env file so API keys stay out of source code
import os
import requests
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv

# Read the .env file and put its values into environment variables
# This way we never hardcode secrets into our code
load_dotenv()

# Create the Flask application instance -- this is the core object
# that handles routing, serving pages, etc.
app = Flask(__name__)

# Pull our Polygon.io API key from environment variables
# BASE is the root URL every API call starts with
API_KEY = os.getenv("Massive_API")
BASE = "https://api.massive.com"


def fetch_metrics(ticker):
    """
    The main workhorse function. Takes a stock ticker string (like "AAPL"),
    hits 4 different Polygon.io API endpoints, crunches the numbers,
    and returns a dictionary with all the metrics + chart data.
    """

    # Normalize the ticker -- uppercase and strip whitespace so "aapl " becomes "AAPL"
    ticker = ticker.upper().strip()

    # Base params that every API call needs (authentication)
    params = {"apiKey": API_KEY}

    # Build the date range: today and exactly 1 year ago
    # strftime formats a datetime object into a string like "2026-02-17"
    today = datetime.now().strftime("%Y-%m-%d")
    one_year_ago = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

    # Extended params for the aggregate (price bar) endpoints
    # {**params} is "spread" syntax -- it copies all key/value pairs from params
    # into this new dict, then we add more keys on top
    # "adjusted": accounts for stock splits, "sort": oldest first, "limit": max results
    agg_params = {**params, "adjusted": "true", "sort": "asc", "limit": 50000}

    # --- API CALL 1: Ticker Details ---
    # This endpoint gives us company info including market cap
    # We send a GET request and call .json() to parse the response into a Python dict
    details_resp = requests.get(f"{BASE}/v3/reference/tickers/{ticker}", params=params)
    details = details_resp.json()

    # If the API didn't return a "results" key, the ticker doesn't exist
    # We return early with an error dict -- the route handler checks for this
    if "results" not in details:
        return {"error": f"Unknown ticker: {ticker}"}

    # --- API CALL 2: Daily Price Bars for the Ticker ---
    # "range/1/day" means 1-day bars (daily candles)
    # Each bar has: o(pen), h(igh), l(ow), c(lose), v(olume), t(imestamp)
    # .get("results", []) safely returns an empty list if the key is missing
    ticker_bars = requests.get(
        f"{BASE}/v2/aggs/ticker/{ticker}/range/1/day/{one_year_ago}/{today}",
        params=agg_params,
    ).json().get("results", [])

    # No bars means no trading data exists for this ticker
    if not ticker_bars:
        return {"error": f"No price data available for {ticker}"}

    # --- API CALL 3: Daily Price Bars for SPY (S&P 500 ETF) ---
    # We need SPY data to calculate beta -- beta measures how much
    # a stock moves relative to the overall market
    spy_bars = requests.get(
        f"{BASE}/v2/aggs/ticker/SPY/range/1/day/{one_year_ago}/{today}",
        params=agg_params,
    ).json().get("results", [])

    # --- API CALL 4: Quarterly Financial Statements ---
    # We get the last 4 quarters to calculate trailing-twelve-month (TTM) EPS
    # "order": "desc" gives us most recent quarter first
    financials = requests.get(f"{BASE}/vX/reference/financials", params={
        **params, "ticker": ticker, "limit": 4, "timeframe": "quarterly", "order": "desc",
    }).json().get("results", [])

    # --- COMPUTE METRICS ---

    # The last bar in the list is the most recent trading day
    # "c" = closing price, "v" = volume (number of shares traded)
    last_bar = ticker_bars[-1]
    price = last_bar["c"]
    volume = last_bar["v"]

    # Market cap comes from the ticker details response
    # .get() returns None if the key doesn't exist (safer than ["market_cap"])
    market_cap = details["results"].get("market_cap")

    # 52-week high/low: scan every bar's high and low price
    # max() with a generator expression finds the highest "h" value across all bars
    high_52w = max(bar["h"] for bar in ticker_bars)
    low_52w = min(bar["l"] for bar in ticker_bars)

    # --- BETA CALCULATION ---
    # Beta = covariance(stock returns, market returns) / variance(market returns)
    # A beta of 1.0 means the stock moves exactly with the market
    # > 1.0 means more volatile than the market, < 1.0 means less volatile
    beta = None
    if len(spy_bars) > 1 and len(ticker_bars) > 1:
        # Both datasets might have slightly different lengths, so we
        # trim to the shorter one to keep arrays aligned
        min_len = min(len(ticker_bars), len(spy_bars))

        # Extract just the closing prices into simple lists
        ticker_closes = [b["c"] for b in ticker_bars[:min_len]]
        spy_closes = [b["c"] for b in spy_bars[:min_len]]

        # np.diff computes day-over-day changes: [200, 205, 210] -> [5, 5]
        # Dividing by the previous day's price converts to percentage returns
        # e.g., a $5 move on a $200 stock = 2.5% return
        ticker_returns = np.diff(ticker_closes) / ticker_closes[:-1]
        spy_returns = np.diff(spy_closes) / spy_closes[:-1]

        # np.cov returns a 2x2 covariance matrix:
        #   [[var(ticker), cov(ticker,spy)],
        #    [cov(spy,ticker), var(spy)]]
        # Beta = cov(ticker,spy) / var(spy) -- that's [0,1] / [1,1]
        cov = np.cov(ticker_returns, spy_returns)
        beta = round(float(cov[0, 1] / cov[1, 1]), 4)

    # --- P/E RATIO ---
    # P/E = Price / Earnings Per Share (trailing 12 months)
    # Tells you how many dollars investors pay per $1 of earnings
    # High P/E = investors expect growth, Low P/E = undervalued or slow growth
    ttm_eps = None
    pe_ratio = None
    try:
        # Dig into the nested financial data to pull EPS from each quarter
        # The path is: financials -> income_statement -> basic_earnings_per_share -> value
        eps_values = [
            q["financials"]["income_statement"]["basic_earnings_per_share"]["value"]
            for q in financials[:4]
        ]
        # Only calculate if we have all 4 quarters (a full trailing year)
        if len(eps_values) == 4:
            ttm_eps = round(sum(eps_values), 2)
            # Guard against division by zero (company with zero earnings)
            if ttm_eps != 0:
                pe_ratio = round(price / ttm_eps, 2)
    except (KeyError, TypeError):
        # Some companies don't report EPS in this format, so we
        # catch missing keys and just leave P/E as None
        pass

    # --- CHART DATA ---
    # Build an array of {x: date, y: price} objects for Chart.js
    # The timestamp from Polygon is in milliseconds, so we divide by 1000
    # to convert to seconds (which Python's fromtimestamp expects)
    chart = [
        {"x": datetime.fromtimestamp(bar["t"] / 1000).strftime("%Y-%m-%d"), "y": bar["c"]}
        for bar in ticker_bars
    ]

    # Return everything as a dictionary -- Flask's jsonify() will
    # convert this to a JSON response automatically
    return {
        "ticker": ticker,
        "price": round(price, 2),
        "market_cap": market_cap,
        "volume": volume,
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "beta": beta,
        "pe_ratio": pe_ratio,
        "ttm_eps": ttm_eps,
        "chart": chart,
    }


# --- ROUTES ---
# Routes map URLs to Python functions. When someone visits a URL,
# Flask runs the matching function and sends back whatever it returns.

# @app.route is a "decorator" -- it registers the function below it
# as the handler for that URL path

@app.route("/")
def index():
    """Serves the main HTML page when someone visits the root URL (/)"""
    # render_template looks in the /templates folder for index.html
    # and sends it back to the browser
    return render_template("index.html")


@app.route("/api/metrics")
def api_metrics():
    """
    API endpoint that the frontend JavaScript calls.
    Expects a query parameter like /api/metrics?ticker=AAPL
    Returns JSON data with all metrics + chart data.
    """
    # request.args is a dictionary of query parameters from the URL
    # .get("ticker", "") returns "" if no ticker param was provided
    ticker = request.args.get("ticker", "").strip()
    if not ticker:
        # 400 = Bad Request -- the client didn't send required data
        return jsonify({"error": "No ticker provided"}), 400

    # Call our main function to fetch and compute everything
    data = fetch_metrics(ticker)

    if "error" in data:
        # 404 = Not Found -- the ticker doesn't exist
        return jsonify(data), 404

    # 200 OK is the default status code -- everything worked
    return jsonify(data)


# This block only runs when you execute "python app.py" directly
# It does NOT run when the file is imported by another module
# debug=True gives you: auto-reload on code changes + detailed error pages
if __name__ == "__main__":
    app.run(debug=True)
