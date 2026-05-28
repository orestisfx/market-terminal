import streamlit as st
import pandas as pd
import requests
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
import feedparser

st.set_page_config(
    page_title="Market Intelligence Terminal",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
.stApp { background: #070b14; color: #e5e7eb; }
.block-container { padding-top: 1.5rem; }
h1,h2,h3,h4,h5,h6,p,span,label,div { color: #e5e7eb !important; }
[data-testid="stWidgetLabel"] { color: #cbd5e1 !important; font-weight: 600; }
[data-testid="stMetricLabel"] { color: #cbd5e1 !important; }
[data-testid="stMetricValue"] { color: #f8fafc !important; }

.card {
    background: linear-gradient(135deg, #111827, #0f172a);
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #334155;
    box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}
.label { color: #94a3b8 !important; font-size: 13px; font-weight: 600; }
.value { color: #f8fafc !important; font-size: 26px; font-weight: 800; }
.small { color: #94a3b8 !important; font-size: 13px; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Market Intelligence Terminal")
st.caption("Technical Analysis • Daily Fundamentals • Macro Feeds • AI-Style Market Verdict")

api_key = st.text_input("Alpha Vantage API Key for News Panel", type="password")

asset = st.selectbox(
    "Select Asset",
    ["EURUSD", "GBPUSD", "USDJPY", "AAPL", "TSLA", "NVDA", "BTCUSD", "ETHUSD", "XAUUSD", "USOIL"]
)

period = st.selectbox("Historical Window", ["3mo", "6mo", "1y", "2y"], index=2)

asset_map = {
    "EURUSD": {"type": "FX", "yf": "EURUSD=X"},
    "GBPUSD": {"type": "FX", "yf": "GBPUSD=X"},
    "USDJPY": {"type": "FX", "yf": "JPY=X"},
    "AAPL": {"type": "Stock", "yf": "AAPL"},
    "TSLA": {"type": "Stock", "yf": "TSLA"},
    "NVDA": {"type": "Stock", "yf": "NVDA"},
    "BTCUSD": {"type": "Crypto", "yf": "BTC-USD"},
    "ETHUSD": {"type": "Crypto", "yf": "ETH-USD"},
    "XAUUSD": {"type": "Gold Proxy", "yf": "GC=F"},
    "USOIL": {"type": "Oil Proxy", "yf": "CL=F"},
}

asset_info = asset_map[asset]
yf_symbol = asset_info["yf"]
asset_type = asset_info["type"]

@st.cache_data(ttl=300)
def fetch_market_data(symbol, period):
    data = yf.download(symbol, period=period, interval="1d", progress=False, auto_adjust=False)

    if data.empty:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Volume"]].dropna()
    data.index = pd.to_datetime(data.index)

    return data


@st.cache_data(ttl=86400)
def fetch_stock_fundamentals(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info

        return {
            "Market Cap": info.get("marketCap"),
            "Forward PE": info.get("forwardPE"),
            "Trailing PE": info.get("trailingPE"),
            "Profit Margins": info.get("profitMargins"),
            "Revenue Growth": info.get("revenueGrowth"),
            "Debt To Equity": info.get("debtToEquity"),
            "Beta": info.get("beta"),
            "Sector": info.get("sector"),
            "Industry": info.get("industry"),
        }

    except Exception:
        return {}


@st.cache_data(ttl=86400)
def fetch_official_macro_feeds():
    feeds = {
        "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
        "BLS Releases": "https://www.bls.gov/feed/news_release/all.xml",
    }

    items = []

    for source, url in feeds.items():
        try:
            feed = feedparser.parse(url)

            for entry in feed.entries[:8]:
                items.append({
                    "Source": source,
                    "Title": entry.get("title", ""),
                    "Published": entry.get("published", ""),
                    "Link": entry.get("link", "")
                })

        except Exception:
            pass

    return pd.DataFrame(items)


@st.cache_data(ttl=300)
def fetch_alpha_news(api_key, asset):
    if not api_key:
        return []

    ticker_map = {
        "AAPL": "AAPL",
        "TSLA": "TSLA",
        "NVDA": "NVDA",
        "BTCUSD": "CRYPTO:BTC",
        "ETHUSD": "CRYPTO:ETH",
        "EURUSD": "FOREX:EUR",
        "GBPUSD": "FOREX:GBP",
        "USDJPY": "FOREX:JPY",
        "XAUUSD": "COMMODITY:GOLD",
        "USOIL": "COMMODITY:OIL",
    }

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker_map.get(asset, asset),
        "apikey": api_key,
        "limit": 10
    }

    try:
        data = requests.get(url, params=params, timeout=10).json()
        return data.get("feed", [])

    except Exception:
        return []


def calculate_indicators(df):
    df = df.copy()

    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["Return %"] = df["Close"].pct_change() * 100
    df["Volatility 20D"] = df["Return %"].rolling(20).std()

    return df


def news_sentiment_score(news_items):
    if not news_items:
        return 0, "Unavailable"

    scores = []

    for item in news_items:
        try:
            scores.append(float(item.get("overall_sentiment_score", 0)))
        except Exception:
            pass

    if not scores:
        return 0, "Unavailable"

    avg = sum(scores) / len(scores)

    if avg > 0.15:
        return avg, "Positive"
    elif avg < -0.15:
        return avg, "Negative"
    else:
        return avg, "Neutral"


def build_bias_engine(latest, sentiment_label):
    bias_score = 0
    components = []

    if latest["Close"] > latest["SMA_20"] > latest["SMA_50"]:
        bias_score += 30
        components.append(("Trend", "+30", "Bullish trend alignment"))
    elif latest["Close"] < latest["SMA_20"] < latest["SMA_50"]:
        bias_score -= 30
        components.append(("Trend", "-30", "Bearish trend alignment"))
    else:
        components.append(("Trend", "0", "Mixed trend structure"))

    if latest["RSI"] < 30:
        bias_score += 15
        components.append(("RSI", "+15", "Oversold rebound risk"))
    elif latest["RSI"] > 70:
        bias_score -= 15
        components.append(("RSI", "-15", "Overbought pullback risk"))
    else:
        components.append(("RSI", "0", "Neutral RSI"))

    if latest["MACD"] > latest["MACD_Signal"]:
        bias_score += 20
        components.append(("MACD", "+20", "Bullish momentum"))
    else:
        bias_score -= 20
        components.append(("MACD", "-20", "Bearish momentum"))

    if sentiment_label == "Positive":
        bias_score += 10
        components.append(("News", "+10", "Positive news tone"))
    elif sentiment_label == "Negative":
        bias_score -= 10
        components.append(("News", "-10", "Negative news tone"))
    else:
        components.append(("News", "0", "Neutral/unavailable news tone"))

    if bias_score >= 50:
        final_bias = "Strong Bullish"
    elif bias_score >= 20:
        final_bias = "Bullish"
    elif bias_score <= -50:
        final_bias = "Strong Bearish"
    elif bias_score <= -20:
        final_bias = "Bearish"
    else:
        final_bias = "Neutral / Wait"

    return final_bias, bias_score, pd.DataFrame(
        components,
        columns=["Component", "Score Impact", "Reason"]
    )


df = fetch_market_data(yf_symbol, period)

if df is None or df.empty:
    st.error("Could not load market data.")
    st.stop()

df = calculate_indicators(df).dropna()

if df.empty:
    st.error("Not enough data to calculate indicators.")
    st.stop()

latest = df.iloc[-1]
previous = df.iloc[-2]

price_change = latest["Close"] - previous["Close"]
price_change_pct = (price_change / previous["Close"]) * 100

news_items = fetch_alpha_news(api_key, asset)
sentiment_value, sentiment_label = news_sentiment_score(news_items)

final_bias, bias_score, bias_df = build_bias_engine(latest, sentiment_label)

c1, c2, c3, c4, c5, c6 = st.columns(6)

cards = [
    ("Asset", asset, asset_type),
    ("Last Price", f"{latest['Close']:,.5f}", f"{price_change_pct:+.2f}% daily"),
    ("Market Bias", final_bias, f"Score: {bias_score}"),
    ("RSI", f"{latest['RSI']:.2f}", "14-period"),
    ("MACD", f"{latest['MACD']:.4f}", "Momentum"),
    ("News Sentiment", sentiment_label, f"{sentiment_value:.3f} avg"),
]

for col, (label, value, small) in zip([c1, c2, c3, c4, c5, c6], cards):
    with col:
        st.markdown(f"""
        <div class="card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="small">{small}</div>
        </div>
        """, unsafe_allow_html=True)

st.divider()

st.subheader("📊 Institutional Price Chart")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name=asset
))

fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20", mode="lines"))
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50", mode="lines"))

fig.update_layout(
    template="plotly_dark",
    height=650,
    xaxis_rangeslider_visible=False,
    paper_bgcolor="#070b14",
    plot_bgcolor="#070b14",
    font=dict(color="#e5e7eb")
)

st.plotly_chart(fig, use_container_width=True)

i1, i2, i3 = st.columns(3)

with i1:
    st.subheader("📉 RSI Monitor")

    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], mode="lines", name="RSI"))
    rsi_fig.add_hline(y=70, line_dash="dash")
    rsi_fig.add_hline(y=30, line_dash="dash")
    rsi_fig.update_layout(template="plotly_dark", height=320, paper_bgcolor="#070b14", plot_bgcolor="#070b14")

    st.plotly_chart(rsi_fig, use_container_width=True)

with i2:
    st.subheader("⚡ MACD Engine")

    macd_fig = go.Figure()
    macd_fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], mode="lines", name="MACD"))
    macd_fig.add_trace(go.Scatter(x=df.index, y=df["MACD_Signal"], mode="lines", name="Signal"))
    macd_fig.update_layout(template="plotly_dark", height=320, paper_bgcolor="#070b14", plot_bgcolor="#070b14")

    st.plotly_chart(macd_fig, use_container_width=True)

with i3:
    st.subheader("🌡️ Volatility Pulse")

    vol_fig = px.area(
        df.reset_index(),
        x=df.reset_index().columns[0],
        y="Volatility 20D",
        title="20-Day Volatility"
    )

    vol_fig.update_layout(template="plotly_dark", height=320, paper_bgcolor="#070b14", plot_bgcolor="#070b14")

    st.plotly_chart(vol_fig, use_container_width=True)

st.divider()

left, right = st.columns([1.2, 1])

with left:
    st.subheader("🧠 Market Bias Score Engine")
    st.metric("Final Bias", final_bias)
    st.metric("Bias Score", bias_score)
    st.dataframe(bias_df, use_container_width=True)

    if final_bias in ["Strong Bullish", "Bullish"]:
        st.success("Market bias favors long-side scenarios, subject to confirmation and risk controls.")
    elif final_bias in ["Strong Bearish", "Bearish"]:
        st.error("Market bias favors short-side scenarios, subject to confirmation and risk controls.")
    else:
        st.warning("No strong directional edge detected.")

with right:
    st.subheader("🚨 Watchlist Alert Engine")

    alerts = []

    if latest["RSI"] > 75:
        alerts.append("RSI extreme overbought alert.")
    if latest["RSI"] < 25:
        alerts.append("RSI extreme oversold alert.")
    if abs(price_change_pct) > 2:
        alerts.append(f"Large daily move detected: {price_change_pct:+.2f}%")
    if latest["MACD"] > latest["MACD_Signal"] and final_bias in ["Bullish", "Strong Bullish"]:
        alerts.append("Momentum confirmation: MACD supports bullish structure.")
    if latest["MACD"] < latest["MACD_Signal"] and final_bias in ["Bearish", "Strong Bearish"]:
        alerts.append("Momentum confirmation: MACD supports bearish structure.")

    if alerts:
        for alert in alerts:
            st.warning(alert)
    else:
        st.success("No extreme technical alerts detected.")

st.divider()

if asset_type == "Stock":
    st.subheader("🏢 Daily Fundamental Snapshot")

    fundamentals = fetch_stock_fundamentals(yf_symbol)

    if fundamentals:
        fund_df = pd.DataFrame(fundamentals.items(), columns=["Metric", "Value"])
        st.dataframe(fund_df, use_container_width=True)
    else:
        st.warning("No fundamental data available.")

st.divider()

st.subheader("🏛️ Daily Official Macro / Fundamental Feeds")

macro_df = fetch_official_macro_feeds()

if macro_df.empty:
    st.warning("No official macro feed data loaded.")
else:
    st.dataframe(macro_df, use_container_width=True)

    st.subheader("AI-Style Fundamental Summary")

    for _, row in macro_df.head(5).iterrows():
        st.info(f"{row['Source']}: {row['Title']} | Published: {row['Published']}")

st.divider()

st.subheader("📰 Latest Market News Intelligence")

if not api_key:
    st.warning("Enter Alpha Vantage API key to activate news panel.")
elif not news_items:
    st.warning("No news found or API limit reached.")
else:
    for item in news_items[:8]:
        title = item.get("title", "No title")
        source = item.get("source", "Unknown source")
        url = item.get("url", "")
        summary = item.get("summary", "")
        sentiment = item.get("overall_sentiment_label", "Neutral")
        published = item.get("time_published", "")

        with st.expander(f"{sentiment} • {source} • {title}"):
            st.write(summary)
            st.write(f"Published: {published}")
            if url:
                st.write(url)

st.divider()

with st.expander("Show raw market data"):
    st.dataframe(df.tail(150), use_container_width=True)