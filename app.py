import streamlit as st
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts"))

from data_ingestion      import load_csv, get_available_cryptos
from preprocessing       import clean, clean_features, scale
from feature_engineering import add_features, FEATURE_COLS

st.set_page_config(page_title="Stock/Crypto Predictor", page_icon="📈", layout="wide")

st.markdown("""
<style>
    .predict-box {
        background: linear-gradient(135deg, #1a1f2e, #252d3d);
        border: 2px solid #00d4ff;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──
with st.sidebar:
    st.title("📈 Predictor")
    symbols = get_available_cryptos()
    if not symbols:
        st.error("❌ No files found in data/raw/")
        st.stop()
    symbol = st.selectbox("🪙 Select Symbol", symbols)
    lookback = st.slider("📅 Chart history (days)", 30, 365, 120)
    st.markdown("---")
    st.caption("Models: LSTM · GRU · XGBoost")
    st.caption("Built by ENETCOM Student")

# ── Load Data ──
@st.cache_data(show_spinner=False)
def get_data(sym):
    df = load_csv(sym)
    df = clean(df)
    df = add_features(df)
    df = clean_features(df)
    return df

with st.spinner(f"Loading {symbol}..."):
    try:
        df = get_data(symbol)
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

# ── Header metrics ──
st.title(f"📈 {symbol} Price Predictor")
latest = df.iloc[-1]
prev   = df.iloc[-2]
change = (latest["Close"] - prev["Close"]) / prev["Close"] * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("💰 Last Close", f"${latest['Close']:,.2f}", f"{change:+.2f}%")
c2.metric("📈 High",       f"${latest['High']:,.2f}")
c3.metric("📉 Low",        f"${latest['Low']:,.2f}")
c4.metric("📅 Date",       str(df["Date"].iloc[-1].date()))
st.divider()

# ── Tabs ──
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction", "📊 Candlestick", "📈 Indicators", "🔥 Correlation"])

# ── Tab 1: Prediction ──
with tab1:
    st.subheader(f"Tomorrow's Prediction for {symbol}")

    lstm_path = os.path.join("models", f"{symbol}_lstm_best.keras")
    gru_path  = os.path.join("models", f"{symbol}_gru_best.keras")
    xgb_path  = os.path.join("models", f"{symbol}_xgboost.pkl")

    if not any([os.path.exists(lstm_path), os.path.exists(gru_path), os.path.exists(xgb_path)]):
        st.warning(f"⚠️ No trained models found for {symbol}. Run: `python src/train.py`")
    else:
        if st.button("🚀 Predict Tomorrow", type="primary", use_container_width=True):
            with st.spinner("Running prediction..."):
                try:
                    scaled, scaler = scale(df, symbol, fit=False)
                    SEQ_LEN = 60
                    last_seq = scaled[-SEQ_LEN:, 0]
                    predictions = {}
                    current_price = float(df["Close"].iloc[-1])

                    if os.path.exists(lstm_path):
                        from tensorflow.keras.models import load_model
                        import numpy as np
                        lstm = load_model(lstm_path)
                        p = lstm.predict(last_seq.reshape(1, SEQ_LEN, 1), verbose=0)[0][0]
                        predictions["LSTM"] = float(scaler.inverse_transform([[p]])[0][0])

                    if os.path.exists(gru_path):
                        from tensorflow.keras.models import load_model
                        import numpy as np
                        gru = load_model(gru_path)
                        p = gru.predict(last_seq.reshape(1, SEQ_LEN, 1), verbose=0)[0][0]
                        predictions["GRU"] = float(scaler.inverse_transform([[p]])[0][0])

                    if os.path.exists(xgb_path):
                        import pickle, numpy as np
                        from xgboost_model import prepare_xgb_data
                        with open(xgb_path, "rb") as f:
                            xgb = pickle.load(f)
                        X_xgb, _ = prepare_xgb_data(df, FEATURE_COLS)
                        predictions["XGBoost"] = float(xgb.predict(X_xgb.iloc[[-1]])[0])

                    if predictions:
                        predictions["⭐ Ensemble"] = sum(predictions.values()) / len(predictions)

                    cols = st.columns(len(predictions))
                    for i, (name, price) in enumerate(predictions.items()):
                        delta = price - current_price
                        pct   = delta / current_price * 100
                        clr   = "#00ff88" if delta >= 0 else "#ff4757"
                        arrow = "▲" if delta >= 0 else "▼"
                        cols[i].markdown(f"""
                        <div class='predict-box'>
                            <h4>{name}</h4>
                            <h2>${price:,.2f}</h2>
                            <p style='color:{clr}'>{arrow} {pct:+.2f}%</p>
                        </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Prediction error: {e}")

# ── Tab 2: Candlestick ──
with tab2:
    from candlestick import candlestick_chart
    st.plotly_chart(candlestick_chart(df.tail(lookback), symbol), use_container_width=True)

# ── Tab 3: Indicators ──
with tab3:
    from indicators import indicators_chart
    st.plotly_chart(indicators_chart(df.tail(lookback), symbol), use_container_width=True)
    l = df.iloc[-1]
    i1, i2, i3 = st.columns(3)
    i1.metric("RSI", f"{l.get('RSI', 0):.1f}")
    i2.metric("MACD", f"{l.get('MACD', 0):.4f}")
    i3.metric("MA21", f"${l.get('MA_21', 0):,.2f}")

# ── Tab 4: Correlation ──
with tab4:
    from correlation_heatmap import correlation_heatmap
    st.plotly_chart(correlation_heatmap(df, symbol), use_container_width=True)

st.divider()
st.markdown("<center><small>Built with ❤️ by ENETCOM Student | LSTM + GRU + XGBoost</small></center>", unsafe_allow_html=True)