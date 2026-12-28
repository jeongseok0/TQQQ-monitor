import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta, timezone

# 1. 모바일 최적화 페이지 설정
st.set_page_config(
    page_title="TQQQ 단기 매매 모니터",
    page_icon="📈",
    layout="centered"
)

# 2. 주요 거시 이벤트 일정 (필요시 날짜 추가/수정)
MACRO_EVENTS = {
    "2027-01-08": "미국 고용지표 (NFP)",
    "2027-01-13": "미국 소비자물가지수 (CPI)",
    "2027-01-27": "FOMC 금리 결정",
}

# 3. 데이터 수집 함수 (10분 캐싱으로 빠른 로딩)
@st.cache_data(ttl=600)
def fetch_ticker_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        # yfinance 최신 버전의 MultiIndex 컬럼 평탄화
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.dropna()
    except Exception:
        return pd.DataFrame()

# 4. 기술적 지표 계산 함수
def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    close = d["Close"]

    # 이동평균선
    d["SMA5"] = close.rolling(5).mean()
    d["SMA20"] = close.rolling(20).mean()
    d["SMA50"] = close.rolling(50).mean()
    d["SMA200"] = close.rolling(200).mean()

    # RSI (14일, Wilder 방식)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI14"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIG"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_HIST"] = d["MACD"] - d["MACD_SIG"]

    # ATR (14일)
    hl = d["High"] - d["Low"]
    hc = (d["High"] - close.shift()).abs()
    lc = (d["Low"] - close.shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    d["ATR14"] = tr.rolling(14).mean()

    return d

# 5. 이벤트 경고 확인
def check_macro_events():
    kst = timezone(timedelta(hours=9))
    today = datetime.now(kst).date()
    alerts = []
    for date_str, event_name in MACRO_EVENTS.items():
        ev_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        diff = (ev_date - today).days
        if 0 <= diff <= 2:
            day_label = "오늘(D-Day)" if diff == 0 else f"D-{diff}"
            alerts.append(f"**[{day_label}] {event_name} ({date_str})**")
    return alerts

# --- 상단 헤더 및 새로고침 ---
col_title, col_btn = st.columns([4, 1])
with col_title:
    st.title("📈 TQQQ 매매 모니터")
with col_btn:
    st.write("")
    if st.button("🔄 갱신", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# 거시 이벤트 배너
event_alerts = check_macro_events()
if event_alerts:
    st.warning("⚠️ **주요 거시 이벤트 임박 — 레버리지 비중 축소 권장**\n\n" + " / ".join(event_alerts))

# --- 데이터 로드 ---
with st.spinner("시장 데이터를 불러오는 중..."):
    qqq_raw = fetch_ticker_data("QQQ", "1y")
    tqqq_raw = fetch_ticker_data("TQQQ", "3mo")
    qqqe_raw = fetch_ticker_data("QQQE", "3mo")
    vix_raw = fetch_ticker_data("^VIX", "3mo")
    vxn_raw = fetch_ticker_data("^VXN", "3mo")
    tnx_raw = fetch_ticker_data("^TNX", "3mo")
    move_raw = fetch_ticker_data("^MOVE", "3mo")

if qqq_raw.empty or tqqq_raw.empty:
    st.error("QQQ 또는 TQQQ 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
    st.stop()

qqq = calc_indicators(qqq_raw)
tqqq = calc_indicators(tqqq_raw)

# 최신값 추출
q_last = qqq.iloc[-1]
q_prev = qqq.iloc[-2]
t_last = tqqq.iloc[-1]
t_prev = tqqq.iloc[-2]

# 보조 지표 최신값 추출 (결측 방어)
vix_val = float(vix_raw["Close"].iloc[-1]) if not vix_raw.empty else None
vix_chg = float(vix_raw["Close"].iloc[-1] - vix_raw["Close"].iloc[-2]) if len(vix_raw) >= 2 else 0.0

vxn_val = float(vxn_raw["Close"].iloc[-1]) if not vxn_raw.empty else None
vxn_chg = float(vxn_raw["Close"].iloc[-1] - vxn_raw["Close"].iloc[-2]) if len(vxn_raw) >= 2 else 0.0

tnx_val = float(tnx_raw["Close"].iloc[-1]) if not tnx_raw.empty else None
tnx_sma5 = float(tnx_raw["Close"].rolling(5).mean().iloc[-1]) if len(tnx_raw) >= 5 else None
tnx_chg = float(tnx_raw["Close"].iloc[-1] - tnx_raw["Close"].iloc[-2]) if len(tnx_raw) >= 2 else 0.0

move_val = float(move_raw["Close"].iloc[-1]) if not move_raw.empty else None

qqq_5d_ret = (q_last["Close"] / qqq["Close"].iloc[-6] - 1) * 100 if len(qqq) >= 6 else 0.0
qqqe_5d_ret = (qqqe_raw["Close"].iloc[-1] / qqqe_raw["Close"].iloc[-6] - 1) * 100 if len(qqqe_raw) >= 6 else 0.0

# --- 6. 종합 매수/매도 스코어링 (100점 만점) ---
score = 0
reasons = []

# [1] 추세 (35점)
if q_last["Close"] > q_last["SMA200"]:
    score += 20
    reasons.append("🟢 QQQ 200일선 위 (+20)")
else:
    reasons.append("🔴 QQQ 200일선 아래 (+0)")

if q_last["Close"] > q_last["SMA20"]:
    score += 10
    reasons.append("🟢 QQQ 20일선 위 (+10)")
else:
    reasons.append("🔴 QQQ 20일선 이탈 (+0)")

if q_last["SMA5"] > q_last["SMA20"]:
    score += 5
    reasons.append("🟢 단기 정배열 5일 > 20일 (+5)")
else:
    reasons.append("🟡 단기 역배열 5일 < 20일 (+0)")

# [2] 모멘텀 (25점)
rsi_val = q_last["RSI14"]
if rsi_val >= 70:
    score -= 10
    reasons.append(f"🔴 RSI 과매수 구간 {rsi_val:.1f} (-10)")
elif 50 <= rsi_val < 70:
    score += 15
    reasons.append(f"🟢 RSI 상승 모멘텀 {rsi_val:.1f} (+15)")
elif rsi_val <= 32 and q_last["Close"] > q_prev["Close"]:
    score += 15
    reasons.append(f"🟢 RSI 과매도 반등 {rsi_val:.1f} (+15)")
else:
    score += 5
    reasons.append(f"🟡 RSI 중립/약세 {rsi_val:.1f} (+5)")

if q_last["MACD_HIST"] > q_prev["MACD_HIST"]:
    score += 10
    reasons.append("🟢 MACD 히스토그램 상승 전환 (+10)")
else:
    reasons.append("🔴 MACD 히스토그램 둔화 (+0)")

# [3] 시장 체력 - Breadth (15점)
if qqqe_5d_ret > 0 and (qqqe_5d_ret >= qqq_5d_ret - 1.0):
    score += 15
    reasons.append("🟢 QQQE 동반 강세 — 건강한 상승 (+15)")
elif qqqe_5d_ret > 0:
    score += 5
    reasons.append("🟡 빅테크 편중 상승 (+5)")
else:
    reasons.append("🔴 QQQE 약세 — 시장 체력 부진 (+0)")

# [4] 매크로 및 변동성 필터 (25점)
if vix_val is not None:
    if vix_val <= 20:
        score += 15
        reasons.append(f"🟢 VIX 안정 {vix_val:.1f} (+15)")
    elif vix_val <= 25:
        score += 5
        reasons.append(f"🟡 VIX 경계 {vix_val:.1f} (+5)")
    else:
        score -= 15
        reasons.append(f"🔴 VIX 고변동성 {vix_val:.1f} (-15)")

if tnx_val is not None and tnx_sma5 is not None:
    if tnx_val <= tnx_sma5:
        score += 10
        reasons.append(f"🟢 10년물 금리 안정 {tnx_val:.2f}% (+10)")
    else:
        reasons.append(f"🔴 10년물 금리 상승 압력 {tnx_val:.2f}% (+0)")

score = max(0, min(100, score))

# 신호 및 색상 결정
if score >= 80:
    signal_text, weight_text, bg_color = "적극 매수", "권장 비중 80~100%", "#16a34a"
elif score >= 60:
    signal_text, weight_text, bg_color = "분할 매수 / 보유", "권장 비중 40~60%", "#2563eb"
elif score >= 40:
    signal_text, weight_text, bg_color = "관망 / 중립", "현금 비중 확대 (0~20%)", "#d97706"
else:
    signal_text, weight_text, bg_color = "매도 / 현금화", "레버리지 중단 (0%)", "#dc2626"

# --- 7. 상단 종합 판단 배너 ---
st.markdown(
    f"""
    <div style="background-color:{bg_color}; padding:20px; border-radius:14px; color:white; text-align:center; margin-bottom:16px;">
        <div style="font-size:15px; opacity:0.9;">종합 매매 판단 점수</div>
        <div style="font-size:44px; font-weight:800; line-height:1.2;">{score}점 · {signal_text}</div>
        <div style="font-size:16px; font-weight:600; margin-top:6px;">{weight_text}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("📋 점수 산출 근거 상세 보기"):
    for r in reasons:
        st.write(r)

# --- 8. 핵심 가격 & TQQQ ATR 리스크 관리 ---
st.subheader("🎯 기준가 및 TQQQ 손절 가이드")
c1, c2 = st.columns(2)
q_pct = (q_last["Close"] / q_prev["Close"] - 1) * 100
t_pct = (t_last["Close"] / t_prev["Close"] - 1) * 100
c1.metric("QQQ 현재가", f"${q_last['Close']:.2f}", f"{q_pct:+.2f}%")
c2.metric("TQQQ 현재가", f"${t_last['Close']:.2f}", f"{t_pct:+.2f}%")

t_atr = t_last["ATR14"]
stop_15 = t_last["Close"] - 1.5 * t_atr
stop_20 = t_last["Close"] - 2.0 * t_atr
loss_15 = (stop_15 / t_last["Close"] - 1) * 100
loss_20 = (stop_20 / t_last["Close"] - 1) * 100

c3, c4 = st.columns(2)
c3.metric("단기 손절가 (-1.5 ATR)", f"${stop_15:.2f}", f"{loss_15:.1f}%", delta_color="off")
c4.metric("스윙 손절가 (-2.0 ATR)", f"${stop_20:.2f}", f"{loss_20:.1f}%", delta_color="off")

st.divider()

# --- 9. 차트 안/밖 핵심 지표 카드 ---
st.subheader("📊 차트 & 매크로 핵심 지표")

m1, m2 = st.columns(2)
dist_200 = (q_last["Close"] / q_last["SMA200"] - 1) * 100
dist_20 = (q_last["Close"] / q_last["SMA20"] - 1) * 100
m1.metric("QQQ 200일선 이격도", f"{dist_200:+.2f}%", f"200일선 ${q_last['SMA200']:.1f}", delta_color="off")
m2.metric("QQQ 20일선 이격도", f"{dist_20:+.2f}%", f"20일선 ${q_last['SMA20']:.1f}", delta_color="off")

m3, m4 = st.columns(2)
m3.metric("QQQ RSI (14)", f"{rsi_val:.1f}", "과매수 주의" if rsi_val >= 70 else ("과매도" if rsi_val <= 30 else "정상"), delta_color="off")
m4.metric("5일 수익률 (QQQ vs QQQE)", f"{qqq_5d_ret:+.1f}%", f"QQQE {qqqe_5d_ret:+.1f}%", delta_color="off")

m5, m6 = st.columns(2)
m5.metric("VIX (S&P 변동성)", f"{vix_val:.2f}" if vix_val else "N/A", f"{vix_chg:+.2f}", delta_color="inverse")
m6.metric("VXN (나스닥 변동성)", f"{vxn_val:.2f}" if vxn_val else "N/A", f"{vxn_chg:+.2f}", delta_color="inverse")

m7, m8 = st.columns(2)
m7.metric("미 국채 10년물 (^TNX)", f"{tnx_val:.2f}%" if tnx_val else "N/A", f"{tnx_chg:+.2f}%p", delta_color="inverse")
m8.metric("채권 공포지수 (MOVE)", f"{move_val:.1f}" if move_val else "데이터 없음", "100 이상 경계", delta_color="off")

st.divider()

# --- 10. QQQ 최근 6개월 추세 차트 ---
st.subheader("📉 QQQ 추세 차트 (최근 6개월)")
plot_df = qqq.tail(126)
fig = go.Figure()
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Close"], mode="lines", name="QQQ", line=dict(color="#111827", width=2)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA20"], mode="lines", name="20일선", line=dict(color="#2563eb", width=1.5)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA200"], mode="lines", name="200일선", line=dict(color="#dc2626", width=1.5, dash="dash")))
fig.update_layout(
    height=320,
    margin=dict(l=10, r=10, t=20, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis_rangeslider_visible=False,
)
st.plotly_chart(fig, use_container_width=True)

kst_now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
st.caption(f"기준 데이터: Yahoo Finance 일봉 | 조회 시각: {kst_now}")