"""
app.py
"""

import sys
import json
import pathlib
from datetime import datetime, timezone

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from src.data import fetch_btc_hourly
from src.live import get_live_prediction

st.set_page_config(
    page_title="BTC Range Forecast",
    page_icon="₿",
    layout="wide",
)

# global css
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #080810;
    background-image: radial-gradient(ellipse at 20% 0%, rgba(99,102,241,0.06) 0%, transparent 60%),
                      radial-gradient(ellipse at 80% 100%, rgba(247,147,26,0.04) 0%, transparent 60%);
}

/* full-width layout override */
section[data-testid="stSidebar"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }
.stAppViewContainer, .stMain, .stMainBlockContainer,
[data-testid="stAppViewContainer"], [data-testid="stMain"] {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 !important;
}
.block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding: 1.5rem 2.5rem 3rem 2.5rem !important;
}

/* stretch columns */
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    display: flex;
    flex-direction: column;
    align-items: stretch;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {
    display: flex;
    flex-direction: column;
    flex: 1;
}

/* metric cards */
.card {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    height: 100%;
    min-height: 120px;
    background: linear-gradient(145deg, #141422 0%, #0d0d18 100%);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.5), 0 0 0 1px rgba(255,255,255,0.03);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}
.metric-card {
    height: 110px !important;
}
.card:hover {
    border-color: rgba(255,255,255,0.12);
    box-shadow: 0 4px 28px rgba(0,0,0,0.6), 0 0 0 1px rgba(99,102,241,0.12);
}
.card-label {
    font-size: 0.70rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #606080;
    margin-bottom: 8px;
    font-weight: 600;
}
.card-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #e8e8f0;
    line-height: 1.1;
}
.card-sub {
    font-size: 0.75rem;
    color: #3a3a55;
    margin-top: 5px;
}

/* hero text */
.hero-label {
    font-size: 0.66rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #484860;
    margin-bottom: 6px;
    font-weight: 500;
}
.hero-range {
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: 0.5px;
    line-height: 1.0;
    margin: 0 0 10px 0;
    color: #f0f0f8;
}
.hero-sub {
    font-size: 0.85rem;
    color: #484860;
    margin-bottom: 22px;
    letter-spacing: 0.3px;
}

/* badges */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.77rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.badge-green  { background: rgba(74,222,128,0.10); color: #4ade80; border: 1px solid rgba(74,222,128,0.22); box-shadow: 0 0 12px rgba(74,222,128,0.08); }
.badge-yellow { background: rgba(251,191,36,0.10);  color: #fbbf24; border: 1px solid rgba(251,191,36,0.22); box-shadow: 0 0 12px rgba(251,191,36,0.08); }
.badge-red    { background: rgba(248,113,113,0.10); color: #f87171; border: 1px solid rgba(248,113,113,0.22); box-shadow: 0 0 12px rgba(248,113,113,0.08); }

/* insight blocks */
.insight-block {
    background: rgba(255,255,255,0.018);
    border-left: 2px solid rgba(99,102,241,0.45);
    border-radius: 0 8px 8px 0;
    padding: 13px 16px;
    margin: 14px 0;
}
.insight-title {
    font-size: 0.70rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #606080;
    margin-bottom: 10px;
    font-weight: 600;
}
.insight-line {
    font-size: 0.84rem;
    color: #c0c0d8;
    line-height: 1.75;
}
.insight-secondary {
    font-size: 0.82rem;
    color: #606080;
    line-height: 1.7;
}
.insight-arrow {
    color: #6366f1;
    margin-right: 5px;
}

/* live indicator */
.live-dot {
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #4ade80;
    margin-right: 6px;
    box-shadow: 0 0 8px rgba(74,222,128,0.8);
    vertical-align: middle;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* simple rows */
.detail-row {
    display: flex;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px solid rgba(255,255,255,0.03);
    font-size: 0.78rem;
}
.detail-label { color: #484860; }
.detail-val   { color: #888899; font-variant-numeric: tabular-nums; }

/* fix chart spacing */
.stPlotlyChart {
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
}
[data-testid="stVerticalBlock"] > div {
    padding-bottom: 0 !important;
}
</style>
""", unsafe_allow_html=True)


# data loaders
def load_backtest_metrics():
    path = pathlib.Path("data/backtest_results.jsonl")
    
    if not path.exists() or path.stat().st_size == 0:
        np.random.seed(42)
        from src.backtest import run_backtest
        df_hist = fetch_btc_hourly(limit=720)
        records = run_backtest(df_hist)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            for r in records:
                f.write(json.dumps(r) + '\n')

    records = [json.loads(l) for l in path.read_text().splitlines()
               if l.strip() and not l.startswith("#")]
               
    if not records:
        return None
        
    return {
        "n"          : len(records),
        "coverage"   : sum(r["covered"] for r in records) / len(records),
        "avg_width"  : sum(r["width"]   for r in records) / len(records),
        "avg_winkler": sum(r["winkler"] for r in records) / len(records),
        "recent"     : records[-10:]
    }


def conf(sigma):
    if sigma < 0.004:
        return "green",  "🟢 Calm Regime",  "Very low volatility"
    elif sigma < 0.008:
        return "yellow", "🟡 Moderate Volatility", "Normal volatility range"
    else:
        return "red",    "🔴 High Volatility",    "Elevated volatility"


def position(current, lower, upper):
    dev = (current - (lower + upper) / 2) / (upper - lower)
    if dev > 0.25:
        return "⚠️", "Near upper bound", "Downside risk elevated"
    elif dev < -0.25:
        return "📈", "Near lower bound", "Upside potential stronger"
    else:
        return "⚖️", "Near center", "Risk is balanced"


# fetch data
with st.spinner(""):
    pred    = get_live_prediction(n_sims=10_000)
    df      = fetch_btc_hourly(limit=500)
    bt      = load_backtest_metrics()

lower         = pred["lower"]
upper         = pred["upper"]
current_price = pred["current_price"]
sigma         = pred["sigma"]
mu            = pred["mu"]
width         = upper - lower

move_d = max(current_price - lower, 0)
move_u = max(upper - current_price, 0)

conf_color, conf_text, conf_detail = conf(sigma)
pos_icon, pos_label, pos_detail    = position(current_price, lower, upper)
now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
width_pct = (width / current_price) * 100

# header
h1, h2 = st.columns([3, 1])
with h1:
    st.markdown(
        "<span style='font-size:1.4rem; font-weight:700; color:#f0f0f0;'>₿ BTC/USDT · Next-Hour Forecast</span>"
        "<span style='font-size:0.8rem; color:#555; margin-left:14px;'>Geometric Brownian Motion · Student-t(4) · 10,000 simulations</span>",
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        f"<div style='text-align:right; padding-top:4px;'>"
        f"<span class='live-dot'></span>"
        f"<span style='font-size:0.78rem; color:#4ade80; font-weight:500;'>LIVE</span>"
        f"<span style='font-size:0.75rem; color:#444; margin-left:8px;'>Updated {now_str}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)

# top metrics
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class='card metric-card'>
        <div class='card-label'>BTC Price</div>
        <div class='card-value' style='color:#f7931a;'>${current_price:,.2f}</div>
        <div class='card-sub'>BTCUSDT · Binance</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='card metric-card'>
        <div class='card-label'>Range Width</div>
        <div class='card-value'>${width:,.0f}</div>
        <div class='card-sub'>{width_pct:.2f}% of current price</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class='card metric-card'>
        <div class='card-label'>Volatility Regime</div>
        <div class='card-value' style='font-size:1.1rem; margin-top:4px;'>
            <span class='badge badge-{conf_color}'>{conf_text}</span>
        </div>
        <div class='card-sub'>σ = {sigma:.5f}</div>
    </div>
    """, unsafe_allow_html=True)

# main content
left, right = st.columns([5, 7], gap="medium")

# left panel
with left:
    st.markdown(f"""
    <div style='margin-bottom:4px;'>
        <div class='hero-label'>Next Hour Range</div>
        <div class='hero-range'>${lower:,.0f} <span style='color:#2a2a45; font-weight:300;'>→</span> ${upper:,.0f}</div>
        <div class='hero-sub'>Expected move &nbsp;&nbsp; ↓{move_d:,.0f} &nbsp;/&nbsp; ↑{move_u:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

    if sigma < 0.004:
        regime, outlook = "low volatility", "limited movement"
        lines = [
            "<span style='color:#4ade80; font-weight:600;'>Volatility compressing</span>", 
            "→ Range <span style='color:#e8e8f0;'>tightening</span> expected", 
            "→ Mean-reversion <span style='color:#6366f1;'>regime</span>"
        ]
    elif sigma < 0.008:
        regime, outlook = "moderate volatility", "moderate movement"
        lines = [
            "<span style='color:#fbbf24; font-weight:600;'>Baseline volatility</span>", 
            "→ Moderate <span style='color:#e8e8f0;'>width</span> expected", 
            "→ Standard trading <span style='color:#6366f1;'>regime</span>"
        ]
    else:
        regime, outlook = "elevated volatility", "larger price swings"
        lines = [
            "<span style='color:#f87171; font-weight:600;'>Volatility expanding</span>", 
            "→ Range <span style='color:#e8e8f0;'>breakout</span> likely", 
            "→ Directional <span style='color:#6366f1;'>regime</span>"
        ]

    lines_html = "".join(
        f"<div class='{'insight-secondary' if l.startswith('→') else 'insight-line'}'>"
        f"{'<span class=insight-arrow>→</span>' if l.startswith('→') else ''}"
        f"{l.lstrip('→ ')}</div>"
        for l in lines
    )

    st.markdown(f"""
    <div class='insight-block'>
        <div class='insight-title'>Market Context</div>
        {lines_html}
    </div>
    """, unsafe_allow_html=True)

    _pos_map = {
        "Near upper bound" : ("Price approaching resistance zone", "Downside risk elevated"),
        "Near lower bound" : ("Price approaching support zone",    "Upside potential stronger"),
        "Near center"      : ("Price in equilibrium zone",         "No directional edge"),
    }
    _pos_primary, _pos_secondary = _pos_map.get(pos_label, (pos_label, pos_detail))

    st.markdown(f"""
    <div class='insight-block'>
        <div class='insight-title'>Price Position</div>
        <div class='insight-line'>{pos_icon} {_pos_primary}</div>
        <div class='insight-secondary'><span class='insight-arrow'>→</span>{_pos_secondary}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f"<div style='font-size:0.82rem; color:#505068; line-height:1.7; margin-top:10px;'>"
        f"In the last 24 hours, BTC showed <span style='color:#7878a8;'>{regime}</span> "
        f"(&#963; = {sigma:.5f}), leading to a ${width:,.0f} prediction band ({width_pct:.2f}% of price). "
        f"The model expects <span style='color:#7878a8;'>{outlook}</span> over the next hour."
        f"</div>",
        unsafe_allow_html=True,
    )

    if bt:
        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        interpretation = "Model maintains stable coverage with controlled underestimation of extreme moves." if bt['coverage'] < 0.95 else "Model maintains robust coverage, effectively capturing extreme tail events."
        
        st.markdown(f"""
        <div class='card' style='padding:24px 28px; min-height:auto; flex:1; display:flex; flex-direction:column; justify-content:space-between; margin-bottom:0;'>
            <div>
                <div class='card-label'>30-Day Backtest Performance</div>
                <div class='detail-row' style='margin-top:12px;'><span class='detail-label'>Coverage</span><span class='detail-val'>{bt['coverage']:.1%} <span style='color:#555;'>(target 95%)</span></span></div>
                <div class='detail-row'><span class='detail-label'>Avg Width</span><span class='detail-val'>${bt['avg_width']:,.0f}</span></div>
                <div class='detail-row'><span class='detail-label'>Winkler Score</span><span class='detail-val'>${bt['avg_winkler']:,.0f}</span></div>
                <div class='detail-row' style='border:none;'><span class='detail-label'>Predictions</span><span class='detail-val'>{bt['n']:,}</span></div>
            </div>
            <div style='font-size:0.70rem; color:#505068; margin-top:24px; padding-top:16px; border-top:1px solid rgba(255,255,255,0.04); font-style:italic;'>
                {interpretation}
            </div>
        </div>
        """, unsafe_allow_html=True)

# right chart
with right:
    chart_df = df.tail(50).copy()
    last_ts  = chart_df["timestamp"].iloc[-1]
    next_ts  = last_ts + (last_ts - chart_df["timestamp"].iloc[-2])
    midpoint = (lower + upper) / 2

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_df["timestamp"],
        y=chart_df["close"],
        mode="lines",
        line=dict(color="#f7931a", width=2.5),
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=[chart_df["timestamp"].iloc[-1]],
        y=[chart_df["close"].iloc[-1]],
        mode="markers",
        marker=dict(color="#f7931a", size=11, symbol="circle",
                    line=dict(color="rgba(255,157,58,0.4)", width=4)),
        showlegend=False,
    ))

    for opacity in [0.10, 0.15, 0.22, 0.32]:
        fig.add_trace(go.Scatter(
            x=[last_ts, next_ts, next_ts, last_ts],
            y=[lower, lower, upper, upper],
            fill="toself",
            fillcolor=f"rgba(99, 102, 241, {opacity})",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
        ))

    fig.add_trace(go.Scatter(
        x=[last_ts, next_ts, next_ts, last_ts, last_ts],
        y=[lower, lower, upper, upper, lower],
        mode="lines",
        line=dict(color="rgba(99,102,241,0.35)", width=1, dash="dot"),
        showlegend=False,
    ))

    fig.add_shape(
        type="line",
        x0=last_ts, x1=next_ts,
        y0=midpoint, y1=midpoint,
        line=dict(color="rgba(99,102,241,0.4)", width=1, dash="dash"),
    )

    fig.add_annotation(
        x=next_ts, y=upper,
        text=f"  <b>${upper:,.0f}</b>",
        showarrow=False,
        font=dict(size=12, color="#a5b4fc"),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=4,
        xanchor="left", yanchor="middle",
    )
    fig.add_annotation(
        x=next_ts, y=lower,
        text=f"  <b>${lower:,.0f}</b>",
        showarrow=False,
        font=dict(size=12, color="#a5b4fc"),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=4,
        xanchor="left", yanchor="middle",
    )
    fig.add_annotation(
        x=next_ts, y=midpoint,
        text="  forecast zone",
        showarrow=False,
        font=dict(size=9, color="#4a4a7a"),
        xanchor="left", yanchor="middle",
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=False,
            color="#333",
            tickfont=dict(size=10, color="#444"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.04)",
            color="#333",
            tickfont=dict(size=10, color="#444"),
            tickformat="$,.0f",
        ),
        margin=dict(l=0, r=68, t=4, b=4),
        height=600,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=dict(displayModeBar=False),
    )

if bt and "recent" in bt:
    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
    table_html = "<style>.pred-row:hover { background: rgba(255,255,255,0.025); } .custom-scrollbar::-webkit-scrollbar { width: 3px; } .custom-scrollbar::-webkit-scrollbar-track { background: transparent; } .custom-scrollbar::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.06); border-radius: 4px; } .custom-scrollbar::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.12); }</style>"
    table_html += "<div class='card' style='min-height:auto; padding:24px 28px;'>"
    table_html += "<div class='card-label'>Recent Predictions</div>"
    table_html += "<div class='custom-scrollbar' style='overflow-x: auto;'>"
    table_html += "<table style='width:100%; font-size:0.75rem; color:#c0c0d8; border-collapse:collapse; margin-top:8px;'>"
    table_html += "<tr style='border-bottom:1px solid rgba(255,255,255,0.03); color:#484860; text-align:left; background:transparent;'><th style='padding:12px 16px 12px 0; font-weight:500; text-align:left;'>Target Time (UTC)</th><th style='padding:12px 16px; font-weight:500; text-align:right;'>Pred Low</th><th style='padding:12px 16px; font-weight:500; text-align:right;'>Pred High</th><th style='padding:12px 16px; font-weight:500; text-align:right;'>Actual Close</th><th style='padding:12px 0 12px 16px; font-weight:500; text-align:center; width:80px;'>Status</th></tr>"
    
    for r in reversed(bt["recent"]):
        if r.get("actual") is None or np.isnan(r.get("actual", np.nan)):
            status, status_color, actual_str = "Pending", "#94a3b8", "-"
        else:
            status = "Hit" if r["covered"] else "Miss"
            status_color = "#6ee7b7" if r["covered"] else "#fca5a5"
            actual_str = f"${r['actual']:,.0f}"
            
        ts = r["timestamp"].replace("T", " ")[:16]
        
        table_html += f"<tr class='pred-row' style='border-bottom:1px solid rgba(255,255,255,0.015); transition:background 0.15s ease;'><td style='padding:12px 16px 12px 0; text-align:left;'><span style='color:#8b8b9d;'>{ts}</span></td><td style='padding:12px 16px; font-variant-numeric:tabular-nums; text-align:right;'>${r['lower']:,.0f}</td><td style='padding:12px 16px; font-variant-numeric:tabular-nums; text-align:right;'>${r['upper']:,.0f}</td><td style='padding:12px 16px; font-variant-numeric:tabular-nums; text-align:right;'>{actual_str}</td><td style='padding:12px 0 12px 16px; color:{status_color}; text-align:center;'>{status}</td></tr>"
        
    table_html += "</table></div></div>"
    st.markdown(table_html, unsafe_allow_html=True)

# bottom details
st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)

bd1, bd2 = st.columns(2)

with bd1:
    st.markdown(f"""
    <div class='card' style='padding:18px 24px;'>
        <div class='card-label' style='font-size:0.6rem;'>Model Inputs</div>
        <div class='detail-row'><span class='detail-label'>&#963; (sigma)</span><span class='detail-val'>{sigma:.6f}</span></div>
        <div class='detail-row'><span class='detail-label'>&#956; (mu)</span><span class='detail-val'>{mu:.6f}</span></div>
        <div class='detail-row'><span class='detail-label'>Vol window</span><span class='detail-val'>24 bars &middot; 1h</span></div>
        <div class='detail-row' style='border:none;'><span class='detail-label'>Simulations</span><span class='detail-val'>10,000 paths</span></div>
    </div>
    """, unsafe_allow_html=True)

with bd2:
    st.markdown(f"""
    <div class='card' style='padding:18px 24px;'>
        <div class='card-label' style='font-size:0.6rem;'>Interval</div>
        <div class='detail-row'><span class='detail-label'>Lower bound (2.5th pct)</span><span class='detail-val'>${lower:,.2f}</span></div>
        <div class='detail-row'><span class='detail-label'>Upper bound (97.5th pct)</span><span class='detail-val'>${upper:,.2f}</span></div>
        <div class='detail-row'><span class='detail-label'>Width</span><span class='detail-val'>${width:,.2f} ({width_pct:.2f}%)</span></div>
        <div class='detail-row' style='border:none;'><span class='detail-label'>Distribution</span><span class='detail-val'>Student-t (df = 4)</span></div>
    </div>
    """, unsafe_allow_html=True)
