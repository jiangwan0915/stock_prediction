"""Streamlit 界面主题与样式组件。"""

import streamlit as st

THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
    .stApp { background: linear-gradient(165deg, #0c1222 0%, #151d32 45%, #1a2332 100%); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    .hero {
        background: linear-gradient(135deg, rgba(59,130,246,0.18), rgba(139,92,246,0.12));
        border: 1px solid rgba(96,165,250,0.25);
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25);
    }
    .hero h1 { color: #f8fafc !important; font-size: 1.75rem !important; font-weight: 700 !important; margin: 0 0 0.35rem 0 !important; }
    .hero p { color: #94a3b8; margin: 0; font-size: 0.95rem; }
    .disclaimer {
        background: rgba(251,191,36,0.08);
        border-left: 4px solid #fbbf24;
        border-radius: 0 10px 10px 0;
        padding: 0.65rem 1rem;
        color: #fcd34d;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: rgba(30,41,59,0.65);
        border: 1px solid rgba(148,163,184,0.15);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card .label { color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .metric-card .value { color: #f1f5f9; font-size: 1.35rem; font-weight: 700; }
    .metric-card .delta { color: #60a5fa; font-size: 0.8rem; margin-top: 0.2rem; }
    .section-hint {
        background: rgba(59,130,246,0.1);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        color: #93c5fd;
        font-size: 0.9rem;
        border: 1px solid rgba(59,130,246,0.2);
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(15,23,42,0.6); border-radius: 12px; padding: 6px; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #3b82f6, #6366f1) !important; color: white !important; }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        border: none; border-radius: 10px; font-weight: 600;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_disclaimer(text: str) -> None:
    st.markdown(f'<div class="disclaimer">{text}</div>', unsafe_allow_html=True)


def render_metric_row(items: list[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        delta_html = f'<div class="delta">{delta}</div>' if delta else ""
        col.markdown(
            f'<div class="metric-card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div>{delta_html}</div>',
            unsafe_allow_html=True,
        )


def section_hint(text: str) -> None:
    st.markdown(f'<div class="section-hint">{text}</div>', unsafe_allow_html=True)
