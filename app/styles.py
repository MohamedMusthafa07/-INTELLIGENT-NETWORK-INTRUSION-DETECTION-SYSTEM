"""Enterprise cybersecurity UI theme for NIDS Streamlit dashboard."""
import streamlit as st

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricValue"] {
        color: #38BDF8;
        font-weight: 700;
    }
    .nids-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-normal {
        background-color: #064E3B;
        color: #34D399;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-malicious {
        background-color: #7F1D1D;
        color: #FCA5A5;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
"""


def apply_theme() -> None:
    """Inject custom cybersecurity CSS theme."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
