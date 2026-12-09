"""AI BOJ: Japanese macroeconomic policy simulator and structural IS–LM model."""
from dataclasses import asdict
import html
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from historical_events import period_baseline
from scenario_pages import future_baseline_form, render_scenario

from config import get_reference
from model import (
    apply_shocks, solve, is_interest, lm_interest, price_level,
    baseline_checks,
)

st.set_page_config(
    page_title="AI BOJ | Macroeconomic Policy Simulator",
    page_icon="🏛️", layout="wide", initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Themes: Classic (blue), Western Purple, Dark mode. Chosen under "Themes" in the sidebar.
# The choice is read from the previous run's widget state, so it applies on the next render.
# ---------------------------------------------------------------------------
THEME_OPTIONS = ["Classic (blue)", "Western Purple", "Dark mode"]
_theme_state = st.session_state.get("theme_choice", THEME_OPTIONS[0])
THEME = _theme_state if _theme_state in THEME_OPTIONS else THEME_OPTIONS[0]

PALETTES = {
    "Classic (blue)": dict(
        # page / text tokens (used by the shared home-page and table CSS)
        bg="#ffffff", surface="#ffffff", head="#103866", strong="#13263d", label="#103866", primary="#103866",
        accent="#2365bd", ink="#1d2b3e", soft="#65748a", tint="#f5f8fd", tint2="#e6f0fc", line="#dfe7f1",
        greyline="#e8edf5", onprimary="#ffffff",
        # chart colours
        template="plotly_white", is_curve="#2365bd", lm_curve="#1d2b3e", pc_curve="#087d71",
        marker_base="#1d2b3e", marker_scenario="#2365bd", grid="#e8edf5", axis="#bfcada", tick="#dce5f1",
        text="#465773", no_policy="#94a3b8", with_policy="#103866", zero="#bfcbd9", policy_text="#334155",
        policy_grid="#edf2f7", hover_bg="#ffffff", hover_border="#103866", hover_text="#102a4c"),
    "Western Purple": dict(
        bg="#FFFFFF", surface="#FFFFFF", sidebar="#F4F2F8", header_bg="rgba(255,255,255,.96)",
        head="#4F2683", strong="#201436", label="#4F2683", primary="#4F2683", primary_hover="#201436",
        accent="#8F55E0", ink="#000000", soft="rgba(0,0,0,.66)", tint="#F4F2F8", tint2="#EAE5F0", line="#DCD4E6",
        greyline="#D3D3D4", onprimary="#FFFFFF", sky="#7DEAFB", banner_from="#201436", banner_to="#4F2683",
        shadow="rgba(79,38,131,.08)", tick="#818284", kpi_from="#FFFFFF", slider_filter="hue-rotate(55deg)", radio_filter="hue-rotate(55deg)",
        template="plotly_white", is_curve="#4F2683", lm_curve="#8F55E0", pc_curve="#201436",
        marker_base="#201436", marker_scenario="#F0A757", grid="#E4E4E5", axis="#D3D3D4",
        text="rgba(0,0,0,.78)", no_policy="#818284", with_policy="#4F2683", zero="#D3D3D4", policy_text="rgba(0,0,0,.78)",
        policy_grid="#E4E4E5", hover_bg="#FFFFFF", hover_border="#4F2683", hover_text="#201436"),
    "Dark mode": dict(
        bg="#14101e", surface="#1d1630", sidebar="#181225", header_bg="rgba(20,16,30,.96)",
        head="#d9ccff", strong="#f3efff", label="#c4adff", primary="#8F55E0", primary_hover="#a878ff",
        accent="#a878ff", ink="#ebe7f5", soft="rgba(235,231,245,.72)", tint="#221a38", tint2="#2c2248", line="#3d3262",
        greyline="#352c55", onprimary="#FFFFFF", sky="#7DEAFB", banner_from="#2a1b4d", banner_to="#4F2683",
        shadow="rgba(0,0,0,.40)", tick="#9a94ab", kpi_from="#1d1630", slider_filter="hue-rotate(55deg) brightness(1.7)", radio_filter="hue-rotate(55deg) brightness(1.2)",
        template="plotly_dark", is_curve="#a878ff", lm_curve="#e9e2ff", pc_curve="#7DEAFB",
        marker_base="#e9e2ff", marker_scenario="#F0A757", grid="rgba(255,255,255,.10)", axis="rgba(255,255,255,.35)",
        text="rgba(235,231,245,.88)", no_policy="#9b97a8", with_policy="#a878ff", zero="rgba(255,255,255,.35)",
        policy_text="rgba(235,231,245,.88)", policy_grid="rgba(255,255,255,.10)",
        hover_bg="#2a2040", hover_border="#a878ff", hover_text="#f3efff"),
}
PAL = PALETTES[THEME]
BLUE, INK, GREEN, GRID = PAL["is_curve"], PAL["lm_curve"], PAL["pc_curve"], PAL["grid"]
NAVY, MUTED, BASE = PAL["head"], PAL["soft"], PAL["no_policy"]

CLASSIC_CSS = """
:root{--boj:#103866;--bojblue:#2365bd;--bojed:#dfe8f4;--ink:#1d2b3e;--muted:#64748b}
html,body,[class*="css"],.stApp{font-family:'Segoe UI',Inter,Arial,sans-serif;color:var(--ink)}
.stApp{background:#fff}
header[data-testid="stHeader"]{background:rgba(255,255,255,.94);border-bottom:1px solid #e5ebf4}
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1650px;padding:4rem 2.2rem 3.2rem}
[data-testid="stSidebar"]{background:linear-gradient(155deg,#f8fafe 0%,#f2f6fc 100%);border-right:1px solid #e1e8f2}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:1.1rem .9rem 1.5rem}
[data-testid="stSidebar"] label{font-size:.82rem}
[data-testid="stSidebar"] [data-testid="stSlider"]{margin-bottom:.25rem}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stWidgetLabel"] p{font-size:.82rem;font-weight:600;color:#24364f}
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-baseweb="slider"]{padding-top:0.45rem}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]{background:#2b72c8!important}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"]{font-size:.68rem}
[data-testid="stSidebar"] div[data-testid="stRadio"] label{border-radius:9px;padding:.30rem .45rem;margin:.12rem 0}
[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked){background:#dceafc}
[data-testid="stSidebar"] div[data-testid="stRadio"] label p{font-size:.91rem;font-weight:560}
[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p{color:#103866;font-weight:750}
[data-testid="stSidebar"] div[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p{line-height:1.38}
[data-testid="stSidebar"] div[data-testid="stRadio"] input{accent-color:#2469bb}
[data-testid="stSidebar"] button[kind="secondary"], [data-testid="stSidebar"] button[kind="primary"]{border-radius:8px;font-weight:650}
[data-testid="stSidebar"] button[kind="primary"]{background:var(--boj);border:1px solid var(--boj)}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid #dce4ed;border-radius:9px;background:#fff}
.stButton button{border-radius:9px;font-weight:650}
.boj-header{display:flex;align-items:center;justify-content:center;gap:20px;padding:10px 0 16px;margin-bottom:16px;border-bottom:1px solid #d8e2ef}
.boj-brand-mark{font-size:40px;line-height:1;filter:grayscale(1);opacity:.75}
.boj-brand-text{border-left:2px solid #c2cfe2;padding-left:19px}
.boj-brand-title{font-family:Georgia,'Times New Roman',serif;font-size:29px;line-height:1.13;letter-spacing:-.6px;color:#101926;font-weight:700}
.boj-brand-sub{font-size:13px;color:#59687b;margin-top:4px;letter-spacing:.3px}
.boj-page-title{font-family:Georgia,'Times New Roman',serif;font-size:29px;font-weight:750;line-height:1.18;color:#0e1c2e;margin:5px 0 5px}
.boj-page-sub{color:#65748a;font-size:13px;margin-bottom:18px}
.boj-section{font-size:15px;font-weight:750;color:#18283e;margin:14px 0 8px}
.boj-side-title{font-size:14px;font-weight:800;color:#172b44;margin:6px 0 9px}
.boj-hairline{border-top:1px solid #dce5f1;margin:15px 0 17px}
.boj-pill{display:inline-block;background:#103866;color:#fff;padding:6px 11px;border-radius:6px;font-size:12px;font-weight:700;white-space:nowrap}
.boj-soft-pill{display:inline-block;background:#e6f0fc;color:#154a84;padding:5px 10px;border-radius:7px;font-size:11px;font-weight:700}
.boj-card{border:1px solid #dfe7f1;border-radius:13px;background:#fff;padding:16px 18px;box-shadow:0 2px 6px rgba(26,48,79,.055);margin-bottom:14px}
.boj-card-heading{font-size:17px;font-weight:760;color:#13263d}
.boj-card-desc{font-size:12px;color:#6a788b;margin:3px 0 6px}
.boj-kpi{min-height:116px;border:1px solid #dbe7f5;border-radius:12px;background:linear-gradient(130deg,#f8fbff,#e9f2fd);padding:15px 17px;margin-bottom:12px}
.boj-kpi-label{font-size:12px;color:#33465e;font-weight:650}
.boj-kpi-value{font-size:29px;font-weight:750;letter-spacing:-1px;color:#122339;margin-top:8px;line-height:1.12}
.boj-kpi-foot{font-size:11px;color:#68788d;margin-top:9px}
.boj-tiny{font-size:11px;color:#7a8799}
.boj-note{font-size:11px;color:#6d7e92;margin-top:5px}
.boj-placeholder{background:#f5f8fd;border:1px dashed #bfd0e6;border-radius:10px;padding:20px 18px;color:#556780;font-size:13px;line-height:1.6}
.boj-feature-list{background:#f2f7fd;border-radius:8px;padding:10px 13px;margin:7px 0;color:#234365;font-size:12px;line-height:1.8}
.boj-summary-line{background:#f5f8fd;border-radius:8px;padding:11px 14px;margin:5px 0;font-size:13px;color:#1b3451}
.boj-card-tab{display:flex;align-items:center;gap:10px;border-bottom:1px solid #e5edf6;padding-bottom:11px;margin-bottom:10px}
.boj-table{border-collapse:collapse;width:100%;font-size:12px}
.boj-table td{border-bottom:1px solid #e5ebf3;padding:8px 7px}
.boj-table td:first-child{color:#6c7b8e}
.boj-table td:last-child{font-weight:600;color:#253e5c;text-align:right}
div[data-testid="stPlotlyChart"]{border-radius:8px;overflow:hidden}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:10px;border-bottom:1px solid #dfe8f3}
[data-testid="stTabs"] button{font-weight:600;color:#42556e;border-radius:8px 8px 0 0;padding:8px 13px}
[data-testid="stTabs"] button[aria-selected="true"]{background:#e6f0fc;color:#103866}
@media (max-width:1000px){.block-container{padding:.6rem 1rem 2rem}.boj-brand-title{font-size:22px}.boj-page-title{font-size:23px}}


/* V7.1: fallback visual styling when Streamlit Cloud has not received
   .streamlit/config.toml.  Native widgets should NOT default to red. */
[data-testid="stAppViewContainer"], .stApp {background:#ffffff!important;color:#1d2b3e!important}
[data-testid="stHeader"] {background-color:#ffffff!important;border-bottom:1px solid #dee6f2!important}
[data-testid="stSidebar"] {background:#f5f8fd!important;border-right:1px solid #dde6f2!important}
[data-testid="stSidebar"] * {accent-color:#2365bd}
[data-testid="stSlider"] [role="slider"] {background-color:#2365bd!important;border-color:#2365bd!important;box-shadow:0 0 0 1px #2365bd!important}
[data-testid="stSlider"] [data-baseweb="slider"] [style*="background"] {accent-color:#2365bd!important}
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="rgb(255, 75, 75)"],
[data-testid="stSlider"] [data-baseweb="slider"] div[style*="rgb(255,75,75)"] {background:#2365bd!important}
[data-testid="stSlider"] [data-testid="stThumbValue"] {color:#103866!important}
[data-testid="stSlider"] [data-testid="stTickBar"] {color:#66778e!important}
button[kind="primary"],button[data-testid="baseButton-primary"],
[data-testid="stButton"] button[kind="primary"] {background:#103866!important;color:#ffffff!important;border:1px solid #103866!important}
button[kind="primary"]:hover,button[data-testid="baseButton-primary"]:hover {background:#185394!important;border-color:#185394!important}
button[kind="secondary"],button[data-testid="baseButton-secondary"] {color:#103866!important;background:#ffffff!important;border:1px solid #c8d6e8!important}
button[kind="secondary"]:hover,button[data-testid="baseButton-secondary"]:hover {border-color:#2365bd!important;color:#2365bd!important}
[data-testid="stTabs"] button[aria-selected="true"] {background:#e5f0ff!important;color:#103866!important;border-bottom:2px solid #2365bd!important}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#2365bd!important}
[data-testid="stTabs"] button:hover {color:#103866!important}
[data-testid="stRadio"] label:has(input:checked) {background:#dceafc!important}
[data-testid="stRadio"] input {accent-color:#2365bd!important}
.boj-header {position:relative;z-index:1;padding:16px 0 22px!important;margin-top:0!important;margin-bottom:18px!important;background:#ffffff!important}
.boj-brand-title{color:#101926!important}
.boj-brand-sub{color:#59687b!important}
.boj-page-title{color:#0e1c2e!important}
.boj-kpi{background:linear-gradient(130deg,#f8fbff,#eaf2fc)!important;border:1px solid #dce7f5!important}
[data-testid="stVerticalBlockBorderWrapper"] > div,
[data-testid="stContainer"] {border-color:#dfe7f1}
[data-testid="stPlotlyChart"] {background:#fff}
"""

# Full stylesheet for the Purple and Dark themes (Classic keeps CLASSIC_CSS above, unchanged).
THEMED_CSS = Template("""
:root{--primary:$primary;--accent:$accent;--ink:$ink}
html,body,[class*="css"],.stApp{font-family:'Segoe UI',Inter,Arial,sans-serif;color:$ink}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:$bg!important;color:$ink}
header[data-testid="stHeader"],[data-testid="stHeader"]{background:$header_bg!important;border-bottom:1px solid $line!important}
[data-testid="stHeader"] *,[data-testid="stToolbar"] *{color:$ink!important}
#MainMenu,footer{visibility:hidden}
.block-container{max-width:1650px;padding:4rem 2.2rem 3.2rem}

/* native text */
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stWidgetLabel"] p,.stApp label{color:$ink}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:$strong}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *{color:$soft!important}
.stApp .katex,.stApp .katex *{color:$ink!important}

/* Sidebar */
[data-testid="stSidebar"]{background:$sidebar!important;border-right:1px solid $line!important}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding:1.1rem .9rem 1.5rem}
[data-testid="stSidebar"] label{font-size:.82rem}
[data-testid="stSidebar"] [data-testid="stSlider"]{margin-bottom:.25rem}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stWidgetLabel"] p{font-size:.82rem;font-weight:600;color:$strong}
[data-testid="stSidebar"] [data-testid="stSlider"] div[data-baseweb="slider"]{padding-top:0.45rem}
[data-testid="stSlider"] [data-testid="stThumbValue"],[data-testid="stSlider"] [data-testid="stSliderThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p{color:$ink!important;font-weight:700}
[data-testid="stSlider"] [data-testid="stTickBar"],[data-testid="stSlider"] [data-testid="stSliderTickBar"],
[data-testid="stSlider"] [data-testid="stSliderTickBar"] p{color:$tick!important}
/* Streamlit draws slider and radio controls in its own navy (config.toml); shift them toward the theme colour */
[data-testid="stSlider"] div[data-rac][style*="position: relative"],[data-testid="stSlider"] [data-baseweb="slider"]{filter:$slider_filter}
[data-testid="stRadio"] [data-testid="stRadioOption"] > div > div:first-child,[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child{filter:$radio_filter}
[data-testid="stSidebar"] div[data-testid="stRadio"] label{border-radius:9px;padding:.30rem .45rem;margin:.12rem 0}
[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked),
[data-testid="stRadio"] label:has(input:checked){background:$tint2!important}
[data-testid="stSidebar"] div[data-testid="stRadio"] label p{font-size:.91rem;font-weight:560}
[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) p{color:$label;font-weight:750}
[data-testid="stSidebar"] div[data-testid="stRadio"] [data-testid="stMarkdownContainer"] p{line-height:1.38}
[data-testid="stExpander"] details{background:$surface!important;border:1px solid $line!important;border-radius:9px}
[data-testid="stExpander"] summary{background:$surface!important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:$ink!important}
[data-testid="stSidebarCollapseButton"] *,[data-testid="stSidebarHeader"] *,[data-testid="collapsedControl"] *{color:$ink!important}
[data-testid="stAlert"]{background:$tint2!important;border:1px solid $line!important;border-radius:10px}
[data-testid="stAlert"],[data-testid="stAlert"] *{color:$ink!important}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:$line!important;border-radius:13px}

/* Buttons */
.stButton button,[data-testid="stSidebar"] button[kind="secondary"],[data-testid="stSidebar"] button[kind="primary"]{border-radius:9px;font-weight:650}
button[kind="primary"],button[data-testid="baseButton-primary"],[data-testid="stButton"] button[kind="primary"]{background:$primary!important;color:$onprimary!important;border:1px solid $primary!important}
button[kind="primary"]:hover,button[data-testid="baseButton-primary"]:hover{background:$primary_hover!important;border-color:$primary_hover!important}
button[kind="secondary"],button[data-testid="baseButton-secondary"],[data-testid="stDownloadButton"] button{color:$label!important;background:$surface!important;border:1px solid $line!important}
button[kind="secondary"]:hover,button[data-testid="baseButton-secondary"]:hover,[data-testid="stDownloadButton"] button:hover{border-color:$accent!important;color:$accent!important}
button[kind="secondary"] *,[data-testid="stDownloadButton"] button *{color:inherit!important}
button[kind="primary"] *{color:$onprimary!important}

/* Masthead */
.boj-header{display:flex;align-items:center;justify-content:center;gap:20px;padding:20px 26px 21px!important;margin:0 0 20px!important;
  background:linear-gradient(120deg,$banner_from 0%,$banner_to 100%)!important;border-radius:14px;border-bottom:4px solid $sky;position:relative;z-index:1}
.boj-brand-mark{font-size:40px;line-height:1}
.boj-brand-text{border-left:2px solid rgba(255,255,255,.45);padding-left:19px}
.boj-brand-title{font-family:Georgia,'Times New Roman',serif;font-size:29px;line-height:1.13;letter-spacing:-.6px;color:#ffffff!important;font-weight:700}
.boj-brand-sub{font-size:13px;color:rgba(255,255,255,.85)!important;margin-top:4px;letter-spacing:.3px}

/* Headlines and containers */
.boj-page-title{font-family:Georgia,'Times New Roman',serif;font-size:29px;font-weight:750;line-height:1.18;color:$head!important;margin:5px 0 5px;display:inline-block;border-bottom:3px solid $sky;padding-bottom:3px}
.boj-page-sub{color:$soft;font-size:13px;margin:6px 0 18px}
.boj-section{font-size:15px;font-weight:750;color:$head;margin:16px 0 9px;border-left:4px solid $accent;padding-left:10px}
.boj-side-title{font-size:14px;font-weight:800;color:$strong;margin:6px 0 9px}
.boj-hairline{border-top:1px solid $line;margin:15px 0 17px}
.boj-pill{display:inline-block;background:$primary;color:$onprimary;padding:6px 11px;border-radius:6px;font-size:12px;font-weight:700;white-space:nowrap}
.boj-soft-pill{display:inline-block;background:$tint2;color:$label;padding:5px 10px;border-radius:7px;font-size:11px;font-weight:700}
.boj-card{border:1px solid $line;border-radius:13px;background:$surface;padding:16px 18px;box-shadow:0 2px 8px $shadow;margin-bottom:14px}
.boj-card-heading{font-size:17px;font-weight:760;color:$strong}
.boj-card-desc{font-size:12px;color:$soft;margin:3px 0 6px}
.boj-kpi{min-height:116px;border:1px solid $line;border-left:5px solid $primary;border-radius:12px;background:linear-gradient(130deg,$kpi_from,$tint2)!important;padding:15px 17px;margin-bottom:12px}
.boj-kpi-label{font-size:12px;color:$label;font-weight:700}
.boj-kpi-value{font-size:29px;font-weight:750;letter-spacing:-1px;color:$strong;margin-top:8px;line-height:1.12}
.boj-kpi-foot{font-size:11px;color:$soft;margin-top:9px}
.boj-tiny{font-size:11px;color:$soft}
.boj-note{font-size:11px;color:$soft;margin-top:5px}
.boj-placeholder{background:$tint;border:1px dashed $accent;border-radius:10px;padding:20px 18px;color:$strong;font-size:13px;line-height:1.6}
.boj-feature-list{background:$tint;border-radius:8px;padding:10px 13px;margin:7px 0;color:$strong;font-size:12px;line-height:1.8}
.boj-summary-line{background:$tint;border-left:3px solid $accent;border-radius:8px;padding:11px 14px;margin:5px 0;font-size:13px;color:$strong}
.boj-card-tab{display:flex;align-items:center;gap:10px;border-bottom:1px solid $line;padding-bottom:11px;margin-bottom:10px}
.boj-table{border-collapse:collapse;width:100%;font-size:12px}
.boj-table td{border-bottom:1px solid $greyline;padding:8px 7px}
.boj-table td:first-child{color:$soft}
.boj-table td:last-child{font-weight:600;color:$strong;text-align:right}
div[data-testid="stPlotlyChart"],[data-testid="stPlotlyChart"]{border-radius:8px;overflow:hidden;background:$surface}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:10px;border-bottom:1px solid $line}
[data-testid="stTabs"] button{font-weight:600;color:$soft;border-radius:8px 8px 0 0;padding:8px 13px}
[data-testid="stTabs"] button[aria-selected="true"]{background:$tint2!important;color:$label!important;border-bottom:2px solid $primary!important}
@media (max-width:1000px){.block-container{padding:.6rem 1rem 2rem}.boj-brand-title{font-size:22px}.boj-page-title{font-size:23px}}
""")

# Dark mode extras: Streamlit's own widgets assume a light page.
DARK_EXTRA_CSS = """
[data-testid="stDataFrame"]{filter:invert(.92) hue-rotate(180deg)}
[data-testid="stSidebar"] [data-testid="stExpander"] details{background:#1d1630!important}
"""

# Home page, navigation cards and the sidebar parameter table (all themes)
HOME_CSS = Template("""
.boj-hero{background:$tint;border:1px solid $line;border-left:6px solid $primary;border-radius:14px;padding:24px 28px;margin:4px 0 22px}
.boj-eyebrow{font-size:11px;font-weight:800;letter-spacing:1.6px;color:$accent;text-transform:uppercase;margin-bottom:8px}
.boj-hero-title{font-family:Georgia,'Times New Roman',serif;font-size:28px;line-height:1.2;font-weight:750;color:$head;margin-bottom:10px}
.boj-hero-text{font-size:14.5px;line-height:1.65;color:$ink;max-width:980px}
.boj-nav-title{font-family:Georgia,'Times New Roman',serif;font-size:21px;line-height:1.25;font-weight:750;color:$strong;margin:12px 0 4px}
.boj-nav-tag{font-size:13.5px;line-height:1.4;color:$soft;margin-bottom:12px;min-height:2.8em}
.boj-nav-list{margin:0 0 14px;padding-left:19px;min-height:10.6em;font-size:13px;line-height:1.7;color:$ink}
.boj-hero-note{font-size:12.5px;line-height:1.55;color:$soft;margin-top:12px;max-width:980px}
.boj-nav-step{display:block;font-size:11px;font-weight:800;letter-spacing:1.3px;color:$accent;text-transform:uppercase;margin:12px 0 0}
.boj-step{position:relative;background:$surface;border:1px solid $line;border-radius:12px;padding:14px 16px;min-height:11.4em;margin-bottom:14px}
.boj-step.flow::after{content:"\\203A";position:absolute;right:-15px;top:50%;transform:translateY(-50%);font-size:26px;font-weight:700;color:$accent}
.boj-step-num{display:inline-block;width:26px;height:26px;line-height:26px;text-align:center;border-radius:50%;background:$primary;color:$onprimary;font-weight:800;font-size:13px;margin-bottom:8px}
.boj-step-title{font-size:14px;font-weight:750;color:$strong;margin-bottom:4px}
.boj-step-text{font-size:12.5px;line-height:1.55;color:$soft}
@media (max-width:1400px){.boj-nav-title{min-height:2.55em}.boj-nav-tag{min-height:4.3em}.boj-nav-list{min-height:15.6em}.boj-step{min-height:14.5em}}
@media (max-width:1100px){.boj-nav-list{min-height:19em}.boj-step{min-height:17em}}
[data-testid="stSidebar"] table.boj-table{border:none;margin:0}
[data-testid="stSidebar"] table.boj-table td{border:none;border-bottom:1px solid $greyline;padding:6px 5px;background:transparent;white-space:nowrap}
[data-testid="stSidebar"] table.boj-table tr:last-child td{border-bottom:none}
""")


def theme_css():
    """CSS for the active theme."""
    base = CLASSIC_CSS if THEME == "Classic (blue)" else THEMED_CSS.substitute(PAL)
    extra = DARK_EXTRA_CSS if THEME == "Dark mode" else ""
    return base + extra + HOME_CSS.substitute(PAL)


st.markdown("<style>" + theme_css() + "</style>", unsafe_allow_html=True)


def header():
    st.markdown('''<div class="boj-header"><div class="boj-brand-mark">🏛️</div>
    <div class="boj-brand-text"><div class="boj-brand-title">AI BOJ Macroeconomic Policy Simulator</div>
    <div class="boj-brand-sub">Bank of Japan &nbsp;|&nbsp; Macroeconomic Policy Project</div></div></div>''', unsafe_allow_html=True)


def page_title(title, subtitle, icon="▥"):
    st.markdown(f'<div class="boj-page-title">{icon}&nbsp; {html.escape(title)}</div><div class="boj-page-sub">{html.escape(subtitle)}</div>',unsafe_allow_html=True)


def card_heading(label, description="", pill=None):
    badge=f'<span class="boj-pill">{html.escape(pill)}</span>' if pill else ''
    st.markdown(f'<div class="boj-card-tab">{badge}<div><div class="boj-card-heading">{html.escape(label)}</div><div class="boj-card-desc">{html.escape(description)}</div></div></div>',unsafe_allow_html=True)


def kpi(label, value, sub="", icon="▥"):
    st.markdown(f'''<div class="boj-kpi"><div class="boj-kpi-label">{icon} &nbsp;{html.escape(label)}</div>
        <div class="boj-kpi-value">{html.escape(str(value))}</div><div class="boj-kpi-foot">{html.escape(sub)}</div></div>''', unsafe_allow_html=True)


# Readable hover boxes: opaque white, navy border, larger dark text.
HOVERLABEL=dict(bgcolor=PAL["hover_bg"],bordercolor=PAL["hover_border"],
                font=dict(family="Segoe UI, Arial",size=14,color=PAL["hover_text"]),
                align="left",namelength=-1)

# Interactive toolbar for the two main diagrams: pan first (and active by default), then box-zoom,
# zoom in/out, reset and save. The scroll wheel also zooms.
ZOOM_CONFIG={"displayModeBar":True,"displaylogo":False,"scrollZoom":True,"doubleClick":"reset",
             "modeBarButtons":[["pan2d","zoom2d","zoomIn2d","zoomOut2d","resetScale2d","toImage"]],
             "toImageButtonOptions":{"format":"png","scale":2}}
ZOOM_HINT="Drag to pan · scroll wheel to zoom · magnifier tool for box-zoom · double-click to reset"


def fig_style(fig, height=340, mini=False):
    fig.update_layout(
        height=height, template=PAL["template"], paper_bgcolor=PAL["surface"], plot_bgcolor=PAL["surface"],
        margin=dict(l=48 if not mini else 27,r=14,t=28 if not mini else 15,b=46 if not mini else 24),
        font=dict(family="Segoe UI, Arial",size=11 if not mini else 9,color=PAL["text"]),
        showlegend=not mini, legend=dict(orientation="h",x=0.0,y=-.27,font=dict(size=10,color=PAL["text"])),
        hovermode="x unified",hoverlabel=HOVERLABEL,
        dragmode="pan" if not mini else False,
        modebar=dict(bgcolor="rgba(0,0,0,0)",color=PAL["axis"],activecolor=PAL["is_curve"]),
    )
    fig.update_xaxes(tickfont=dict(color=PAL["text"]),title_font=dict(color=PAL["text"]),showline=True,linecolor=PAL["axis"],gridcolor=GRID,zeroline=False,ticks="outside",tickcolor=PAL["tick"])
    fig.update_yaxes(tickfont=dict(color=PAL["text"]),title_font=dict(color=PAL["text"]),showline=True,linecolor=PAL["axis"],gridcolor=GRID,zeroline=False,ticks="outside",tickcolor=PAL["tick"])
    return fig


def _domain(base, scenario, p0, p1):
    center=(base.y+scenario.y)*.5
    span=max(.15,abs(base.y-scenario.y)*3.2, center*.28)
    low=max(max(p0.g,p1.g)+.002,center-span/2)
    high=min(min(p0.a1,p1.a1)*.94,center+span/2)
    if high<low+.02:
        low=max(max(p0.g,p1.g)+.001,min(base.y,scenario.y)*.92)
        high=min(min(p0.a1,p1.a1)*.99,max(base.y,scenario.y)*1.08)
    return np.linspace(low,high,200)


def equilibrium_markers(fig, base, scen, price=False):
    same=abs(base.y-scen.y)<1e-7 and abs((base.p if price else base.i)-(scen.p if price else scen.i))<1e-7
    for eq,name,color in [(base,"E₀",PAL["marker_base"])]+([] if same else [(scen,"E₁",PAL["marker_scenario"])]):
        yval=(eq.p*100 if price else eq.i*100)
        fig.add_trace(go.Scatter(x=[eq.y],y=[yval],mode="markers+text",name=name,
            marker=dict(color=color,size=11,line=dict(color=PAL["surface"],width=1.5)),text=[name],
            textposition="top right",showlegend=False,hovertemplate=f"<b>{name} equilibrium</b><br>Y = %{{x:.4f}}<br>{'Price level' if price else 'Interest rate'} = %{{y:.3f}}{'' if price else '%'}<extra></extra>"))
        fig.add_shape(type="line",x0=eq.y,x1=eq.y,y0=0 if not price else min(base.p,scen.p)*100-6,y1=yval,
            line=dict(color=color,width=1,dash="dot",))
    return fig


def draw_is_lm(base,scen,p0,p1,mini=False):
    xs=_domain(base,scen,p0,p1)
    fig=go.Figure()
    changed=any(abs(getattr(p0,k)-getattr(p1,k))>1e-10 for k in ('a1','a2','beta','money','g','pi_e','chi','lam','mu','eta','p_sticky','nx','cost_wedge','financing'))
    variants=[(p0,base,"Baseline","dot",.65),(p1,scen,"Scenario","solid",1)] if changed else [(p0,base,"Baseline","solid",1)]
    for par,eq,label,dash,opacity in variants:
        iv=np.array([is_interest(float(x),par) for x in xs])*100
        lv=np.array([lm_interest(float(x),eq.p,par) for x in xs])*100
        fig.add_trace(go.Scatter(x=xs,y=iv,name="IS · "+label,mode="lines",line=dict(color=BLUE,width=2.8,dash=dash),opacity=opacity,hovertemplate="%{y:.3f}%"))
        fig.add_trace(go.Scatter(x=xs,y=lv,name="LM · "+label,mode="lines",line=dict(color=INK,width=2.8,dash=dash),opacity=opacity,hovertemplate="%{y:.3f}%"))
    equilibrium_markers(fig,base,scen)
    fig.update_xaxes(title=None if mini else "Current output Y (model units)",hoverformat=".4f")
    fig.update_yaxes(title=None if mini else "Nominal interest rate i (%)",hoverformat=".3f")
    # Prevent extreme curve tails from flattening the interesting range near equilibrium.
    rates=[base.i*100,scen.i*100]; pad=max(1.8,abs(rates[1]-rates[0])*2.8)
    fig.update_yaxes(range=[min(rates)-pad,max(rates)+pad])
    return fig_style(fig,220 if mini else 360,mini=mini)


def draw_pc(base,scen,p0,p1,mini=False):
    xs=_domain(base,scen,p0,p1)
    fig=go.Figure()
    changed=any(abs(getattr(p0,k)-getattr(p1,k))>1e-10 for k in ('a1','a2','beta','money','g','pi_e','chi','lam','mu','eta','p_sticky','nx','cost_wedge','financing'))
    variants=[(p0,base,"Baseline","dot",.65),(p1,scen,"Scenario","solid",1)] if changed else [(p0,base,"Baseline","solid",1)]
    for par,eq,label,dash,opacity in variants:
        vals=[]
        for x in xs:
            try:
                val=price_level(float(x),eq.i,par)
                vals.append(val*100 if np.isfinite(val) and 0<val<4 else np.nan)
            except (ValueError,ZeroDivisionError,OverflowError):
                vals.append(np.nan)
        fig.add_trace(go.Scatter(x=xs,y=vals,name="PC · "+label,mode="lines",line=dict(color=GREEN,width=2.8,dash=dash),opacity=opacity,hovertemplate="%{y:.2f}"))
    equilibrium_markers(fig,base,scen,price=True)
    levels=[base.p*100,scen.p*100];pad=max(5,abs(levels[1]-levels[0])*2.8)
    fig.update_yaxes(range=[min(levels)-pad,max(levels)+pad],title=None if mini else "Price level (baseline index = 100)")
    fig.update_xaxes(title=None if mini else "Current output Y (model units)",hoverformat=".4f")
    fig.update_yaxes(hoverformat=".2f")
    return fig_style(fig,220 if mini else 360,mini=mini)


if "baseline_kind" not in st.session_state:
    st.session_state.baseline_kind="future"
kind = st.session_state.baseline_kind
active_baseline = st.session_state.get("active_saved_baseline") or period_baseline(kind)
baseline = active_baseline.params
coverage = "Saved in this session" if kind == "saved" else get_reference(kind).coverage
if "shocks" not in st.session_state:
    st.session_state.shocks={"a1":0.,"a2":0.,"money":0.,"g":0.,"pi_e":0.,"beta":baseline.beta}


def reset_shocks(kind, saved=None):
    st.session_state.baseline_kind=kind
    st.session_state.active_saved_baseline = saved
    params = saved.params if saved else get_reference(kind).params
    for key in st.session_state.shocks:
        # beta is a level (baseline 0.9975); every other shock is a change from zero.
        reset_value=params.beta if key=="beta" else 0.0
        st.session_state.shocks[key]=reset_value
        st.session_state["shock_"+key]=reset_value


SHOCK_DEFS=[
    ("a1","Current productivity · A₁ (%)",-20.,20.,1.),
    ("a2","Future productivity · A₂ (%)",-20.,20.,1.),
    ("money","Money supply · Mˢ (%)",-20.,20.,1.),
    ("g","Government spending · G (%)",-20.,20.,1.),
    ("pi_e","Expected inflation · πᵉ (pp)",-3.,3.,.25),
    ("beta","Discount factor · β (level)",0.90,1.00,.0005),   # beta is a level, not a percentage
]


def shock_controls():
    """Economic Shock Controls: sliders plus reset, shown in the sidebar on the IS–LM and Policy pages."""
    st.markdown('<div class="boj-side-title">☷ &nbsp; Economic Shock Controls</div>',unsafe_allow_html=True)
    for key,label,low,high,step in SHOCK_DEFS:
        extra={"format":"%.4f"} if key=="beta" else {}
        st.session_state.shocks[key]=st.slider(label,min_value=low,max_value=high,
            value=float(max(low,min(high,st.session_state.shocks[key]))),step=step,key="shock_"+key,**extra)
    selected_key="reset_"+st.session_state.baseline_kind
    st.markdown(
        f'<style>.st-key-{selected_key} button {{'
        f'border:2px solid {PAL["primary"]}!important;'
        f'box-shadow:inset 0 0 0 1px {PAL["primary"]}!important;'
        f'}}</style>',
        unsafe_allow_html=True,
    )
    st.caption("Reset to baseline")
    left,right=st.columns(2)
    left.button("Historical",key="reset_historical",on_click=reset_shocks,
                args=("historical",),type="primary" if kind=="historical" else "secondary",use_container_width=True)
    right.button("Future",key="reset_future",on_click=reset_shocks,
                 args=("future",),type="primary" if kind=="future" else "secondary",use_container_width=True)
    saved = st.session_state.get("future_baselines", {})
    if saved:
        with st.expander("Load a saved baseline"):
            name = st.selectbox("Saved baseline", list(saved))
            st.button("Load baseline", on_click=reset_shocks, args=("saved", saved[name]))
    st.caption(f"Active: {active_baseline.name} · {coverage}")


def baseline_parameter_table(p):
    """Baseline parameters as a grouped, labelled table (symbol, meaning, value)."""
    groups=[
        ("Preferences & technology",[
            ("β","Discount factor",f"{p.beta:.4f}"),
            ("η","Demand elasticity",f"{p.eta:g}"),
            ("χ","Leisure weight",f"{p.chi:.3f}"),
            ("A₁","Productivity, now",f"{p.a1:.3f}"),
            ("A₂","Productivity, next",f"{p.a2:.3f}")]),
        ("Prices & money",[
            ("μ","Sticky-price share",f"{p.mu:g}"),
            ("Pˢ","Sticky price level",f"{p.p_sticky:.3f}"),
            ("Mˢ","Money supply",f"{p.money:.3f}"),
            ("λ","Money-demand scale",f"{p.lam:.4f}")]),
        ("Government & expectations",[
            ("G","Gov. spending",f"{p.g:.4f}"),
            ("πᵉ","Expected inflation",f"{p.pi_e*100:.3f}%")]),
    ]
    rows=""
    for title,items in groups:
        rows+=f'<tr><td colspan="3" style="text-align:left;font-weight:750;color:{PAL["head"]};padding-top:11px;border-bottom:2px solid {PAL["line"]}">{title}</td></tr>'
        rows+="".join(f'<tr><td>{sym}</td><td style="color:{PAL["ink"]}">{name}</td><td>{val}</td></tr>' for sym,name,val in items)
    st.markdown(f'<table class="boj-table">{rows}</table>',unsafe_allow_html=True)
    st.markdown(f'<div class="boj-note">{html.escape(active_baseline.name)} · {html.escape(coverage)}</div>',unsafe_allow_html=True)


def render_main_model():
    with st.sidebar:
        shock_controls()
        with st.expander("Baseline parameters"):
            baseline_parameter_table(baseline)
    eq0=solve(baseline)
    try:
        par1=apply_shocks(baseline,st.session_state.shocks)
        eq1=solve(par1,reference_y=eq0.y)
        scenario_error=None
    except (ValueError,OverflowError,ZeroDivisionError) as exc:
        scenario_error=str(exc)
        par1=baseline
        eq1=eq0
    if scenario_error:
        st.error(scenario_error)
        st.info("Reset the shocks or reduce the magnitude to restore a feasible equilibrium.")
    left,right=st.columns(2,gap="medium")
    with left:
        with st.container(border=True):
            card_heading("IS–LM Diagram","Equilibrium in the goods and money markets",pill="IS–LM")
            st.plotly_chart(draw_is_lm(eq0,eq1,baseline,par1),use_container_width=True,config=ZOOM_CONFIG)
            st.caption(ZOOM_HINT)
    with right:
        with st.container(border=True):
            card_heading("Phillips Curve · Price Level","Price adjustment and current economic activity",pill="PRICE LEVEL")
            st.plotly_chart(draw_pc(eq0,eq1,baseline,par1),use_container_width=True,config=ZOOM_CONFIG)
            st.caption(ZOOM_HINT)
    st.markdown('<div class="boj-section">▥ &nbsp; Scenario Results</div>',unsafe_allow_html=True)
    a,b,c=st.columns(3,gap="medium")
    with a:kpi("Output (Y)",f"{eq1.y:.3f}",f"Baseline {eq0.y:.3f}   ·   Δ {eq1.y-eq0.y:+.3f}","▥")
    with b:kpi("Nominal interest (i)",f"{eq1.i*100:.2f}%",f"Baseline {eq0.i*100:.2f}%   ·   Δ {(eq1.i-eq0.i)*100:+.2f} pp","↗")
    with c:kpi("Price level (P)",f"{eq1.p*100:.2f}",f"Baseline {eq0.p*100:.2f}   ·   Δ {(eq1.p-eq0.p)*100:+.2f}","◇")
    a,b,c=st.columns(3,gap="medium")
    with a:kpi("Consumption (c₁)",f"{eq1.c1:.3f}",f"Baseline {eq0.c1:.3f} · Δ {eq1.c1-eq0.c1:+.3f}","◫")
    with b:kpi("Investment (K)",f"{eq1.k:.3f}",f"Baseline {eq0.k:.3f} · Δ {eq1.k-eq0.k:+.3f}","▥")
    with c:kpi("Labor (L)",f"{eq1.labor:.3f}",f"Baseline {eq0.labor:.3f} · Δ {eq1.labor-eq0.labor:+.3f}","♙")
    with st.expander("All equilibrium values and structural equations"):
        items=[("Output Y",eq0.y,eq1.y,"model units"),("Nominal interest i",eq0.i*100,eq1.i*100,"%"),
            ("Price level",eq0.p*100,eq1.p*100,"index"),("Investment K",eq0.k,eq1.k,"model units"),
            ("Consumption c₁",eq0.c1,eq1.c1,"model units"),("Consumption c₂",eq0.c2,eq1.c2,"model units"),
            ("Labor L",eq0.labor,eq1.labor,"share"),("Real interest r",eq0.r*100,eq1.r*100,"%")]
        st.dataframe(pd.DataFrame([{"Variable":name,"Baseline":round(x0,5),"Scenario":round(x1,5),"Change":round(x1-x0,5),"Unit":unit} for name,x0,x1,unit in items]),
            hide_index=True,use_container_width=True)
        st.latex(r"A_2F_2'(K)=1+r,\quad u'(c_1)=\beta(1+r)u'(c_2)")
        st.latex(r"Y_1=c_1+K+G,\quad c_2=\frac{A_2}{2}\sqrt K,\quad Y_1=A_1L")
        st.latex(r"\frac{M^S}{P}=\frac{\lambda Y_1}{1+i},\quad r=i-\pi^e")
        st.latex(r"P=\frac{\mu P^S}{1-(1-\mu)\frac{\eta}{\eta-1}\frac{\chi c_1}{A_1-Y_1}}")
        st.caption("Maximum baseline equation residual: " + f"{max(abs(v) for v in baseline_checks(baseline,eq0).values()):.2e}")
    st.markdown('''<div class="boj-note">Charting convention: LM holds each scenario’s equilibrium price fixed; PC holds the corresponding scenario’s investment/interest conditions fixed. Model equilibria are solved jointly. The selected period baseline is reverse-calibrated to average quarterly Japanese targets. Scenario changes are model results.</div>''',unsafe_allow_html=True)

    with st.expander("Save a baseline"):
        future_baseline_form(period_baseline(), par1, scenario_error)
    if not scenario_error:
        render_scenario("main", page_title, fig_style, draw_is_lm, draw_pc, ZOOM_CONFIG,
                        slider_baseline=active_baseline, slider_values=st.session_state.shocks)


if "_pending_nav" in st.session_state:
    st.session_state["page_nav"]=st.session_state.pop("_pending_nav")

with st.sidebar:
    st.markdown('<div class="boj-side-title">▧ &nbsp; Navigation</div>',unsafe_allow_html=True)
    page=st.radio("Navigation",["Home (Overview)","Main Model — IS–LM","Historical Shocks","Possible Future Shocks"],label_visibility="collapsed",key="page_nav")
    with st.expander("Themes"):
        st.radio("Colour theme",THEME_OPTIONS,key="theme_choice",label_visibility="collapsed")
        st.caption("Applies to the whole app, including the charts.")
    st.markdown('<div class="boj-hairline"></div>',unsafe_allow_html=True)

with st.container():
    header()

if page.startswith("Home"):
    st.markdown('''<div class="boj-hero">
        <div class="boj-eyebrow">Welcome</div>
        <div class="boj-hero-title">Explore how Japan’s economy responds to shocks and policy</div>
        <div class="boj-hero-text">This simulator is built on a two-period IS–LM model with partially sticky prices,
        calibrated to Japanese data. Adjust the shock sliders, then use the same settings to compare quarterly policies in the
        Main Model. Replay documented episodes from Japan’s history against observed data, or start with a future shock preset.</div>
        <div class="boj-hero-note">Every result comes from the same equilibrium solver. Each quarter is solved as its own
        equilibrium, so these are scenario comparisons, not forecasts.</div>
        </div>''',unsafe_allow_html=True)

    st.markdown('<div class="boj-section">Where would you like to start?</div>',unsafe_allow_html=True)
    st.caption("New here? Begin with the Main Model, then replay history, then look ahead. You can also jump straight to any page.")
    destinations=[
        ("home_model","Main Model — IS–LM","Build a scenario","Adjust the sliders to see the equilibrium, then compare quarterly policies.",
         ["Switch between historical and future baselines and combine six shocks",
          "Test a policy or solve for the change needed to reach a target",
          "Save a quick equilibrium as a baseline for later scenarios"],"Open the Main Model  →"),
        ("home_history","Historical Shocks","Step 2 · Replay","Replay documented episodes and compare them with what actually happened.",
         ["Choose the 2008 financial crisis or the 2014 oil-price decline",
          "Compare with BOJ decisions and observed GDP, CPI and rates",
          "Edit the shock sizes and try your own policy response"],"Open Historical Shocks  →"),
        ("home_future","Possible Future Shocks","Step 3 · Look ahead","Build a shock path and choose how policy responds.",
         ["Start from the 2024–2026 reference or a baseline you saved",
          "Presets include AI adoption, an oil-price rise or a global recession",
          "Set policy yourself, or let the solver hit a target"],"Open Possible Future Shocks  →"),
    ]
    for column,(key,label,step,tag,points,button) in zip(st.columns(3,gap="medium"),destinations):
        with column, st.container(border=True):
            bullets="".join(f"<li>{html.escape(p)}</li>" for p in points)
            st.markdown(f'<span class="boj-nav-step">{html.escape(step)}</span><div class="boj-nav-title">{html.escape(label)}</div>'
                        f'<div class="boj-nav-tag">{html.escape(tag)}</div><ul class="boj-nav-list">{bullets}</ul>',unsafe_allow_html=True)
            if st.button(button,use_container_width=True,type="primary",key=key):
                st.session_state["_pending_nav"]=label
                st.rerun()

    st.markdown('<div class="boj-section">How a scenario works</div>',unsafe_allow_html=True)
    workflow=[("1","Pick a baseline","Japan’s 2024–2026 reference, a pre-event reference for history, or a scenario you saved."),
              ("2","Add shocks","Change productivity, money, spending, expected inflation or β. Choose when each starts and how long it lasts."),
              ("3","Choose a policy response","Do nothing, set the money supply, overnight rate or government purchases, or let the solver hit a target."),
              ("4","Compare the results","See baseline, shock-only and policy paths side by side, inspect any quarter’s diagram and download the data.")]
    for position,(column,(num,title,text)) in enumerate(zip(st.columns(4,gap="medium"),workflow)):
        with column:
            flow="" if position==len(workflow)-1 else " flow"
            st.markdown(f'<div class="boj-step{flow}"><div class="boj-step-num">{num}</div><div class="boj-step-title">{title}</div><div class="boj-step-text">{text}</div></div>',unsafe_allow_html=True)
    st.caption("Start a custom experiment with the Main Model sliders. The Historical and Future pages provide event assumptions and presets.")
    st.link_button(
        "Open the illustrated user manual (PDF)",
        "https://github.com/zgloriay/AI_BOJ/blob/main/docs/AI_BOJ_Illustrated_User_Manual.pdf",
    )

elif page.startswith("Main"):
    page_title("Main Model — IS–LM","Build a custom scenario with the structural IS–LM model","⌁")
    render_main_model()

elif page=="Historical Shocks":
    render_scenario("history",page_title,fig_style,draw_is_lm,draw_pc,ZOOM_CONFIG)

elif page=="Possible Future Shocks":
    render_scenario("future",page_title,fig_style,draw_is_lm,draw_pc,ZOOM_CONFIG)
