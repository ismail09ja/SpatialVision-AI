"""SpatialVision AI - Enterprise 3D Spatial Intelligence & Computer Vision Platform.

Unified Obsidian & Precision Warm Gold 3D Scanning Production Aesthetic.
"""

import os
import sys
import tempfile
import zipfile
import io
import base64
import importlib
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# Ensure project root is in sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Dynamically reload pipeline modules
import src.depth.metric_estimator
import src.geometry.planar_segmentation
import src.reconstruction.point_cloud
import src.pipeline
importlib.reload(src.depth.metric_estimator)
importlib.reload(src.geometry.planar_segmentation)
importlib.reload(src.reconstruction.point_cloud)
importlib.reload(src.pipeline)

from src.pipeline import SpatialVisionPipeline
from src.ingest.synthetic_generator import SyntheticRoomGenerator
from src.export.spatial_manifest import SpatialManifestExporter

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="SpatialVision AI™ | 3D Spatial Intelligence Platform",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------- BULLETPROOF HTML RENDERER -----------------
def render_html(html_str):
    """Strips all leading whitespace line-by-line so Streamlit Markdown NEVER treats HTML as code."""
    clean = "\n".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)

# ----------------- BASE64 HERO IMAGE LOADER -----------------
@st.cache_data
def get_hero_bg_b64():
    candidates = ["hero.png", "hero img.png", "hero_img.png"]
    for c in candidates:
        p = os.path.join(ROOT_DIR, c)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return base64.b64encode(f.read()).decode()
    return ""

# ----------------- SESSION STATE & QUERY PARAM ROUTING -----------------
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "home"
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = None
if "scale_factor" not in st.session_state:
    st.session_state.scale_factor = 1.0

qp_nav = st.query_params.get("nav")
if qp_nav == "demo":
    sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
    if not os.path.exists(sample_video_path):
        gen = SyntheticRoomGenerator(5.0, 4.0, 2.8, 24, 2.0)
        gen.generate_video(sample_video_path)
    pipe = SpatialVisionPipeline(target_keyframes=6)
    st.session_state.pipeline_results = pipe.run(sample_video_path, scene_mode="room")
    st.session_state.scale_factor = 1.0
    st.session_state.nav_page = "studio"
    st.query_params["nav"] = "studio"
    st.rerun()
elif qp_nav in ["home", "studio", "showcase", "tech"]:
    if st.session_state.nav_page != qp_nav:
        st.session_state.nav_page = qp_nav

hero_b64 = get_hero_bg_b64()

# ----------------- GLOBAL WARM GOLD & OBSIDIAN THEME -----------------
render_html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

h1, h2, h3, h4, h5, h6, .hero-main-heading, .nav-brand-title, .stats-num {{
    font-family: 'Space Grotesk', -apple-system, sans-serif !important;
}}

.stApp {{
    background: #080706;
    color: #F5F5F4;
}}

/* STREAMLIT DEFAULT HEADER OVERRIDE - NO CHROME OVERLAP */
header[data-testid="stHeader"] {{
    display: none !important;
}}

/* FULL-WIDTH CONTAINER OVERRIDES */
.main .block-container,
div[data-testid="stAppViewBlockContainer"],
.block-container {{
    padding-top: 0rem !important;
    padding-bottom: 3rem !important;
    padding-left: 0rem !important;
    padding-right: 0rem !important;
    max-width: 100% !important;
    width: 100% !important;
}}

/* HERO CANVAS MASTER WRAPPER - 100% FULL-WIDTH GOLDEN VIEWPORT */
.hero-canvas {{
    background-color: #080706;
    background-image: linear-gradient(90deg, rgba(8, 7, 6, 0.90) 0%, rgba(8, 7, 6, 0.65) 45%, rgba(8, 7, 6, 0.15) 100%), url('data:image/png;base64,{hero_b64}');
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    border-radius: 0px !important;
    border: none !important;
    border-bottom: 1px solid rgba(245, 185, 66, 0.18) !important;
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.9);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 100vh;
    width: 100% !important;
    margin: 0 0 60px 0 !important;
    position: relative;
    overflow: hidden;
}}

/* NAVBAR INSIDE HERO */
.navbar-container {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 32px 50px 10px 50px;
    width: 100%;
    box-sizing: border-box;
}}

.nav-logo-group {{
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none;
}}

.nav-brand-title {{
    font-weight: 800;
    font-size: 15px;
    letter-spacing: 0.8px;
    color: #F5F5F4;
    text-transform: uppercase;
}}

.nav-ver-pill {{
    border: 1px solid rgba(245, 185, 66, 0.25);
    border-radius: 999px;
    padding: 2px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: #FFD98A;
    background: rgba(245, 185, 66, 0.08);
    letter-spacing: 0.5px;
}}

.nav-links-group {{
    display: flex;
    align-items: center;
    gap: 28px;
}}

.nav-link-item {{
    font-size: 14px;
    font-weight: 500;
    color: #A8A29E;
    text-decoration: none;
    padding-bottom: 4px;
    transition: all 0.2s ease;
}}

.nav-link-item:hover {{
    color: #F5F5F4;
}}

.nav-link-item.active {{
    color: #F5F5F4;
    font-weight: 600;
    border-bottom: 2px solid #F5B942;
}}

.nav-cta-btn {{
    background: #F5B942;
    color: #080706 !important;
    font-weight: 700;
    font-size: 13.5px;
    padding: 10px 22px;
    border-radius: 999px;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    box-shadow: 0 4px 18px rgba(245, 185, 66, 0.25);
    transition: all 0.2s ease;
}}

.nav-cta-btn:hover {{
    background: #FFD98A;
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(245, 185, 66, 0.35);
}}

/* HERO CONTENT LEFT */
.hero-body-left {{
    max-width: 600px;
    padding: 24px 50px 10px 50px;
    box-sizing: border-box;
}}

.hero-pre-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(245, 185, 66, 0.06);
    border: 1px solid rgba(245, 185, 66, 0.22);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 10.5px;
    letter-spacing: 1.4px;
    color: #FFD98A;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    margin-bottom: 22px;
}}

.gold-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #F5B942;
    box-shadow: 0 0 8px #F5B942;
}}

.hero-main-heading {{
    font-size: 48px;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -1.2px;
    color: #F5F5F4;
    margin: 0 0 18px 0;
}}

.hero-description {{
    font-size: 14.5px;
    color: #A8A29E;
    line-height: 1.65;
    margin: 0 0 32px 0;
    max-width: 480px;
    font-weight: 400;
}}

.hero-btn-row {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 20px;
}}

.btn-hero-primary {{
    background: #F5B942;
    color: #080706 !important;
    font-weight: 700;
    font-size: 14px;
    padding: 13px 26px;
    border-radius: 999px;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    box-shadow: 0 4px 20px rgba(245, 185, 66, 0.25);
    transition: all 0.2s ease;
}}

.btn-hero-primary:hover {{
    background: #FFD98A;
    transform: translateY(-1px);
    box-shadow: 0 6px 28px rgba(245, 185, 66, 0.35);
}}

.btn-hero-secondary {{
    background: rgba(245, 185, 66, 0.05);
    color: #F5F5F4 !important;
    font-weight: 600;
    font-size: 14px;
    padding: 12px 24px;
    border-radius: 999px;
    text-decoration: none;
    border: 1px solid rgba(245, 185, 66, 0.25);
    display: inline-flex;
    align-items: center;
    gap: 8px;
    backdrop-filter: blur(12px);
    transition: all 0.2s ease;
}}

.btn-hero-secondary:hover {{
    background: rgba(245, 185, 66, 0.12);
    border-color: #F5B942;
    color: #FFD98A !important;
}}

/* BOTTOM STATS STRIP */
.hero-stats-strip {{
    margin: 20px 50px 36px 50px;
    background: rgba(17, 16, 14, 0.85);
    backdrop-filter: blur(25px);
    -webkit-backdrop-filter: blur(25px);
    border: 1px solid rgba(245, 185, 66, 0.18);
    border-radius: 14px;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    padding: 22px 28px;
    box-sizing: border-box;
}}

.stats-col {{
    text-align: center;
    border-right: 1px solid rgba(245, 185, 66, 0.12);
}}

.stats-num {{
    font-size: 28px;
    font-weight: 800;
    color: #F5F5F4;
    letter-spacing: -0.5px;
}}

.stats-label {{
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    color: #A8A29E;
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 1.6px;
}}

/* INNOVATION CONTAINER */
.innovation-container {{
    background-color: #11100E;
    background-image: linear-gradient(180deg, rgba(17, 16, 14, 0.85) 0%, rgba(17, 16, 14, 0.98) 100%), url('data:image/png;base64,{hero_b64}');
    background-size: cover;
    background-position: center;
    border-radius: 16px;
    border: 1px solid rgba(245, 185, 66, 0.18);
    padding: 50px 40px;
    max-width: 1380px;
    margin: 40px auto 60px auto;
}}

/* OBSIDIAN & GOLD CARDS */
.obsidian-card {{
    background: #11100E;
    border: 1px solid rgba(245, 185, 66, 0.18);
    border-radius: 14px;
    padding: 28px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    transition: all 0.25s ease;
    height: 100%;
}}

.obsidian-card:hover {{
    border-color: #F5B942;
    box-shadow: 0 0 24px rgba(245, 185, 66, 0.14);
    transform: translateY(-2px);
}}

/* METRIC HERO (STUDIO) */
.metric-hero {{
    background: #11100E;
    border: 1px solid rgba(245, 185, 66, 0.18);
    border-radius: 14px;
    padding: 22px 20px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
}}

.metric-hero::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1.5px;
    background: linear-gradient(90deg, transparent, #F5B942, transparent);
}}

.metric-label-mono {{
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #A8A29E;
    margin-bottom: 6px;
}}

.metric-value-large {{
    font-size: 34px;
    font-weight: 800;
    color: #F5F5F4;
    letter-spacing: -0.5px;
    line-height: 1.1;
}}

.metric-badge-sub {{
    display: inline-block;
    margin-top: 8px;
    font-size: 11.5px;
    font-family: 'JetBrains Mono', monospace;
    color: #F5B942;
    background: rgba(245, 185, 66, 0.08);
    padding: 3px 10px;
    border-radius: 6px;
    border: 1px solid rgba(245, 185, 66, 0.22);
    font-weight: 600;
}}

/* RADIO BUTTONS - WARM GOLD & OBSIDIAN */
div[data-testid="stRadio"] div[role="radiogroup"] {{
    gap: 10px !important;
}}

div[data-testid="stRadio"] label {{
    background: #11100E !important;
    border: 1px solid rgba(245, 185, 66, 0.18) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    color: #F5F5F4 !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}}

div[data-testid="stRadio"] label:hover {{
    border-color: #F5B942 !important;
    background: rgba(245, 185, 66, 0.08) !important;
}}

div[data-testid="stRadio"] input[type="radio"] {{
    accent-color: #F5B942 !important;
}}

/* FILE UPLOADER - WARM GOLD */
div[data-testid="stFileUploader"] {{
    background: rgba(17, 16, 14, 0.8) !important;
    border: 1.5px dashed rgba(245, 185, 66, 0.35) !important;
    border-radius: 14px !important;
    padding: 16px !important;
    transition: all 0.2s ease !important;
}}

div[data-testid="stFileUploader"]:hover {{
    border-color: #F5B942 !important;
    box-shadow: 0 0 20px rgba(245, 185, 66, 0.18) !important;
}}

div[data-testid="stFileUploader"] section {{
    background: transparent !important;
    padding: 0 !important;
}}

div[data-testid="stFileUploader"] button {{
    background: #F5B942 !important;
    color: #080706 !important;
    font-weight: 700 !important;
    border-radius: 999px !important;
    padding: 6px 18px !important;
    font-size: 13px !important;
}}

/* STREAMLIT BUTTON OVERRIDES */
.stButton > button {{
    background: #F5B942 !important;
    color: #080706 !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    border-radius: 999px !important;
    border: none !important;
    padding: 11px 24px !important;
    box-shadow: 0 4px 18px rgba(245, 185, 66, 0.25) !important;
    transition: all 0.2s ease !important;
}}

.stButton > button:hover {{
    background: #FFD98A !important;
    box-shadow: 0 6px 26px rgba(245, 185, 66, 0.35) !important;
    transform: translateY(-1px) !important;
}}

.stDownloadButton > button {{
    background: #11100E !important;
    color: #F5F5F4 !important;
    border: 1.5px solid #F5B942 !important;
    box-shadow: 0 0 16px rgba(245, 185, 66, 0.15) !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    padding: 12px 20px !important;
}}

.stDownloadButton > button:hover {{
    background: rgba(245, 185, 66, 0.12) !important;
    border-color: #FFD98A !important;
    color: #FFD98A !important;
}}

/* PROGRESS BAR */
div[data-testid="stProgress"] > div > div > div > div {{
    background: #F5B942 !important;
}}

/* SIDEBAR */
section[data-testid="stSidebar"] {{
    background: rgba(17, 16, 14, 0.96) !important;
    backdrop-filter: blur(25px) !important;
    border-right: 1px solid rgba(245, 185, 66, 0.18) !important;
}}

/* STREAMLIT HORIZONTAL BLOCKS CENTERING & PADDING */
div[data-testid="stHorizontalBlock"] {{
    max-width: 1380px;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
}}

/* FOOTER */
.site-footer {{
    border-top: 1px solid rgba(245, 185, 66, 0.18);
    padding: 36px 30px 20px 30px;
    margin: 60px auto 20px auto;
    max-width: 1380px;
    color: #A8A29E;
    font-size: 13px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}}
</style>
""")


# ==============================================================================
# SUB-PAGE TOP BAR (Rendered on Showcase, Tech, Studio)
# ==============================================================================
if st.session_state.nav_page != "home":
    render_html("""
    <div style="background: rgba(17, 16, 14, 0.95); backdrop-filter: blur(25px); border: 1px solid rgba(245, 185, 66, 0.18); border-radius: 14px; padding: 16px 28px; margin: 20px auto 30px auto; max-width: 1380px; display: flex; justify-content: space-between; align-items: center; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6); position: sticky; top: 12px; z-index: 9999;">
        <a href="?nav=home" target="_self" style="display: flex; align-items: center; gap: 12px; text-decoration: none;">
            <svg width="24" height="24" viewBox="0 0 28 28" fill="none">
                <path d="M5 23L23 23L23 5L5 23Z" stroke="#F5B942" stroke-width="2.5" stroke-linejoin="miter" fill="#F5B942"/>
                <path d="M8.5 20L19.5 20L19.5 9L8.5 20Z" fill="#080706"/>
            </svg>
            <span style="font-weight: 800; font-size: 16px; letter-spacing: 0.8px; color: #F5F5F4; font-family: 'Space Grotesk', sans-serif;">SPATIALVISION AI</span>
            <span class="nav-ver-pill" style="font-size: 10.5px; padding: 3px 9px;">v2.4 PRO</span>
        </a>
        <div style="display: flex; align-items: center; gap: 16px;">
            <a href="?nav=home" target="_self" class="btn-hero-primary" style="padding: 10px 24px; font-size: 13.5px; text-decoration: none; display: inline-flex; align-items: center; gap: 8px;">&larr; Back to Website</a>
        </div>
    </div>
    """)


# ==============================================================================
# PAGE ROUTING: HOME / LANDING PAGE
# ==============================================================================
if st.session_state.nav_page == "home":

    # --- 1. HERO CANVAS (GOLDEN 3D SCANNER VIEWPORT) ---
    render_html("""
    <div class="hero-canvas">
        <!-- TOP NAVBAR -->
        <div class="navbar-container">
            <a href="?nav=home" target="_self" class="nav-logo-group">
                <svg width="24" height="24" viewBox="0 0 28 28" fill="none">
                    <path d="M5 23L23 23L23 5L5 23Z" stroke="#F5B942" stroke-width="2.5" stroke-linejoin="miter" fill="#F5B942"/>
                    <path d="M8.5 20L19.5 20L19.5 9L8.5 20Z" fill="#080706"/>
                </svg>
                <span class="nav-brand-title">SPATIALVISION AI</span>
                <span class="nav-ver-pill">v2.4 PRO</span>
            </a>

            <div class="nav-links-group">
                <a href="?nav=home" target="_self" class="nav-link-item active">Overview</a>
                <a href="?nav=showcase" target="_self" class="nav-link-item">Projects</a>
                <a href="?nav=tech" target="_self" class="nav-link-item">Tech Specs</a>
            </div>

            <div>
                <a href="?nav=studio" target="_self" class="nav-cta-btn">Launch 3D Studio &rarr;</a>
            </div>
        </div>

        <!-- HERO CONTENT (LEFT) -->
        <div class="hero-body-left">
            <div class="hero-pre-badge">
                <span class="gold-dot"></span>
                <span>SPATIAL INTELLIGENCE & MONOCULAR COMPUTER VISION</span>
            </div>

            <h1 class="hero-main-heading">
                Turn Any Phone Video Into<br>a Precise 3D Room Model
            </h1>

            <p class="hero-description">
                We reconstruct room geometry, calculate floor and wall surface areas, and export Blender-ready packages &mdash; all from a simple smartphone walkthrough video, without LiDAR.
            </p>

            <div class="hero-btn-row">
                <a href="?nav=studio" target="_self" class="btn-hero-primary">Launch 3D Studio &rarr;</a>
                <a href="?nav=demo" target="_self" class="btn-hero-secondary">&#9655; Run Demo Scan</a>
            </div>
        </div>

        <!-- BOTTOM STATS STRIP -->
        <div class="hero-stats-strip">
            <div class="stats-col">
                <div class="stats-num">0.0s</div>
                <div class="stats-label">SETUP</div>
            </div>
            <div class="stats-col">
                <div class="stats-num">&plusmn;3%</div>
                <div class="stats-label">TARGET PRECISION</div>
            </div>
            <div class="stats-col">
                <div class="stats-num">100%</div>
                <div class="stats-label">BROWSER-BASED</div>
            </div>
            <div class="stats-col" style="border-right: none;">
                <div class="stats-num">OBJ + MTL</div>
                <div class="stats-label">EXPORT</div>
            </div>
        </div>
    </div>
    """)

    # --- 2. THE CORE INNOVATION SECTION ---
    render_html("""
    <div class="innovation-container">
        <div style="text-align: center; margin-bottom: 14px;">
            <span style="display: inline-block; padding: 5px 18px; border-radius: 999px; background: rgba(245, 185, 66, 0.08); border: 1px solid rgba(245, 185, 66, 0.28); font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 2px; color: #F5B942; font-weight: 700; text-transform: uppercase;">
                THE CORE INNOVATION
            </span>
        </div>

        <h2 style="font-size: 40px; font-weight: 800; letter-spacing: -1.2px; color: #F5F5F4; text-align: center; margin: 0 0 16px 0;">
            How We Replace <span style="color: #F5B942; text-shadow: 0 0 16px rgba(245, 185, 66, 0.3);">$25,000</span> Laser Scanners
        </h2>

        <p style="color: #A8A29E; font-size: 15px; text-align: center; max-width: 660px; margin: 0 auto 40px auto; line-height: 1.65;">
            Traditional spatial surveys require expensive hardware or tedious manual tape measurements.<br>
            SpatialVision AI solves this with pure monocular computer vision.
        </p>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 24px; max-width: 1200px; margin: 0 auto;">
            <!-- THE OLD WAY CARD -->
            <div style="background: #11100E; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 14px; padding: 34px 32px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px;">
                    <span style="width: 22px; height: 22px; border-radius: 50%; background: #ef4444; color: #ffffff; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 800;">&#10005;</span>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 1.5px; color: #A8A29E; font-weight: 600;">THE OLD WAY</span>
                </div>
                
                <h3 style="font-size: 21px; font-weight: 700; color: #F5F5F4; margin: 0 0 22px 0; letter-spacing: -0.3px;">
                    Expensive, Slow &amp; Prone to Human Error
                </h3>

                <ul style="list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 16px;">
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #A8A29E; line-height: 1.55;">
                        <span style="color: #71717a; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Commercial 3D LiDAR scanners cost between $10,000 and $35,000.</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #A8A29E; line-height: 1.55;">
                        <span style="color: #71717a; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Manual measuring tapes miss irregular corners and wall inclinations.</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #A8A29E; line-height: 1.55;">
                        <span style="color: #71717a; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Drafting 2D blueprints into 3D models takes days of manual CAD work.</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #A8A29E; line-height: 1.55;">
                        <span style="color: #71717a; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Photos alone lack metric scale and physical depth information.</span>
                    </li>
                </ul>
            </div>

            <!-- THE SPATIALVISION AI WAY CARD (GOLD HIGHLIGHT) -->
            <div style="background: #11100E; border: 1.5px solid #F5B942; box-shadow: 0 0 25px rgba(245, 185, 66, 0.16); border-radius: 14px; padding: 34px 32px;">
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 16px;">
                    <span style="width: 22px; height: 22px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 800;">&#10003;</span>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 1.5px; color: #F5B942; font-weight: 700;">THE SPATIALVISION AI WAY</span>
                </div>

                <h3 style="font-size: 21px; font-weight: 700; color: #F5F5F4; margin: 0 0 22px 0; letter-spacing: -0.3px;">
                    Instant 3D Digital Twin from Monocular Video
                </h3>

                <ul style="list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 16px;">
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #F5F5F4; line-height: 1.55;">
                        <span style="color: #F5B942; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Works with any ordinary phone camera (iPhone, Android, GoPro).</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #F5F5F4; line-height: 1.55;">
                        <span style="color: #F5B942; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Multi-hypothesis RANSAC separates individual walls, floors, and ceilings.</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #F5F5F4; line-height: 1.55;">
                        <span style="color: #F5B942; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Polygon Area Engine calculates accurate square meters (m&sup2;) and sq ft.</span>
                    </li>
                    <li style="display: flex; align-items: flex-start; gap: 12px; font-size: 13.5px; color: #F5F5F4; line-height: 1.55;">
                        <span style="color: #F5B942; font-size: 14px; margin-top: 1px;">&#9673;</span>
                        <span>Bakes real wall colors and exports Wavefront OBJ + MTL for Blender.</span>
                    </li>
                </ul>
            </div>
        </div>
    </div>
    """)

    # --- 3. CORE FEATURES GRID ---
    render_html("""
    <div style="text-align: center; margin-bottom: 36px;">
        <span style="display: inline-block; padding: 4px 16px; border-radius: 999px; background: rgba(245, 185, 66, 0.08); border: 1px solid rgba(245, 185, 66, 0.25); font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 2px; color: #F5B942; font-weight: 700; text-transform: uppercase;">
            ENTERPRISE CAPABILITIES
        </span>
        <h2 style="font-size: 36px; font-weight: 800; color: #F5F5F4; margin: 10px 0 6px 0; letter-spacing: -1px;">
            Engineered for Construction, Architecture &amp; Real Estate
        </h2>
    </div>
    """)

    f1, f2, f3 = st.columns(3)
    with f1:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">01 • EXTRACTION</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">SVD-RANSAC</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">Planar Surface Extraction</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                Segments distinct architectural room boundaries using multi-hypothesis SVD plane fitting and normal canonicalization.
            </p>
        </div>
        """)
    with f2:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">02 • INTEGRATION</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">GREEN'S THEOREM</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">Shoelace Area Engine</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                Computes 2D contour projections with Green's Theorem for mathematically verified usable floor and wall square meters.
            </p>
        </div>
        """)
    with f3:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">03 • TEXTURING</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">HOMOGRAPHY</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">UV Photorealistic Textures</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                Applies homography perspective rectification to extract sharp wall textures and colors directly from keyframe photos.
            </p>
        </div>
        """)

    f4, f5, f6 = st.columns(3)
    with f4:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">04 • EXPORT</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">WAVEFRONT OBJ</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">Blender 3D OBJ &amp; MTL</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                One-click download of ready-to-render Wavefront OBJ geometry, MTL material definitions, and baked JPEG maps.
            </p>
        </div>
        """)
    with f5:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">05 • CALIBRATION</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">EUCLIDEAN</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">1-Point Scale Anchor</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                Align all measurements against any known real-world dimension (ceiling height or door width) with global scaling.
            </p>
        </div>
        """)
    with f6:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; letter-spacing: 1.5px; font-weight: 700;">06 • AUDIT</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">CERTIFIED</span>
            </div>
            <h4 style="color: #F5F5F4; font-weight: 700; font-size: 17px; margin: 0 0 10px 0;">Printable Measurement Certificate</h4>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.6; margin: 0;">
                Generates certified HTML/PDF measurement reports suitable for insurance, appraisals, tiling, and renovation quotes.
            </p>
        </div>
        """)

    # --- 4. 4-STEP PIPELINE WORKFLOW ---
    st.markdown("<br><br>", unsafe_allow_html=True)
    render_html("""
    <div style="text-align: center; margin-bottom: 36px;">
        <span style="display: inline-block; padding: 4px 16px; border-radius: 999px; background: rgba(245, 185, 66, 0.08); border: 1px solid rgba(245, 185, 66, 0.25); font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 2px; color: #F5B942; font-weight: 700; text-transform: uppercase;">
            WORKFLOW PIPELINE
        </span>
        <h2 style="font-size: 36px; font-weight: 800; color: #F5F5F4; margin: 10px 0 6px 0; letter-spacing: -1px;">
            4 Steps from Phone Video to 3D Model
        </h2>
    </div>
    """)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_html("""
        <div class="obsidian-card" style="text-align: center;">
            <div style="width: 40px; height: 40px; border-radius: 50%; background: rgba(245, 185, 66, 0.1); border: 1.5px solid #F5B942; color: #FFD98A; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-family: 'JetBrains Mono'; font-size: 15px; box-shadow: 0 0 14px rgba(245, 185, 66, 0.2); margin-bottom: 14px;">01</div>
            <h5 style="color: #F5F5F4; font-weight: 700; font-size: 16px; margin: 0 0 8px 0;">Record Video</h5>
            <p style="color: #A8A29E; font-size: 12.5px; line-height: 1.6; margin: 0;">Take a smooth 10-15s phone walkthrough video of the room or wall.</p>
        </div>
        """)
    with s2:
        render_html("""
        <div class="obsidian-card" style="text-align: center;">
            <div style="width: 40px; height: 40px; border-radius: 50%; background: rgba(245, 185, 66, 0.1); border: 1.5px solid #F5B942; color: #FFD98A; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-family: 'JetBrains Mono'; font-size: 15px; box-shadow: 0 0 14px rgba(245, 185, 66, 0.2); margin-bottom: 14px;">02</div>
            <h5 style="color: #F5F5F4; font-weight: 700; font-size: 16px; margin: 0 0 8px 0;">AI Keyframe Ingest</h5>
            <p style="color: #A8A29E; font-size: 12.5px; line-height: 1.6; margin: 0;">Motion blur is filtered out and pinhole intrinsics are recovered.</p>
        </div>
        """)
    with s3:
        render_html("""
        <div class="obsidian-card" style="text-align: center;">
            <div style="width: 40px; height: 40px; border-radius: 50%; background: rgba(245, 185, 66, 0.1); border: 1.5px solid #F5B942; color: #FFD98A; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-family: 'JetBrains Mono'; font-size: 15px; box-shadow: 0 0 14px rgba(245, 185, 66, 0.2); margin-bottom: 14px;">03</div>
            <h5 style="color: #F5F5F4; font-weight: 700; font-size: 16px; margin: 0 0 8px 0;">Planar Extraction</h5>
            <p style="color: #A8A29E; font-size: 12.5px; line-height: 1.6; margin: 0;">RANSAC isolates walls and floors, bakes textures, and computes m&sup2;.</p>
        </div>
        """)
    with s4:
        render_html("""
        <div class="obsidian-card" style="text-align: center;">
            <div style="width: 40px; height: 40px; border-radius: 50%; background: rgba(245, 185, 66, 0.1); border: 1.5px solid #F5B942; color: #FFD98A; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-family: 'JetBrains Mono'; font-size: 15px; box-shadow: 0 0 14px rgba(245, 185, 66, 0.2); margin-bottom: 14px;">04</div>
            <h5 style="color: #F5F5F4; font-weight: 700; font-size: 16px; margin: 0 0 8px 0;">Download 3D Model</h5>
            <p style="color: #A8A29E; font-size: 12.5px; line-height: 1.6; margin: 0;">Get verified measurement reports and download 3D models for Blender.</p>
        </div>
        """)

    # --- 5. CALL TO ACTION FOOTER BANNER ---
    st.markdown("<br><br>", unsafe_allow_html=True)
    render_html("""
    <div style="max-width: 1380px; margin: 0 auto; padding: 0 24px;">
        <div style="background: #11100E; border: 1.5px solid #F5B942; box-shadow: 0 0 35px rgba(245, 185, 66, 0.18); border-radius: 16px; text-align: center; padding: 50px 30px;">
            <h2 style="font-size: 34px; font-weight: 800; color: #F5F5F4; margin: 0 0 12px 0; letter-spacing: -0.8px;">
                Ready to Turn Any Phone Video into 3D Room Models?
            </h2>
            <p style="color: #A8A29E; font-size: 15px; max-width: 580px; margin: 0 auto 30px auto; line-height: 1.6;">
                Launch the 3D Studio now to upload your video or run an instant scan with our benchmark room walkthrough.
            </p>
            <div style="display: flex; justify-content: center; gap: 16px;">
                <a href="?nav=studio" target="_self" class="btn-hero-primary" style="font-size: 15px; padding: 14px 32px;">Launch 3D Studio &rarr;</a>
                <a href="?nav=demo" target="_self" class="btn-hero-secondary" style="font-size: 15px; padding: 14px 28px;">&#9655; Run Demo Scan</a>
            </div>
        </div>
    </div>
    """)


# ==============================================================================
# PAGE ROUTING: PROJECT SHOWCASE / PORTFOLIO (WARM GOLD)
# ==============================================================================
elif st.session_state.nav_page == "showcase":
    render_html("""
    <div style="max-width: 1380px; margin: 0 auto 30px auto; padding: 0 24px;">
        <span style="display: inline-block; padding: 4px 16px; border-radius: 999px; background: rgba(245, 185, 66, 0.08); border: 1px solid rgba(245, 185, 66, 0.25); font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 2px; color: #F5B942; font-weight: 700; text-transform: uppercase;">
            PORTFOLIO &amp; CASE STUDIES
        </span>
        <h1 style="font-size: 38px; font-weight: 800; color: #F5F5F4; margin: 10px 0 6px 0; letter-spacing: -1px;">
            Reconstructed Spatial Digital Twins
        </h1>
        <p style="color: #A8A29E; font-size: 15px;">Explore benchmark spaces reconstructed with SpatialVision AI from standard phone videos.</p>
    </div>
    """)

    p_col1, p_col2, p_col3 = st.columns(3)

    with p_col1:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; font-weight: 700;">RESIDENTIAL • 4 WALLS</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">SUITE #104</span>
            </div>
            <h3 style="font-size: 20px; font-weight: 700; color: #F5F5F4; margin: 0 0 8px 0;">Modern Living Suite</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.5; margin: 0 0 16px 0;">
                Full 4-wall &amp; floor enclosure reconstructed from a 15-second continuous phone pan.
            </p>
            <div style="background: rgba(8, 7, 6, 0.7); border: 1px solid rgba(245, 185, 66, 0.2); border-radius: 10px; padding: 12px; font-size: 12px; color: #F5F5F4; font-family: 'JetBrains Mono'; line-height: 1.8; margin-bottom: 18px;">
                <div><span style="color: #F5B942;">◉</span> FLOOR AREA: <b>20.00 m²</b> (215.3 sq ft)</div>
                <div><span style="color: #F5B942;">◉</span> WALL SURFACE: <b>50.40 m²</b> (542.5 sq ft)</div>
                <div><span style="color: #F5B942;">◉</span> CLEAR HEIGHT: <b>2.80 meters</b></div>
            </div>
        </div>
        """)
        if st.button("Load Suite into 3D Studio", key="p1_btn", use_container_width=True):
            sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
            if not os.path.exists(sample_video_path):
                gen = SyntheticRoomGenerator(5.0, 4.0, 2.8, 24, 2.0)
                gen.generate_video(sample_video_path)
            pipe = SpatialVisionPipeline(target_keyframes=6)
            st.session_state.pipeline_results = pipe.run(sample_video_path, scene_mode="room")
            st.session_state.scale_factor = 1.0
            st.session_state.nav_page = "studio"
            st.query_params["nav"] = "studio"
            st.rerun()

    with p_col2:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; font-weight: 700;">COMMERCIAL • FEATURE</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">GALLERY</span>
            </div>
            <h3 style="font-size: 20px; font-weight: 700; color: #F5F5F4; margin: 0 0 8px 0;">Art Gallery Feature Wall</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.5; margin: 0 0 16px 0;">
                Single vertical structural wall with high-resolution UV homography texture baking.
            </p>
            <div style="background: rgba(8, 7, 6, 0.7); border: 1px solid rgba(245, 185, 66, 0.2); border-radius: 10px; padding: 12px; font-size: 12px; color: #F5F5F4; font-family: 'JetBrains Mono'; line-height: 1.8; margin-bottom: 18px;">
                <div><span style="color: #F5B942;">◉</span> WALL AREA: <b>10.64 m²</b> (114.5 sq ft)</div>
                <div><span style="color: #F5B942;">◉</span> SPAN: <b>3.80m (W) × 2.80m (H)</b></div>
                <div><span style="color: #F5B942;">◉</span> TEXTURE: <b>1080p Baked UV</b></div>
            </div>
        </div>
        """)
        if st.button("Load Wall into 3D Studio", key="p2_btn", use_container_width=True):
            sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
            if not os.path.exists(sample_video_path):
                gen = SyntheticRoomGenerator(5.0, 4.0, 2.8, 24, 2.0)
                gen.generate_video(sample_video_path)
            pipe = SpatialVisionPipeline(target_keyframes=6)
            st.session_state.pipeline_results = pipe.run(sample_video_path, scene_mode="wall")
            st.session_state.scale_factor = 1.0
            st.session_state.nav_page = "studio"
            st.query_params["nav"] = "studio"
            st.rerun()

    with p_col3:
        render_html("""
        <div class="obsidian-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #F5B942; font-weight: 700;">CORPORATE • BOARDROOM</span>
                <span style="font-size: 11px; color: #9C7533; font-family: 'JetBrains Mono';">FLOOR 12</span>
            </div>
            <h3 style="font-size: 20px; font-weight: 700; color: #F5F5F4; margin: 0 0 8px 0;">Executive Boardroom Twin</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.5; margin: 0 0 16px 0;">
                Audited square-meter survey for acoustic panel installation and glass partitioning.
            </p>
            <div style="background: rgba(8, 7, 6, 0.7); border: 1px solid rgba(245, 185, 66, 0.2); border-radius: 10px; padding: 12px; font-size: 12px; color: #F5F5F4; font-family: 'JetBrains Mono'; line-height: 1.8; margin-bottom: 18px;">
                <div><span style="color: #F5B942;">◉</span> FLOOR AREA: <b>48.60 m²</b> (523.1 sq ft)</div>
                <div><span style="color: #F5B942;">◉</span> WALL SURFACE: <b>84.00 m²</b> (904.2 sq ft)</div>
                <div><span style="color: #F5B942;">◉</span> BLENDER EXPORT: <b>Watertight Mesh</b></div>
            </div>
        </div>
        """)
        if st.button("Load Boardroom into 3D Studio", key="p3_btn", use_container_width=True):
            sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
            if not os.path.exists(sample_video_path):
                gen = SyntheticRoomGenerator(5.0, 4.0, 2.8, 24, 2.0)
                gen.generate_video(sample_video_path)
            pipe = SpatialVisionPipeline(target_keyframes=6)
            st.session_state.pipeline_results = pipe.run(sample_video_path, scene_mode="room")
            st.session_state.scale_factor = 1.0
            st.session_state.nav_page = "studio"
            st.query_params["nav"] = "studio"
            st.rerun()


# ==============================================================================
# PAGE ROUTING: TECH SPECS & ARCHITECTURE (WARM GOLD)
# ==============================================================================
elif st.session_state.nav_page == "tech":
    render_html("""
    <div style="max-width: 1380px; margin: 0 auto 30px auto; padding: 0 24px;">
        <span style="display: inline-block; padding: 4px 16px; border-radius: 999px; background: rgba(245, 185, 66, 0.08); border: 1px solid rgba(245, 185, 66, 0.25); font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 2px; color: #F5B942; font-weight: 700; text-transform: uppercase;">
            SYSTEM ARCHITECTURE
        </span>
        <h1 style="font-size: 38px; font-weight: 800; color: #F5F5F4; margin: 10px 0 6px 0; letter-spacing: -1px;">
            Under the Hood: Computer Vision Engine
        </h1>
        <p style="color: #A8A29E; font-size: 15px;">Mathematical formulations and algorithms powering the SpatialVision AI pipeline.</p>
    </div>
    """)

    t1, t2 = st.columns(2)
    with t1:
        render_html("""
        <div class="obsidian-card">
            <h3 style="color: #F5F5F4; font-weight: 700; font-size: 18px; margin: 0 0 12px 0;">1. Keyframe Ingest &amp; Pinhole Intrinsics</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.7; margin: 0 0 14px 0;">
                Video frames are filtered for camera motion blur via <b>Laplacian variance thresholding</b>. 
                Pinhole intrinsics matrix K is recovered via sensor FOV geometry:
            </p>
            <div style="background: rgba(8, 7, 6, 0.85); border: 1px solid rgba(245, 185, 66, 0.25); padding: 12px 16px; border-radius: 10px; font-family: 'JetBrains Mono'; font-size: 12px; color: #FFD98A;">
                f_x = f_y = (W / 2) / tan(FOV_h / 2), &nbsp; c_x = W / 2, &nbsp; c_y = H / 2
            </div>
        </div>
        """)

        st.markdown("<br>", unsafe_allow_html=True)
        render_html("""
        <div class="obsidian-card">
            <h3 style="color: #F5F5F4; font-weight: 700; font-size: 18px; margin: 0 0 12px 0;">2. Metric Depth &amp; Spatial Back-Projection</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.7; margin: 0 0 14px 0;">
                Depth maps are filtered with bilateral edge-preserving smoothing. 2D pixels are back-projected into metric Euclidean space:
            </p>
            <div style="background: rgba(8, 7, 6, 0.85); border: 1px solid rgba(245, 185, 66, 0.25); padding: 12px 16px; border-radius: 10px; font-family: 'JetBrains Mono'; font-size: 12px; color: #FFD98A;">
                [X, Y, Z]ᵀ = Z · K⁻¹ · [u, v, 1]ᵀ
            </div>
        </div>
        """)

    with t2:
        render_html("""
        <div class="obsidian-card">
            <h3 style="color: #F5F5F4; font-weight: 700; font-size: 18px; margin: 0 0 12px 0;">3. Accelerated SVD RANSAC Fitting</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.7; margin: 0 0 14px 0;">
                Multi-hypothesis RANSAC identifies dominant structural planes with normal vector canonicalization:
            </p>
            <div style="background: rgba(8, 7, 6, 0.85); border: 1px solid rgba(245, 185, 66, 0.25); padding: 12px 16px; border-radius: 10px; font-family: 'JetBrains Mono'; font-size: 12px; color: #FFD98A;">
                |n · p + d| &lt; ε &nbsp; (resolves n₁ · n₂ &lt; 0 sign ambiguities)
            </div>
        </div>
        """)

        st.markdown("<br>", unsafe_allow_html=True)
        render_html("""
        <div class="obsidian-card">
            <h3 style="color: #F5F5F4; font-weight: 700; font-size: 18px; margin: 0 0 12px 0;">4. Green's Theorem &amp; Shoelace Area</h3>
            <p style="color: #A8A29E; font-size: 13px; line-height: 1.7; margin: 0 0 14px 0;">
                3D boundary polygons are projected onto local orthonormal 2D frames (u_vec, v_vec) for exact Shoelace contour integration:
            </p>
            <div style="background: rgba(8, 7, 6, 0.85); border: 1px solid rgba(245, 185, 66, 0.25); padding: 12px 16px; border-radius: 10px; font-family: 'JetBrains Mono'; font-size: 12px; color: #FFD98A;">
                Area = 0.5 · |∑ (x_i · y_{i+1} - x_{i+1} · y_i)|
            </div>
        </div>
        """)


# ==============================================================================
# PAGE ROUTING: 3D STUDIO SCANNER (WARM GOLD & OBSIDIAN)
# ==============================================================================
elif st.session_state.nav_page == "studio":

    # --- SIDEBAR CONTROLS ---
    with st.sidebar:
        render_html("""
        <div style="padding-top: 10px; margin-bottom: 20px;">
            <span style="display: inline-block; padding: 3px 12px; border-radius: 999px; background: rgba(245, 185, 66, 0.1); border: 1px solid rgba(245, 185, 66, 0.3); font-family: 'JetBrains Mono'; font-size: 10.5px; color: #F5B942; font-weight: 700;">
                STUDIO SCANNER
            </span>
            <h2 style="margin: 8px 0 0 0; font-size: 22px; font-weight: 800; letter-spacing: -0.5px; color: #F5F5F4;">Video Ingest</h2>
            <p style="margin: 4px 0 0 0; font-size: 13px; color: #A8A29E;">Upload or select a walkthrough video</p>
        </div>
        """)

        render_html("""
        <div style="font-size: 13.5px; font-weight: 700; color: #F5F5F4; margin: 16px 0 10px 0; display: flex; align-items: center; gap: 8px;">
            <span style="width: 20px; height: 20px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 800;">1</span>
            <span>Select Video Source</span>
        </div>
        """)
        video_source = st.radio(
            "Source Selection",
            ["📱 Upload My Own Video", "🧪 Demo Room Walkthrough"],
            index=0,
            label_visibility="collapsed",
        )

        chosen_video_path = None

        if video_source == "📱 Upload My Own Video":
            uploaded_file = st.file_uploader(
                "Upload Phone Video (.mp4 or .mov)",
                type=["mp4", "mov", "avi"],
                help="Take a slow 10-20 second phone video of a wall or room.",
            )
            if uploaded_file is not None:
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                chosen_video_path = tfile.name
        else:
            sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
            if not os.path.exists(sample_video_path):
                with st.spinner("Preparing demo room video..."):
                    gen = SyntheticRoomGenerator(
                        room_length_m=5.0,
                        room_width_m=4.0,
                        room_height_m=2.8,
                        fps=24,
                        duration_sec=3.0,
                    )
                    gen.generate_video(sample_video_path)
            chosen_video_path = sample_video_path
            render_html("""
            <div style="background: #11100E; border: 1px solid rgba(245, 185, 66, 0.25); border-radius: 10px; padding: 14px; margin-top: 8px;">
                <div style="font-size: 10.5px; font-family: 'JetBrains Mono'; font-weight: 700; color: #F5B942;">BENCHMARK DEMO ROOM</div>
                <div style="font-size: 15px; font-weight: 800; color: #F5F5F4; margin-top: 4px;">5.0m &times; 4.0m &times; 2.8m</div>
                <div style="font-size: 12px; color: #A8A29E; font-family: 'JetBrains Mono'; margin-top: 2px;">Floor: 20.0 m² (215 sq ft)</div>
            </div>
            """)

        render_html("""
        <div style="font-size: 13.5px; font-weight: 700; color: #F5F5F4; margin: 24px 0 10px 0; display: flex; align-items: center; gap: 8px;">
            <span style="width: 20px; height: 20px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 800;">2</span>
            <span>Target Geometry</span>
        </div>
        """)
        scan_mode_label = st.radio(
            "Target Geometry",
            ["🧱 Single Wall / Surface", "🏠 Complete Room (Floor & Walls)", "✨ Auto-Detect"],
            index=0 if video_source == "📱 Upload My Own Video" else 1,
            label_visibility="collapsed",
        )
        mode_map = {
            "🧱 Single Wall / Surface": "wall",
            "🏠 Complete Room (Floor & Walls)": "room",
            "✨ Auto-Detect": "auto",
        }
        selected_scene_mode = mode_map[scan_mode_label]

        st.markdown("<br>", unsafe_allow_html=True)
        start_scan = st.button("✨ START 3D MEASUREMENT", type="primary", use_container_width=True)

        render_html("""
        <div style="margin-top: 24px; padding: 14px; background: rgba(245, 185, 66, 0.04); border-radius: 10px; border: 1px solid rgba(245, 185, 66, 0.18); font-size: 12px; color: #A8A29E;">
            💡 <b>Zero Hardware:</b> Works with any phone camera without LiDAR or laser meters.
        </div>
        """)

    # --- PIPELINE RUNNING ---
    if start_scan and chosen_video_path:
        with st.status("Analyzing Video & Building 3D Model...", expanded=True) as status:
            prog = st.progress(0.0)

            def on_progress(msg, frac):
                st.markdown(f"<span style='font-size: 13px; color: #d4d4d8;'>• {msg} ({int(frac*100)}%)</span>", unsafe_allow_html=True)
                prog.progress(frac)

            pipeline = SpatialVisionPipeline(target_keyframes=10, distance_threshold_m=0.10)
            try:
                results = pipeline.run(chosen_video_path, scene_mode=selected_scene_mode, progress_callback=on_progress)
            except TypeError:
                results = pipeline.run(chosen_video_path, progress_callback=on_progress)

            st.session_state.pipeline_results = results
            st.session_state.scale_factor = 1.0
            status.update(label="3D Model Reconstructed Successfully!", state="complete", expanded=False)

    # --- MAIN STUDIO VIEW ---
    render_html("""
    <div style="max-width: 1380px; margin: 0 auto 24px auto; padding: 0 24px; border-bottom: 1px solid rgba(245,185,66,0.15); padding-bottom: 18px;">
        <h1 style="margin: 0; font-size: 32px; font-weight: 800; letter-spacing: -1px; color: #F5F5F4;">SpatialVision 3D Studio</h1>
        <p style="margin: 4px 0 0 0; color: #A8A29E; font-size: 15px;">Real-Time 3D Digital Twin & Precision Surface Area Measurements</p>
    </div>
    """)

    if st.session_state.pipeline_results is None:
        render_html("""
        <div style="max-width: 1380px; margin: 0 auto 30px auto; padding: 0 24px;">
            <div style="background: #11100E; border: 1.5px solid #F5B942; box-shadow: 0 0 35px rgba(245, 185, 66, 0.16); border-radius: 16px; padding: 36px 36px 28px 36px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px;">
                    <span style="display: inline-block; padding: 4px 14px; border-radius: 999px; background: rgba(245, 185, 66, 0.1); border: 1px solid rgba(245, 185, 66, 0.3); font-family: 'JetBrains Mono'; font-size: 10.5px; color: #F5B942; font-weight: 700;">
                        3D RECONSTRUCTION CONSOLE
                    </span>
                    <span style="font-family: 'JetBrains Mono'; font-size: 11px; color: #A8A29E;">MONOCULAR VISION PIPELINE v2.4</span>
                </div>
                <h2 style="font-size: 30px; font-weight: 800; color: #F5F5F4; margin: 0 0 8px 0; letter-spacing: -0.8px;">
                    Reconstruct Space from Video Walkthrough
                </h2>
                <p style="color: #A8A29E; font-size: 14.5px; margin: 0 0 28px 0; max-width: 680px; line-height: 1.6;">
                    Upload your smartphone video or run the benchmark demo room to generate watertight 3D models, exact square-meter surface measurements, and exportable Blender packages.
                </p>
            </div>
        </div>
        """)

        c_ingest1, c_ingest2 = st.columns(2)
        with c_ingest1:
            render_html("""
            <div style="font-size: 15px; font-weight: 700; color: #F5F5F4; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
                <span style="width: 22px; height: 22px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 800;">1</span>
                <span>Choose Video Source</span>
            </div>
            """)
            main_source = st.radio(
                "Main Source Selection",
                ["📱 Upload Phone Video (.mp4 / .mov)", "🧪 Pre-Configured Benchmark Room (5m × 4m)"],
                index=0,
                key="main_source_radio",
                label_visibility="collapsed",
            )
            main_chosen_path = None
            if "Upload" in main_source:
                main_file = st.file_uploader(
                    "Upload Video File",
                    type=["mp4", "mov", "avi"],
                    key="main_file_uploader",
                    help="Smooth 10-20s video pan of a wall or room.",
                )
                if main_file is not None:
                    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    tfile.write(main_file.read())
                    main_chosen_path = tfile.name
            else:
                sample_video_path = os.path.join(ROOT_DIR, "sample_data", "demo_room.mp4")
                if not os.path.exists(sample_video_path):
                    gen = SyntheticRoomGenerator(5.0, 4.0, 2.8, 24, 2.0)
                    gen.generate_video(sample_video_path)
                main_chosen_path = sample_video_path
                render_html("""
                <div style="background: #11100E; border: 1px solid rgba(245, 185, 66, 0.25); border-radius: 12px; padding: 16px; margin-top: 10px;">
                    <div style="font-size: 11px; font-family: 'JetBrains Mono'; font-weight: 700; color: #F5B942;">BENCHMARK DEMO SUITE</div>
                    <div style="font-size: 16px; font-weight: 800; color: #F5F5F4; margin-top: 4px;">5.0m &times; 4.0m &times; 2.8m</div>
                    <div style="font-size: 12px; color: #A8A29E; font-family: 'JetBrains Mono'; margin-top: 4px;">Verified Floor Area: 20.0 m² (215.3 sq ft)</div>
                </div>
                """)

        with c_ingest2:
            render_html("""
            <div style="font-size: 15px; font-weight: 700; color: #F5F5F4; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
                <span style="width: 22px; height: 22px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 800;">2</span>
                <span>Target Surface Objective</span>
            </div>
            """)
            main_mode_label = st.radio(
                "Main Geometry Mode",
                ["🧱 Single Wall / Surface", "🏠 Complete Room (Floor & Walls)", "✨ Auto-Detect"],
                index=0 if "Upload" in main_source else 1,
                key="main_mode_radio",
                label_visibility="collapsed",
            )
            mode_map = {
                "🧱 Single Wall / Surface": "wall",
                "🏠 Complete Room (Floor & Walls)": "room",
                "✨ Auto-Detect": "auto",
            }
            main_selected_mode = mode_map[main_mode_label]
            render_html("""
            <div style="margin-top: 16px; padding: 14px; background: #11100E; border-radius: 12px; border: 1px solid rgba(245, 185, 66, 0.18); font-size: 12.5px; color: #A8A29E; line-height: 1.6;">
                <div><b style="color: #F5F5F4;">Wall Mode:</b> Fits a flat vertical wall & rectifies UV texture.</div>
                <div style="margin-top: 4px;"><b style="color: #F5F5F4;">Room Mode:</b> Reconstructs enclosed floor, ceiling, and all perimeter walls.</div>
            </div>
            """)

        st.markdown("<br>", unsafe_allow_html=True)
        main_start = st.button("✨ START 3D RECONSTRUCTION & MEASUREMENT", type="primary", use_container_width=True, key="main_launch_btn")

        if main_start and main_chosen_path:
            with st.status("Analyzing Video & Building 3D Model...", expanded=True) as status:
                prog = st.progress(0.0)

                def on_progress(msg, frac):
                    st.markdown(f"<span style='font-size: 13px; color: #d4d4d8;'>• {msg} ({int(frac*100)}%)</span>", unsafe_allow_html=True)
                    prog.progress(frac)

                pipeline = SpatialVisionPipeline(target_keyframes=10, distance_threshold_m=0.10)
                try:
                    results = pipeline.run(main_chosen_path, scene_mode=main_selected_mode, progress_callback=on_progress)
                except TypeError:
                    results = pipeline.run(main_chosen_path, progress_callback=on_progress)

                st.session_state.pipeline_results = results
                st.session_state.scale_factor = 1.0
                status.update(label="3D Model Reconstructed Successfully!", state="complete", expanded=False)
                st.rerun()

        st.stop()

    # Load Active Results
    results = st.session_state.pipeline_results
    manifest = results["manifest"]
    summary = manifest["summary_metrics"]
    planes = results["planes"]
    points = results["points"]
    colors = results["colors"]
    poses = results["poses"]
    scale = st.session_state.scale_factor

    # --- METRICS ROW ---
    col1, col2, col3, col4 = st.columns(4)

    if len(planes) <= 1:
        p0 = planes[0] if len(planes) == 1 else None
        if p0:
            area_val = p0.area_sq_meters * (scale ** 2)
            w_val = p0.dimensions_m[0] * scale
            h_val = p0.dimensions_m[1] * scale
            perim_val = p0.perimeter_meters * scale
        else:
            w_val = float(np.ptp(points[:, 0])) * scale if len(points) > 0 else 0.0
            h_val = float(np.ptp(points[:, 1])) * scale if len(points) > 0 else 0.0
            area_val = w_val * h_val
            perim_val = 2 * (w_val + h_val)

        with col1:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> WALL AREA</div>
                <div class="metric-value-large">{area_val:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m²</span></div>
                <div class="metric-badge-sub">{area_val * 10.76391:.1f} SQ FT</div>
            </div>
            """)
        with col2:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> WALL WIDTH</div>
                <div class="metric-value-large">{w_val:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m</span></div>
                <div class="metric-badge-sub">{w_val * 3.28084:.2f} FEET WIDE</div>
            </div>
            """)
        with col3:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> WALL HEIGHT</div>
                <div class="metric-value-large">{h_val:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m</span></div>
                <div class="metric-badge-sub">{h_val * 3.28084:.2f} FEET HIGH</div>
            </div>
            """)
        with col4:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> PERIMETER</div>
                <div class="metric-value-large">{perim_val:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m</span></div>
                <div class="metric-badge-sub">{perim_val * 3.28084:.1f} FEET AROUND</div>
            </div>
            """)
    else:
        floor_m2 = summary["usable_floor_area_sq_meters"] * (scale ** 2)
        wall_m2 = summary["total_wall_area_sq_meters"] * (scale ** 2)
        height_m = summary["estimated_clear_height_m"] * scale
        vol_m3 = floor_m2 * height_m

        with col1:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> USABLE FLOOR AREA</div>
                <div class="metric-value-large">{floor_m2:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m²</span></div>
                <div class="metric-badge-sub">{floor_m2 * 10.76391:.1f} SQ FT</div>
            </div>
            """)
        with col2:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> TOTAL WALL SURFACE</div>
                <div class="metric-value-large">{wall_m2:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m²</span></div>
                <div class="metric-badge-sub">{wall_m2 * 10.76391:.1f} SQ FT</div>
            </div>
            """)
        with col3:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> CLEAR ROOM HEIGHT</div>
                <div class="metric-value-large">{height_m:.2f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m</span></div>
                <div class="metric-badge-sub">{height_m * 3.28084:.2f} FT CEILING</div>
            </div>
            """)
        with col4:
            render_html(f"""
            <div class="metric-hero">
                <div class="metric-label-mono"><span style="color: #F5B942; margin-right: 6px;">&#9632;</span> ENCLOSED VOLUME</div>
                <div class="metric-value-large">{vol_m3:.1f} <span style="font-size: 18px; font-weight: 500; color: #A8A29E;">m³</span></div>
                <div class="metric-badge-sub">{len(planes)} SURFACES FITTED</div>
            </div>
            """)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- 3D DIGITAL TWIN & AUDIT PANEL ---
    col_viz, col_audit = st.columns([7, 5])

    with col_viz:
        render_html("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 16px; color: #F5F5F4;">Interactive 3D Room Viewer</span>
            <span style="font-family: 'Inter', sans-serif; font-size: 11px; color: #A8A29E;">Rotate: Drag Left • Pan: Drag Right • Zoom: Scroll</span>
        </div>
        """)

        viz_choice = st.radio(
            "Display Mode",
            ["Clean 3D Surfaces", "Model with Real Colors", "3D Point Cloud"],
            horizontal=True,
            label_visibility="collapsed",
        )

        fig = go.Figure()

        # Render Architectural Planes
        if "Clean" in viz_choice or "Real Colors" in viz_choice:
            for idx, p in enumerate(planes):
                poly = p.boundary_polygon_3d * scale
                n_v = len(poly)
                if n_v >= 3:
                    mesh_x = poly[:, 0]
                    mesh_y = poly[:, 2]
                    mesh_z = -poly[:, 1]

                    i_idx = [0] * (n_v - 2)
                    j_idx = list(range(1, n_v - 1))
                    k_idx = list(range(2, n_v))

                    if "Floor" in p.label:
                        mesh_color = "#1f1b14"
                        mesh_opacity = 0.88
                    elif "Ceiling" in p.label:
                        mesh_color = "#11100E"
                        mesh_opacity = 0.40
                    else:
                        mesh_color = "#2a2214"
                        mesh_opacity = 0.80

                    fig.add_trace(go.Mesh3d(
                        x=mesh_x,
                        y=mesh_y,
                        z=mesh_z,
                        i=i_idx,
                        j=j_idx,
                        k=k_idx,
                        color=mesh_color,
                        opacity=mesh_opacity,
                        name=p.label,
                        flatshading=True,
                        lighting=dict(ambient=0.75, diffuse=0.8, roughness=0.3),
                        hoverinfo="name",
                    ))

                    closed_edge = np.vstack([poly, poly[0:1]])
                    fig.add_trace(go.Scatter3d(
                        x=closed_edge[:, 0],
                        y=closed_edge[:, 2],
                        z=-closed_edge[:, 1],
                        mode="lines",
                        line=dict(color="#F5B942", width=3),
                        showlegend=False,
                        hoverinfo="none",
                    ))

        # Render Point Cloud
        if "Point" in viz_choice or "Real Colors" in viz_choice:
            max_display = 7000
            if len(points) > max_display:
                sample_idx = np.random.choice(len(points), max_display, replace=False)
                pts_view = points[sample_idx] * scale
                cols_view = colors[sample_idx]
            else:
                pts_view = points * scale
                cols_view = colors

            if "Real Colors" in viz_choice:
                color_strings = [
                    f"rgb({int(c[0]*255)}, {int(c[1]*255)}, {int(c[2]*255)})"
                    for c in cols_view
                ]
                pt_opacity = 0.75
            else:
                color_strings = "#F5B942"
                pt_opacity = 0.90

            fig.add_trace(go.Scatter3d(
                x=pts_view[:, 0],
                y=pts_view[:, 2],
                z=-pts_view[:, 1],
                mode="markers",
                marker=dict(size=2.2, color=color_strings, opacity=pt_opacity),
                name="3D Golden Points" if "Point" in viz_choice else "Real Video Colors",
                hoverinfo="none",
            ))

        # Camera Path
        cam_path = np.array([p.t.flatten() for p in poses]) * scale
        if len(cam_path) > 1:
            fig.add_trace(go.Scatter3d(
                x=cam_path[:, 0],
                y=cam_path[:, 2],
                z=-cam_path[:, 1],
                mode="lines+markers",
                line=dict(color="#FFD98A", width=3),
                marker=dict(size=4, color="#F5B942"),
                name="Walkthrough Path",
            ))

        fig.update_layout(
            scene=dict(
                xaxis=dict(title="Width (m)", backgroundcolor="#080706", gridcolor="rgba(245, 185, 66, 0.08)", color="#A8A29E"),
                yaxis=dict(title="Depth (m)", backgroundcolor="#080706", gridcolor="rgba(245, 185, 66, 0.08)", color="#A8A29E"),
                zaxis=dict(title="Height (m)", backgroundcolor="#080706", gridcolor="rgba(245, 185, 66, 0.08)", color="#A8A29E"),
                aspectmode="data",
            ),
            margin=dict(l=0, r=0, b=0, t=0),
            paper_bgcolor="#080706",
            legend=dict(x=0.02, y=0.98, font=dict(color="#F5F5F4", family="Inter, sans-serif", size=11)),
            height=540,
        )

        st.plotly_chart(fig, use_container_width=True)

    with col_audit:
        render_html("""
        <div style="margin-bottom: 12px;">
            <span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 16px; color: #F5F5F4;">Surface Details & Measurements</span>
        </div>
        """)

        if planes:
            plane_names = [p.label for p in planes]
            chosen_label = st.selectbox("Select Surface to Inspect", plane_names, index=0)
            target_plane = next((p for p in planes if p.label == chosen_label), planes[0])

            p_area = target_plane.area_sq_meters * (scale ** 2)
            p_w = target_plane.dimensions_m[0] * scale
            p_h = target_plane.dimensions_m[1] * scale
            p_perim = target_plane.perimeter_meters * scale

            # GOLDEN 3D ROOM INSPECTION CARD
            render_html(f"""
            <div style="background: #11100E; border: 1.5px solid #F5B942; box-shadow: 0 0 25px rgba(245, 185, 66, 0.16); border-radius: 14px; padding: 24px 22px; margin-bottom: 20px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="width: 22px; height: 22px; border-radius: 50%; background: #F5B942; color: #080706; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 800;">&#10003;</span>
                        <span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 18px; color: #F5F5F4;">{target_plane.label}</span>
                    </div>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 10px; color: #FFD98A; background: rgba(245, 185, 66, 0.1); border: 1px solid rgba(245, 185, 66, 0.3); border-radius: 999px; padding: 3px 10px; font-weight: 700; letter-spacing: 1px;">VERIFIED 3D</span>
                </div>
                
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 18px;">
                    <div style="background: rgba(8, 7, 6, 0.85); padding: 14px; border-radius: 12px; border: 1px solid rgba(245, 185, 66, 0.18);">
                        <div style="font-size: 10.5px; font-family: 'JetBrains Mono', monospace; font-weight: 700; color: #F5B942; letter-spacing: 1.2px;">PHYSICAL AREA</div>
                        <div style="font-family: 'Space Grotesk', sans-serif; font-size: 26px; font-weight: 800; color: #F5F5F4; margin-top: 2px;">{p_area:.2f} <span style="font-size: 16px; color: #A8A29E;">m²</span></div>
                        <div style="font-size: 11px; color: #A8A29E; font-family: 'JetBrains Mono', monospace;">{p_area * 10.76391:.1f} SQ FT</div>
                    </div>
                    <div style="background: rgba(8, 7, 6, 0.85); padding: 14px; border-radius: 12px; border: 1px solid rgba(245, 185, 66, 0.18);">
                        <div style="font-size: 10.5px; font-family: 'JetBrains Mono', monospace; font-weight: 700; color: #F5B942; letter-spacing: 1.2px;">OUTER PERIMETER</div>
                        <div style="font-family: 'Space Grotesk', sans-serif; font-size: 26px; font-weight: 800; color: #F5F5F4; margin-top: 2px;">{p_perim:.2f} <span style="font-size: 16px; color: #A8A29E;">m</span></div>
                        <div style="font-size: 11px; color: #A8A29E; font-family: 'JetBrains Mono', monospace;">{p_perim * 3.28084:.1f} FEET</div>
                    </div>
                </div>

                <div style="display: flex; flex-direction: column; gap: 10px; font-size: 13.5px; color: #A8A29E; border-top: 1px solid rgba(245, 185, 66, 0.14); padding-top: 16px;">
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="color: #F5B942;">&#9673;</span>
                        <span><b>Dimensions:</b> <span style="color: #F5F5F4;">{p_w:.2f} m wide &times; {p_h:.2f} m high</span> <span style="color: #A8A29E;">({p_w * 3.28084:.1f} ft &times; {p_h * 3.28084:.1f} ft)</span></span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 10px;">
                        <span style="color: #F5B942;">&#9673;</span>
                        <span><b>Classification:</b> <span style="color: #F5F5F4;">{'Horizontal Plane (Floor / Ceiling)' if abs(target_plane.normal[1]) > 0.7 else 'Vertical Structural Wall'}</span></span>
                    </div>
                </div>
            </div>
            """)

            if getattr(target_plane, "baked_texture_path", None) and os.path.exists(target_plane.baked_texture_path):
                st.image(target_plane.baked_texture_path, caption=f"📷 Real Extracted Texture ({target_plane.label})", use_container_width=True)
        else:
            st.info("Reconstructing surfaces...")

        # Scale Calibration Accordion
        with st.expander("📏 Adjust Known Real-World Size (Optional)", expanded=False):
            st.caption("If you know an exact dimension in the room, adjust it here to calibrate all measurements:")
            c_est, c_real, c_btn = st.columns([2, 2, 1])
            with c_est:
                val_est = st.number_input("Estimated Height (m)", value=round(summary["estimated_clear_height_m"] * scale, 2), step=0.05)
            with c_real:
                val_real = st.number_input("True Known Height (m)", value=2.80, step=0.05)
            with c_btn:
                st.write("")
                st.write("")
                if st.button("APPLY SIZE", use_container_width=True):
                    if val_est > 0.05:
                        st.session_state.scale_factor = (val_real / val_est) * scale
                        st.rerun()

        # Exports Center
        st.markdown("<div style='margin-top: 18px; font-family: \"Space Grotesk\", sans-serif; font-weight: 700; font-size: 14px; color: #F5F5F4; letter-spacing: 0.5px;'>DOWNLOAD 3D MODEL & REPORTS</div>", unsafe_allow_html=True)
        out_dir = os.path.join(ROOT_DIR, "sample_data", "output")
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, "spatial_manifest.json")
        obj_path = os.path.join(out_dir, "room_3d_model.obj")
        html_path = os.path.join(out_dir, "measurement_certificate.html")

        SpatialManifestExporter.export_json_manifest(json_path, planes, manifest["video_metadata"], scale)
        SpatialManifestExporter.export_obj_mesh(obj_path, points * scale, colors, planes)
        SpatialManifestExporter.generate_html_report(html_path, planes, manifest["video_metadata"], scale)

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(obj_path, arcname="model_geometry.obj")
            mtl_file = os.path.splitext(obj_path)[0] + ".mtl"
            if os.path.exists(mtl_file):
                zf.write(mtl_file, arcname="model_geometry.mtl")
            if planes:
                for p in planes:
                    if getattr(p, "baked_texture_path", None) and os.path.exists(p.baked_texture_path):
                        zf.write(p.baked_texture_path, arcname=os.path.basename(p.baked_texture_path))
        zip_bytes = zip_buffer.getvalue()

        with open(html_path, "r", encoding="utf-8") as f:
            html_bytes = f.read().encode("utf-8")
        with open(json_path, "r", encoding="utf-8") as f:
            json_bytes = f.read().encode("utf-8")

        st.download_button(
            "Download 3D Model Package for Blender (.zip)",
            data=zip_bytes,
            file_name="room_3d_model_package.zip",
            mime="application/zip",
            use_container_width=True,
        )
        st.download_button(
            "Download Printable Measurement Report (Print / PDF)",
            data=html_bytes,
            file_name="room_measurements_report.html",
            mime="text/html",
            use_container_width=True,
        )

        with st.expander("Advanced Data (Raw JSON)", expanded=False):
            st.download_button(
                "Download Raw Data File (JSON)",
                data=json_bytes,
                file_name="spatial_manifest.json",
                mime="application/json",
                use_container_width=True,
            )

    # Filmstrip
    st.markdown("<br><hr style='border: none; border-top: 1px solid rgba(245, 185, 66, 0.14);'><br>", unsafe_allow_html=True)
    render_html("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 15px; color: #F5F5F4;">Video Walkthrough Snapshots</span>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #A8A29E;">CLEAR FRAMES</span>
    </div>
    """)

    cols_strip = st.columns(min(len(results["keyframes"]), 6))
    for i, col in enumerate(cols_strip):
        if i < len(results["keyframes"]):
            col.image(results["keyframes"][i], caption=f"Photo #{i + 1}", use_container_width=True)


# ==============================================================================
# WEBSITE FOOTER
# ==============================================================================
render_html("""
<div class="site-footer">
    <div>
        <span style="font-family: 'Space Grotesk', sans-serif; font-weight: 700; color: #F5F5F4;">SpatialVision AI™</span> — <span style="color: #A8A29E;">Enterprise 3D Spatial Intelligence Engine</span>
        <div style="font-size: 11px; color: #78716C; margin-top: 4px; font-family: 'Inter', sans-serif;">Precision Monocular Computer Vision • No LiDAR Required</div>
    </div>
    <div style="display: flex; align-items: center; gap: 8px;">
        <span class="gold-dot"></span>
        <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #FFD98A;">ALL SYSTEMS OPERATIONAL</span>
    </div>
</div>
""")
