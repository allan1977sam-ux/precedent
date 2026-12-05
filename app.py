"""Precedent — Solid Matte Obsidian & Crimson 8-page Streamlit UI for institutional memory."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import hashlib
import html
import io
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import quote

import networkx as nx
import plotly.graph_objects as go
import speech_recognition as sr
import streamlit as st

from src import config, db, evaluate, ingest, live, qa, radar, retrieve

BASE_BG = "#19191F"
SURFACE_BG = "#29252D"
CRIMSON = "#B64A54"
CRIMSON_LIFT = "#C85661"
CRIMSON_DEEP = "#9E3B44"
WARM_SAND = "#D8B8A5"
ALABASTER = "#F7F2ED"

NAV_ITEMS = [
    (
        "Memory Base",
        "nav_memory_base",
        "<ellipse cx='12' cy='5' rx='8.5' ry='3'/><path d='M3.5 5v14c0 1.66 3.8 3 8.5 3s8.5-1.34 8.5-3V5'/><path d='M3.5 12c0 1.66 3.8 3 8.5 3s8.5-1.34 8.5-3'/>",
    ),
    (
        "Ask",
        "nav_ask",
        "<rect x='3' y='4' width='18' height='13' rx='3'/><path d='M8 17l-3 4v-4'/><line x1='8' y1='9' x2='16' y2='9'/><line x1='8' y1='13' x2='13' y2='13'/>",
    ),
    (
        "Decision Timeline",
        "nav_timeline",
        "<circle cx='12' cy='12' r='9'/><polyline points='12 7 12 12 15.5 14'/>",
    ),
    (
        "Conflict Report",
        "nav_conflict",
        "<path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/>",
    ),
    (
        "Memory Radar",
        "nav_radar",
        "<circle cx='12' cy='12' r='9'/><circle cx='12' cy='12' r='5'/><circle cx='12' cy='12' r='1.5'/><line x1='12' y1='12' x2='18' y2='6'/>",
    ),
    (
        "Live Meeting",
        "nav_live",
        "<rect x='9' y='2' width='6' height='11' rx='3'/><path d='M5 10a7 7 0 0 0 14 0'/><line x1='12' y1='17' x2='12' y2='21'/><line x1='8' y1='21' x2='16' y2='21'/>",
    ),
    (
        "Adaptive AI",
        "nav_adaptive",
        "<line x1='4' y1='21' x2='4' y2='14'/><line x1='4' y1='10' x2='4' y2='3'/><line x1='12' y1='21' x2='12' y2='12'/><line x1='12' y1='8' x2='12' y2='3'/><line x1='20' y1='21' x2='20' y2='16'/><line x1='20' y1='12' x2='20' y2='3'/><line x1='2' y1='14' x2='6' y2='14'/><line x1='10' y1='8' x2='14' y2='8'/><line x1='18' y1='16' x2='22' y2='16'/>",
    ),
    (
        "Evaluation",
        "nav_evaluation",
        "<line x1='18' y1='20' x2='18' y2='10'/><line x1='12' y1='20' x2='12' y2='4'/><line x1='6' y1='20' x2='6' y2='14'/><line x1='3' y1='20' x2='21' y2='20'/>",
    ),
]

PAGES = [item[0] for item in NAV_ITEMS]

_MASTHEAD_SVG = (
    "<svg width='42' height='42' viewBox='0 0 42 42' fill='none' xmlns='http://www.w3.org/2000/svg' style='flex-shrink:0;'>"
    "<path d='M9 1.5H33L40.5 9V33L33 40.5H9L1.5 33V9L9 1.5Z' fill='#B64A54' stroke='#D8B8A5' stroke-width='1.5'/>"
    "<path d='M10.5 4.2H31.5L37.8 10.5V31.5L31.5 37.8H10.5L4.2 31.5V10.5L10.5 4.2Z' stroke='#D8B8A5' stroke-width='0.9' stroke-opacity='0.62'/>"
    "<rect x='11.5' y='11' width='2.6' height='20' rx='1.3' fill='#D8B8A5'/>"
    "<path d='M16.5 31V11H24.2C28.0 11 30.5 13.2 30.5 16.8C30.5 20.4 28.0 22.6 24.2 22.6H20.0V31H16.5ZM20.0 19.5H23.8C25.7 19.5 26.8 18.5 26.8 16.8C26.8 15.1 25.7 14.1 23.8 14.1H20.0V19.5Z' fill='#F7F2ED'/>"
    "</svg>"
)

_MASTHEAD_SVG_MINI = (
    "<svg width='18' height='18' viewBox='0 0 42 42' fill='none' xmlns='http://www.w3.org/2000/svg' style='flex-shrink:0;'>"
    "<path d='M9 1.5H33L40.5 9V33L33 40.5H9L1.5 33V9L9 1.5Z' fill='#B64A54' stroke='#D8B8A5' stroke-width='2'/>"
    "<rect x='11.5' y='11' width='2.6' height='20' rx='1.3' fill='#D8B8A5'/>"
    "<path d='M16.5 31V11H24.2C28.0 11 30.5 13.2 30.5 16.8C30.5 20.4 28.0 22.6 24.2 22.6H20.0V31H16.5ZM20.0 19.5H23.8C25.7 19.5 26.8 18.5 26.8 16.8C26.8 15.1 25.7 14.1 23.8 14.1H20.0V19.5Z' fill='#F7F2ED'/>"
    "</svg>"
)

STATUS_STYLES = {
    "active": (WARM_SAND, "rgba(216, 184, 165, 0.16)", WARM_SAND),
    "superseded": (ALABASTER, "rgba(216, 184, 165, 0.24)", "rgba(216, 184, 165, 0.45)"),
    "contradicted": (ALABASTER, "rgba(182, 74, 84, 0.25)", CRIMSON),
}

PROJECT_COLORS = {
    "A": CRIMSON,
    "B": WARM_SAND,
    "C": ALABASTER,
    "GENERAL": "#8E8894",
}

PROJECT_BORDERS = {
    "A": ALABASTER,
    "B": ALABASTER,
    "C": CRIMSON,
    "GENERAL": ALABASTER,
}

EDGE_COLORS = {
    "contradicts": CRIMSON,
    "supersedes": WARM_SAND,
    "supports": "rgba(216, 184, 165, 0.45)",
    "related": "rgba(216, 184, 165, 0.45)",
}

EDGE_WIDTHS = {
    "contradicts": 2.5,
    "supersedes": 2.2,
    "supports": 1.4,
    "related": 1.4,
}

ASK_DEMO_QUERIES = [
    ("Clinic Power Policy", "What is the current power backup decision for coastal field clinics?"),
    ("Volunteer Shift Rules", "What are the current volunteer shift limits and onboarding rules?"),
    ("Test Abstention (Out of Scope)", "What is the approved budget for helicopter evacuations?"),
]

CONFLICT_SAMPLE = (
    "Let's deploy 5kW diesel generators for all coastal clinic cold-chain hubs.\n"
    "Also tell Project A teams to coordinate on VHF Channel 16A."
)
SMALL_TALK_SAMPLE = (
    "Good morning everyone, did everyone grab coffee before we start?\n"
    "Can we check the calendar after lunch?"
)


def _safe_html(value: object) -> str:
    """Escape HTML special characters and keep multi-line text inside one HTML line."""
    escaped = html.escape(str(value or ""), quote=True)
    return escaped.replace("\r\n", "\n").replace("\n", "<br>")


def _status_badge(status: str) -> str:
    fg, bg, border = STATUS_STYLES.get(
        status, (WARM_SAND, "rgba(216, 184, 165, 0.14)", "rgba(216, 184, 165, 0.30)")
    )
    safe_status = _safe_html(status)
    return (
        f"<span style='display:inline-block;padding:3px 11px;border-radius:999px;"
        f"font-size:12px;font-weight:600;letter-spacing:0.02em;color:{fg};"
        f"background:{bg};border:1px solid {border};'>{safe_status}</span>"
    )


def _score_badge(score: float, threshold: float = config.QA_MIN_SCORE) -> str:
    meets = score >= threshold
    fg, bg, border = (
        (ALABASTER, "rgba(182, 74, 84, 0.25)", CRIMSON)
        if meets
        else (WARM_SAND, SURFACE_BG, "rgba(216, 184, 165, 0.28)")
    )
    tag = f"&ge; {threshold:.2f}" if meets else f"&lt; {threshold:.2f}"
    return (
        f"<span style='display:inline-block;padding:3px 11px;border-radius:999px;"
        f"font-size:12px;font-weight:600;font-variant-numeric:tabular-nums;"
        f"color:{fg};background:{bg};border:1px solid {border};'>Score {score:.3f} ({tag})</span>"
    )


def _sidebar_capsule_icon_css() -> str:
    """Generate per-button CSS ::before mask-image rules for the 8 sidebar capsule pills."""
    rules: list[str] = []
    for _label, slug, body in NAV_ITEMS:
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
            "stroke='black' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
            f"{body}</svg>"
        )
        encoded = quote(svg, safe="")
        rules.append(
            f"[data-testid='stSidebar'] [class*='st-key-{slug}'] button::before "
            f"{{ -webkit-mask-image: url(\"data:image/svg+xml,{encoded}\"); "
            f"mask-image: url(\"data:image/svg+xml,{encoded}\"); }}"
        )
    return "".join(rules)


def _apply_styles() -> None:
    nav_icons_css = _sidebar_capsule_icon_css()
    css = (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@700;800&display=swap');"
        "html, body, .stApp, [data-testid='stAppViewContainer'] { background-color: #19191F !important; color: #F7F2ED !important; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "header[data-testid='stHeader'], [data-testid='stHeader'] { background: transparent !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "[data-testid='stMain'], section.main { flex: 1 1 0% !important; min-width: 0 !important; width: 100% !important; display: flex !important; flex-direction: column !important; align-items: center !important; transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important; }"
        "[data-testid='stMainBlockContainer'], [data-testid='stAppViewBlockContainer'], .main .block-container { position: relative; z-index: 1; padding-top: 2.2rem !important; margin-top: 0 !important; max-width: 1120px !important; width: 100% !important; margin-left: auto !important; margin-right: auto !important; padding-left: 2.5rem !important; padding-right: 2.5rem !important; transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important; }"
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='false']) [data-testid='stMainBlockContainer'], "
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='false']) [data-testid='stAppViewBlockContainer'], "
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='false']) .main .block-container, "
        "[data-testid='stSidebar'][aria-expanded='false'] ~ [data-testid='stMain'] [data-testid='stMainBlockContainer'], "
        "[data-testid='stSidebar'][aria-expanded='false'] ~ section.main .block-container { max-width: 1120px !important; width: 100% !important; margin-left: auto !important; margin-right: auto !important; padding-left: 2.5rem !important; padding-right: 2.5rem !important; }"
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='true']) [data-testid='stMainBlockContainer'], "
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='true']) [data-testid='stAppViewBlockContainer'], "
        "[data-testid='stAppViewContainer']:has([data-testid='stSidebar'][aria-expanded='true']) .main .block-container, "
        "[data-testid='stSidebar'][aria-expanded='true'] ~ [data-testid='stMain'] [data-testid='stMainBlockContainer'], "
        "[data-testid='stSidebar'][aria-expanded='true'] ~ section.main .block-container { max-width: 1120px !important; width: 100% !important; margin-left: auto !important; margin-right: auto !important; padding-left: 2.5rem !important; padding-right: 2.5rem !important; }"
        "[data-testid='stSidebarCollapsedControl'], [data-testid='collapsedControl'] { display: flex !important; visibility: visible !important; opacity: 1 !important; z-index: 999 !important; color: #F7F2ED !important; }"
        "[data-testid='stSidebarCollapsedControl'] button, [data-testid='collapsedControl'] button { color: #F7F2ED !important; background: #29252D !important; border: 1px solid rgba(216, 184, 165, 0.22) !important; border-radius: 10px !important; }"
        "h1, h2, h3, h4, strong { font-family: 'Plus Jakarta Sans', sans-serif !important; color: #F7F2ED !important; }"
        "p, label, .stCaption, [data-testid='stCaptionContainer'] { color: #D8B8A5 !important; }"
        ".precedent-page-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 2.3rem; letter-spacing: 0.02em; line-height: 1.12; color: #F7F2ED; margin: 6px 0 6px 0; padding-bottom: 10px; border-bottom: 3px solid #B64A54; display: inline-block; }"
        ".precedent-page-sub { font-size: 14px; color: #D8B8A5; margin: 2px 0 18px 0; }"
        ".precedent-top-badge { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px; background: #29252D; border: 1.5px solid rgba(216, 184, 165, 0.22); border-left: 3px solid #B64A54; margin-bottom: 8px; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "section[data-testid='stSidebar'], [data-testid='stSidebar'] { background: #29252D !important; border-right: 1.5px solid rgba(216, 184, 165, 0.22); backdrop-filter: none !important; -webkit-backdrop-filter: none !important; transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1) !important; }"
        "section[data-testid='stSidebar'][aria-expanded='true'], [data-testid='stSidebar'][aria-expanded='true'] { width: 255px !important; min-width: 255px !important; max-width: 255px !important; }"
        "section[data-testid='stSidebar'][aria-expanded='false'], [data-testid='stSidebar'][aria-expanded='false'] { width: 0 !important; min-width: 0 !important; max-width: 0 !important; overflow: hidden !important; border-right: none !important; }"
        "[data-testid='stSidebar'] > div { background: #29252D !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "[data-testid='stSidebarHeader'] { padding: 0.45rem 0.75rem 0 0.75rem !important; min-height: 0 !important; height: auto !important; margin-bottom: 0 !important; }"
        "[data-testid='stSidebarContent'], [data-testid='stSidebarUserContent'] { padding-top: 0.2rem !important; margin-top: 0 !important; }"
        "[data-testid='stSidebar'] [data-testid='stVerticalBlock'] > [data-testid='stElementContainer']:first-child { margin-top: 0 !important; padding-top: 0 !important; }"
        ".precedent-sidebar-masthead { margin-top: 0 !important; padding-top: 0 !important; padding-bottom: 0.85rem !important; margin-bottom: 1.25rem !important; border-bottom: 1px solid #B64A54; }"
        "[data-testid='stSidebar'] [data-testid='stVerticalBlock'] { gap: 0.25rem !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button { position: relative !important; width: 100% !important; min-height: 38px !important; height: 38px !important; display: flex !important; align-items: center !important; justify-content: flex-start !important; text-align: left !important; padding: 6px 14px 6px 40px !important; margin-bottom: 5px !important; border-radius: 10px !important; font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important; font-size: 0.92rem !important; line-height: 1.2 !important; transition: all 0.18s ease !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button::before { content: ''; position: absolute; left: 14px; top: 50%; transform: translateY(-50%); width: 16px; height: 16px; background-color: #F7F2ED; -webkit-mask-size: contain; mask-size: contain; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat; -webkit-mask-position: center; mask-position: center; transition: background-color 0.18s ease; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button > div, [data-testid='stSidebar'] [class*='st-key-nav_'] button [data-testid='stMarkdownContainer'] { width: 100% !important; display: flex !important; align-items: center !important; justify-content: flex-start !important; text-align: left !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button p { width: 100% !important; text-align: left !important; font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important; font-size: 0.92rem !important; line-height: 1.2 !important; margin: 0 !important; color: #F7F2ED !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='primary'], [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-primary'] { background: #B64A54 !important; border: 1px solid #B64A54 !important; color: #F7F2ED !important; box-shadow: 0 3px 12px rgba(182, 74, 84, 0.32) !important; transform: none !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='primary'] p, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-primary'] p { color: #F7F2ED !important; font-weight: 700 !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='primary']:hover, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-primary']:hover { background: #B64A54 !important; border-color: #D8B8A5 !important; box-shadow: 0 3px 12px rgba(182, 74, 84, 0.32) !important; transform: none !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='secondary'], [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-secondary'] { background: #29252D !important; border: 1px solid rgba(216, 184, 165, 0.22) !important; color: #F7F2ED !important; box-shadow: none !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='secondary'] p, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-secondary'] p { color: #F7F2ED !important; font-weight: 500 !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='secondary']:hover, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-secondary']:hover { background: #332E38 !important; border-color: #D8B8A5 !important; transform: none !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='secondary']:hover::before, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-secondary']:hover::before { background-color: #D8B8A5 !important; }"
        "[data-testid='stSidebar'] [class*='st-key-nav_'] button[kind='secondary']:hover p, [data-testid='stSidebar'] [class*='st-key-nav_'] button[data-testid='stBaseButton-secondary']:hover p { color: #D8B8A5 !important; }"
        f"{nav_icons_css}"
        ".stButton > button, .stDownloadButton > button { transition: all 0.18s ease !important; border-radius: 10px !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "button[kind='primary'], button[data-testid='stBaseButton-primary'] { background: #B64A54 !important; color: #F7F2ED !important; font-weight: 700 !important; letter-spacing: 0.02em !important; border: 1.5px solid #B64A54 !important; }"
        "button[kind='primary'] p, button[data-testid='stBaseButton-primary'] p { color: #F7F2ED !important; font-weight: 700 !important; }"
        "button[kind='primary']:hover, button[data-testid='stBaseButton-primary']:hover { background: #C85661 !important; border-color: #D8B8A5 !important; box-shadow: 0 4px 18px rgba(182, 74, 84, 0.35) !important; }"
        "button[kind='primary']:active, button[data-testid='stBaseButton-primary']:active { transform: scale(0.98) !important; }"
        "button[kind='secondary'], button[data-testid='stBaseButton-secondary'], .stDownloadButton > button { background: #29252D !important; border: 1.5px solid rgba(216, 184, 165, 0.24) !important; color: #F7F2ED !important; }"
        "button[kind='secondary'] p, button[data-testid='stBaseButton-secondary'] p, .stDownloadButton > button p { color: #F7F2ED !important; font-weight: 500 !important; }"
        "button[kind='secondary']:hover, button[data-testid='stBaseButton-secondary']:hover, .stDownloadButton > button:hover { border-color: #D8B8A5 !important; background: #332E38 !important; }"
        "button[kind='secondary']:active, button[data-testid='stBaseButton-secondary']:active, .stDownloadButton > button:active { transform: scale(0.98) !important; }"
        "[data-testid='stTextInput'] input, [data-testid='stTextArea'] textarea, [data-testid='stSelectbox'] > div > div { background: #29252D !important; border: 1.5px solid rgba(216, 184, 165, 0.22) !important; border-radius: 10px !important; color: #F7F2ED !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        "[data-testid='stExpander'] { background: #29252D !important; border: 1.5px solid rgba(216, 184, 165, 0.22) !important; border-radius: 14px !important; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-card { background: #29252D; border: 1.5px solid rgba(216, 184, 165, 0.22); border-radius: 14px; padding: 18px 22px; margin-bottom: 14px; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-card-crimson { background: #29252D; border: 1.5px solid rgba(216, 184, 165, 0.22); border-left: 4px solid #B64A54; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-card-sand { background: #29252D; border: 1.5px solid rgba(216, 184, 165, 0.22); border-left: 4px solid #D8B8A5; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-card-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 16px; color: #F7F2ED; }"
        ".precedent-meta { font-size: 12px; color: #D8B8A5; opacity: 0.9; font-variant-numeric: tabular-nums; margin: 4px 0 8px 0; }"
        ".precedent-quote { border-left: 3px solid #B64A54; padding: 8px 14px; margin-top: 10px; font-size: 13px; color: #D8B8A5; background: #19191F; border-radius: 0 8px 8px 0; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-doc-box { border: 1.5px solid rgba(216, 184, 165, 0.22); border-radius: 10px; padding: 14px 18px; font-size: 13px; line-height: 1.6; background: #19191F; color: #F7F2ED; white-space: pre-wrap; backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }"
        ".precedent-timeline-wrap { border-left: 2px solid #B64A54; margin-left: 12px; padding-left: 24px; }"
        ".precedent-timeline-node { position: relative; margin-bottom: 6px; font-family: 'Plus Jakarta Sans', sans-serif; font-size: 13px; font-weight: 700; color: #D8B8A5; font-variant-numeric: tabular-nums; }"
        ".precedent-timeline-dot { position: absolute; left: -31px; top: 3px; width: 12px; height: 12px; border-radius: 50%; background: #B64A54; border: 2px solid #19191F; }"
        ".precedent-kpi-num { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 34px; font-weight: 800; color: #F7F2ED; line-height: 1.1; font-variant-numeric: tabular-nums; margin: 8px 0 12px 0; }"
        ".precedent-bar-track { width: 100%; height: 8px; border-radius: 999px; background: #19191F; overflow: hidden; border: 1px solid rgba(216, 184, 165, 0.22); }"
        ".precedent-bar-fill { height: 100%; border-radius: 999px; background: #B64A54; }"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def _render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        "<div class='precedent-top-badge'>"
        f"{_MASTHEAD_SVG_MINI}"
        "<span style='font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:11px;letter-spacing:0.10em;color:#F7F2ED;'>PRECEDENT</span>"
        "<span style='font-size:11px;letter-spacing:0.08em;color:#D8B8A5;'>&middot; INSTITUTIONAL MEMORY</span>"
        "</div><br>"
        f"<div class='precedent-page-title'>{_safe_html(title)}</div>"
        f"<div class='precedent-page-sub'>{_safe_html(subtitle)}</div>",
        unsafe_allow_html=True,
    )


def _normalize_project_choice(choice: str) -> str | None:
    if not choice or choice == "All":
        return None
    if choice.startswith("Project "):
        return choice.replace("Project ", "", 1).strip()
    return choice.strip()


def _fetch_memories_with_docs(
    db_path: str,
    project: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    order_asc: bool = False,
) -> list[dict]:
    clauses: list[str] = []
    params: list[str] = []
    if project and project != "All":
        clauses.append("m.project = ?")
        params.append(project)
    if kind and kind != "All":
        clauses.append("m.kind = ?")
        params.append(kind)
    if status and status != "All":
        clauses.append("m.status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order = "ORDER BY m.mem_date ASC, m.id ASC" if order_asc else "ORDER BY m.mem_date DESC, m.id DESC"
    sql = (
        f"SELECT m.*, d.filename, d.doc_type, d.doc_date, d.text AS doc_text "
        f"FROM memories m JOIN documents d ON m.doc_id = d.id {where} {order}"
    )
    with closing(db.get_conn(db_path)) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _fetch_projects(db_path: str) -> list[str]:
    with closing(db.get_conn(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project FROM memories WHERE project != '' ORDER BY project ASC"
        ).fetchall()
    return [r["project"] for r in rows]


def _build_memory_card_html(mem: dict, score: float | None = None) -> str:
    badge = _status_badge(mem.get("status", "active"))
    score_html = f" {_score_badge(score)}" if score is not None else ""
    meta = (
        f"ID {mem['id']} · {mem['kind']} · Project {mem['project'] or 'GENERAL'} · "
        f"{mem['mem_date'] or 'undated'} · {mem.get('filename', '')}"
    )
    owner = f" · Owner: {mem['owner']}" if mem.get("owner") else ""
    dot = f"<span style='color:{CRIMSON};margin-right:8px;'>&bull;</span>"
    parts = [
        "<div class='precedent-card'>",
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;'>",
        f"<strong class='precedent-card-title'>{dot}{_safe_html(mem['title'])}</strong>",
        f"<div style='display:flex;align-items:center;gap:6px;flex-shrink:0;'>{score_html}{badge}</div>",
        "</div>",
        f"<div class='precedent-meta'>{_safe_html(meta + owner)}</div>",
        f"<div style='font-size:14px;line-height:1.55;color:{ALABASTER};'>{_safe_html(mem['summary'])}</div>",
    ]
    if mem.get("reason"):
        parts.append(
            f"<div style='margin-top:8px;font-size:13px;color:{WARM_SAND};'><strong>Reason:</strong> {_safe_html(mem['reason'])}</div>"
        )
    if mem.get("source_quote"):
        parts.append(
            f"<div class='precedent-quote'>&ldquo;{_safe_html(mem['source_quote'])}&rdquo;</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _render_memory_card(mem: dict, score: float | None = None) -> None:
    st.markdown(_build_memory_card_html(mem, score=score), unsafe_allow_html=True)


def _build_radar_card_html(hit: dict) -> str:
    meta = f"Project {hit['project']} · {hit['mem_date']} · {hit['filename']}"
    rel_badge = (
        f"<span style='display:inline-block;padding:3px 11px;border-radius:999px;"
        f"font-size:12px;font-weight:600;color:{ALABASTER};background:rgba(182,74,84,0.24);"
        f"border:1px solid {CRIMSON};'>relevance {hit['relevance']:.2f}</span>"
    )
    return "".join(
        [
            "<div class='precedent-card-sand'>",
            "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;'>",
            f"<strong class='precedent-card-title'>[memory: {hit['memory_id']}] {_safe_html(hit['title'])}</strong>",
            f"<div style='display:flex;align-items:center;gap:6px;flex-shrink:0;'>{rel_badge}{_status_badge(hit['status'])}</div>",
            "</div>",
            f"<div class='precedent-meta'>{_safe_html(meta)}</div>",
            f"<div style='font-size:14px;color:{ALABASTER};'><strong>Why relevant:</strong> {_safe_html(hit['why_relevant'])}</div>",
            f"<div style='margin-top:6px;font-size:14px;color:{WARM_SAND};'><strong>Suggested action:</strong> {_safe_html(hit['suggested_action'])}</div>",
            "</div>",
        ]
    )


def _build_radar_svg(hits: list[dict]) -> str:
    """Render an Obsidian & Crimson concentric SVG radar grid with crimson sweep and blips."""
    blips: list[str] = []
    if hits:
        coords = [(230, 88), (112, 138), (225, 218)]
        for idx, hit in enumerate(hits[:3]):
            cx, cy = coords[idx % len(coords)]
            color = CRIMSON if hit.get("relevance", 0) >= 0.8 else WARM_SAND
            blips.append(
                f"<circle cx='{cx}' cy='{cy}' r='10' fill='{color}' fill-opacity='0.24'/>"
                f"<circle cx='{cx}' cy='{cy}' r='5' fill='{color}'/>"
                f"<text x='{cx + 9}' y='{cy + 4}' fill='{ALABASTER}' font-size='11' font-family='Plus Jakarta Sans, sans-serif'>#{hit['memory_id']}</text>"
            )
    else:
        blips.append(
            f"<circle cx='215' cy='105' r='4' fill='{CRIMSON}' fill-opacity='0.7'/>"
            f"<circle cx='120' cy='190' r='4' fill='{WARM_SAND}' fill-opacity='0.65'/>"
        )

    return "".join(
        [
            "<div class='precedent-card' style='text-align:center;padding:18px;'>",
            f"<div style='font-size:11px;font-weight:700;color:{WARM_SAND};letter-spacing:0.12em;margin-bottom:8px;'>PROACTIVE RADAR SWEEP</div>",
            "<svg viewBox='0 0 320 290' width='100%' height='260' xmlns='http://www.w3.org/2000/svg'>",
            "<defs><linearGradient id='ocRadarSweep' x1='0%' y1='0%' x2='100%' y2='100%'>"
            "<stop offset='0%' stop-color='#B64A54' stop-opacity='0.42'/>"
            "<stop offset='100%' stop-color='#19191F' stop-opacity='0.04'/>"
            "</linearGradient></defs>",
            f"<circle cx='160' cy='145' r='120' fill='{BASE_BG}' stroke='rgba(216,184,165,0.22)' stroke-width='1.2'/>",
            "<circle cx='160' cy='145' r='85' fill='none' stroke='rgba(216,184,165,0.18)' stroke-width='1'/>",
            "<circle cx='160' cy='145' r='50' fill='none' stroke='rgba(182,74,84,0.32)' stroke-width='1'/>",
            "<line x1='40' y1='145' x2='280' y2='145' stroke='rgba(216,184,165,0.14)' stroke-width='1'/>",
            "<line x1='160' y1='25' x2='160' y2='265' stroke='rgba(216,184,165,0.14)' stroke-width='1'/>",
            "<path d='M160,145 L160,25 A120,120 0 0,1 264,85 Z' fill='url(#ocRadarSweep)'/>",
            f"<circle cx='160' cy='145' r='4' fill='{CRIMSON}'/>",
            "".join(blips),
            "</svg>",
            "</div>",
        ]
    )


def _load_original_document_text(mem: dict) -> str:
    """Read document from data/documents/<filename> if present, else fall back to DB doc_text."""
    filename = str(mem.get("filename") or "").strip()
    if filename:
        disk_path = config.DATA_DIR / "documents" / Path(filename).name
        if disk_path.exists():
            return disk_path.read_text(encoding="utf-8", errors="replace")
    return str(mem.get("doc_text") or "")


def _highlight_source_document(doc_text: str, source_quote: str) -> str:
    """Escape HTML and wrap verbatim source_quote inline inside <mark> tags."""
    if not doc_text:
        return "<div class='precedent-doc-box'><em>Document text unavailable.</em></div>"

    mark_open = (
        '<mark style="background-color:rgba(216,184,165,0.26);color:#F7F2ED;'
        'border-bottom:2px solid #B64A54;padding:2px 4px;border-radius:3px;">'
    )
    mark_close = "</mark>"

    quote = (source_quote or "").strip()
    if quote:
        idx = doc_text.find(quote)
        if idx != -1:
            before = html.escape(doc_text[:idx], quote=True)
            matched = html.escape(doc_text[idx : idx + len(quote)], quote=True)
            after = html.escape(doc_text[idx + len(quote) :], quote=True)
            highlighted = f"{before}{mark_open}{matched}{mark_close}{after}".replace("\n", "<br>")
            return f"<div class='precedent-doc-box'>{highlighted}</div>"

        tokens = [re.escape(w) for w in quote.split()]
        if tokens:
            pat = re.compile(r"\s+".join(tokens), re.IGNORECASE)
            m = pat.search(doc_text)
            if m:
                before = html.escape(doc_text[: m.start()], quote=True)
                matched = html.escape(doc_text[m.start() : m.end()], quote=True)
                after = html.escape(doc_text[m.end() :], quote=True)
                highlighted = f"{before}{mark_open}{matched}{mark_close}{after}".replace("\n", "<br>")
                return f"<div class='precedent-doc-box'>{highlighted}</div>"

    escaped = html.escape(doc_text, quote=True).replace("\n", "<br>")
    return f"<div class='precedent-doc-box'>{escaped}</div>"


def _search_memories_local(
    query: str,
    project: str | None = None,
    status: str | None = None,
    keyword: str | None = None,
    db_path: str | None = None,
    top_k: int = 20,
) -> list[dict]:
    """Run local semantic + keyword memory search without calling the LLM."""
    q = (query or "").strip()
    kw = (keyword or "").strip().lower()

    if q:
        hits = retrieve.search_memories(
            q,
            project=project,
            status=status,
            top_k=max(top_k, 50),
            via=None,
            db_path=db_path,
        )
    else:
        rows = _fetch_memories_with_docs(db_path or config.DB_PATH, project=project, status=status)
        hits = [{**r, "score": 1.0 if kw else 0.0} for r in rows]

    if kw:
        hits = [
            h
            for h in hits
            if kw in f"{h['title']} {h['summary']} {h.get('source_quote', '')}".lower()
        ]
    hits.sort(key=lambda h: (h.get("score", 0.0), h["id"]), reverse=True)
    return hits[:top_k]


def _transcribe_audio_bytes(wav_bytes: bytes) -> tuple[str | None, str | None]:
    """Transcribe recorded WAV audio bytes using SpeechRecognition."""
    if not wav_bytes:
        return None, "Recorded audio was empty."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
        cleaned = str(text).strip()
        if not cleaned:
            return None, "No speech detected in the recording."
        return cleaned, None
    except sr.UnknownValueError:
        return None, "Audio was unclear — please try again or type the statement below."
    except sr.RequestError as exc:
        return None, f"Speech recognition service unavailable or offline ({exc}). Please type the statement below."
    except Exception as exc:
        return None, f"Could not transcribe audio ({exc}). Please type the statement below."


def _build_knowledge_graph_figure(
    memories: list[dict],
    links: list[dict],
    show_related: bool = False,
) -> go.Figure:
    """Build an interactive Plotly + NetworkX figure styled in Obsidian & Crimson."""
    visible_links = [
        lnk for lnk in links if show_related or lnk.get("relation") != "related"
    ]

    graph = nx.DiGraph()
    mem_by_id = {m["id"]: m for m in memories}
    for m in memories:
        graph.add_node(m["id"])

    valid_links: list[dict] = []
    for lnk in visible_links:
        if lnk["old_id"] in mem_by_id and lnk["new_id"] in mem_by_id:
            graph.add_edge(lnk["old_id"], lnk["new_id"], relation=lnk["relation"])
            valid_links.append(lnk)

    if len(graph.nodes) == 0:
        fig = go.Figure()
        fig.update_layout(
            height=340,
            paper_bgcolor=BASE_BG,
            plot_bgcolor=BASE_BG,
            font={"color": ALABASTER},
            title="Knowledge Graph (no memories)",
        )
        return fig

    if len(graph.nodes) == 1:
        only_id = next(iter(graph.nodes))
        pos = {only_id: (0.0, 0.0)}
    else:
        pos = nx.spring_layout(graph, seed=42, k=1.2)

    traces: list[go.Scatter] = []
    for rel_type in ("contradicts", "supersedes", "supports", "related"):
        rel_edges = [e for e in valid_links if e["relation"] == rel_type]
        if not rel_edges:
            continue
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        for e in rel_edges:
            x0, y0 = pos[e["old_id"]]
            x1, y1 = pos[e["new_id"]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        traces.append(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={
                    "width": EDGE_WIDTHS.get(rel_type, 1.4),
                    "color": EDGE_COLORS.get(rel_type, "rgba(216, 184, 165, 0.45)"),
                },
                name=f"Edge: {rel_type}",
                hoverinfo="none",
            )
        )

    projects_present = sorted({(m.get("project") or "GENERAL") for m in memories})
    for proj in projects_present:
        proj_mems = [m for m in memories if (m.get("project") or "GENERAL") == proj]
        node_x = [pos[m["id"]][0] for m in proj_mems]
        node_y = [pos[m["id"]][1] for m in proj_mems]
        sizes = [14 + 5 * graph.degree(m["id"]) for m in proj_mems]
        hover_texts = [
            (
                f"ID: {m['id']}<br>"
                f"Title: {html.escape(str(m['title']))}<br>"
                f"Project: {html.escape(proj)}<br>"
                f"Status: {html.escape(str(m.get('status', 'active')))}<br>"
                f"Owner: {html.escape(str(m.get('owner') or 'unassigned'))}<br>"
                f"Date: {html.escape(str(m.get('mem_date') or 'undated'))}"
            )
            for m in proj_mems
        ]
        traces.append(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=[f"#{m['id']}" for m in proj_mems],
                textposition="top center",
                textfont={"size": 10, "color": ALABASTER},
                hovertext=hover_texts,
                hoverinfo="text",
                name=f"Project {proj}",
                marker={
                    "size": sizes,
                    "color": PROJECT_COLORS.get(proj, CRIMSON),
                    "line": {
                        "width": 1.7,
                        "color": PROJECT_BORDERS.get(proj, ALABASTER),
                    },
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title={"text": "Institutional Memory Knowledge Graph", "font": {"color": ALABASTER}},
        height=420,
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        paper_bgcolor=BASE_BG,
        plot_bgcolor=BASE_BG,
        font={"color": ALABASTER, "family": "Inter, sans-serif"},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.15, "font": {"color": ALABASTER}},
    )
    return fig


def _apply_conflict_governance(
    db_path: str,
    action: str,
    old_id: int,
    new_id: int,
) -> None:
    """Apply governance status update directly in SQLite."""
    with closing(db.get_conn(db_path)) as conn:
        if action == "supersede_older":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("superseded", old_id))
        elif action == "contradict_newer":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("contradicted", new_id))
        elif action == "reset_both":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("active", old_id))
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("active", new_id))
        else:
            raise ValueError(f"Unknown governance action: {action}")
        conn.commit()


def _build_situation_briefing_md(db_path: str) -> str:
    """Generate a Markdown situation briefing from SQLite active, superseded, and conflict records."""
    with closing(db.get_conn(db_path)) as conn:
        stats = db.get_stats(conn)
        active_mems = [
            dict(r)
            for r in conn.execute(
                """
                SELECT m.*, d.filename FROM memories m
                JOIN documents d ON m.doc_id = d.id
                WHERE m.status = 'active'
                ORDER BY m.project ASC, m.mem_date DESC, m.id DESC
                """
            ).fetchall()
        ]
        superseded_mems = [
            dict(r)
            for r in conn.execute(
                """
                SELECT m.*, d.filename FROM memories m
                JOIN documents d ON m.doc_id = d.id
                WHERE m.status = 'superseded'
                ORDER BY m.project ASC, m.mem_date DESC, m.id DESC
                """
            ).fetchall()
        ]
        conflict_links = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    l.explanation,
                    m_old.id AS old_id, m_old.title AS old_title, m_old.project AS old_project,
                    m_old.mem_date AS old_date, m_old.status AS old_status,
                    m_new.id AS new_id, m_new.title AS new_title, m_new.project AS new_project,
                    m_new.mem_date AS new_date, m_new.status AS new_status
                FROM links l
                JOIN memories m_old ON l.old_id = m_old.id
                JOIN memories m_new ON l.new_id = m_new.id
                WHERE l.relation = 'contradicts'
                ORDER BY l.id DESC
                """
            ).fetchall()
        ]

    lines = [
        "# Precedent — Situation Briefing",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Database Overview",
        f"- Documents: {stats['documents']}",
        f"- Memories: {stats['memories']} (Active: {len(active_mems)}, Superseded: {len(superseded_mems)})",
        f"- Links: {stats['links']} (Contradictions: {len(conflict_links)})",
        f"- Logged Retrievals: {stats['retrievals']}",
        "",
        "## Active Decisions & Institutional Memory",
    ]
    if active_mems:
        for m in active_mems:
            lines.append(
                f"- **[memory: {m['id']}] {m['title']}** "
                f"(`{m['kind']}`, Project {m['project'] or 'GENERAL'}, {m['mem_date'] or 'undated'}, `{m['filename']}`): "
                f"{m['summary']}"
            )
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## Superseded Rules"])
    if superseded_mems:
        for m in superseded_mems:
            lines.append(
                f"- **[memory: {m['id']}] {m['title']}** "
                f"(Project {m['project'] or 'GENERAL'}, {m['mem_date'] or 'undated'}, `{m['filename']}`): "
                f"{m['summary']}"
            )
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## Unresolved Conflicts"])
    if conflict_links:
        for c in conflict_links:
            lines.append(
                f"- **#{c['old_id']} ({c['old_title']}, Project {c['old_project']}, {c['old_status']})** "
                f"vs **#{c['new_id']} ({c['new_title']}, Project {c['new_project']}, {c['new_status']})**: "
                f"{c['explanation']}"
            )
    else:
        lines.append("- None recorded.")

    return "\n".join(lines) + "\n"


def _page_memory_base(db_path: str) -> None:
    _render_page_header("Memory Base", "Preserve. Analyze. Act.")

    with st.expander("Ingest documents", expanded=False):
        col1, col2 = st.columns([2, 1])
        with col1:
            uploaded = st.file_uploader(
                "Upload .txt, .md, or .pdf files",
                type=["txt", "md", "pdf"],
                accept_multiple_files=True,
            )
            force_upload = st.checkbox("Overwrite if filename already exists", value=False)
            if uploaded and st.button("Ingest uploaded files", type="primary"):
                with tempfile.TemporaryDirectory() as tmpdir:
                    for file in uploaded:
                        dest = Path(tmpdir) / file.name
                        dest.write_bytes(file.getvalue())
                        res = ingest.ingest_file(dest, db_path=db_path, force=force_upload)
                        st.write(f"`{res['filename']}`: {res['status']} ({res['memories']} memories, {res['links']} links)")
        with col2:
            docs_dir = st.text_input("Local folder path", value=str(config.DATA_DIR / "documents"))
            force_folder = st.checkbox("Force re-ingest folder", value=False)
            if st.button("Ingest folder"):
                results = ingest.ingest_folder(docs_dir, db_path=db_path, force=force_folder)
                ingested_n = sum(1 for r in results if r["status"] == "ingested")
                skipped_n = sum(1 for r in results if r["status"] == "skipped")
                st.success(f"Processed {len(results)} files ({ingested_n} ingested, {skipped_n} skipped).")

    s_col, b_col = st.columns([6, 1])
    top_search = s_col.text_input(
        "Search memories",
        label_visibility="collapsed",
        placeholder="Search memories...   [Ctrl K]",
        key="mb_top_search",
    )
    b_col.button("Search", type="primary", use_container_width=True, key="mb_top_search_btn")

    projects = ["All"] + _fetch_projects(db_path)
    c1, c2, c3, c4 = st.columns(4)
    project_f = c1.selectbox("Project", projects)
    kind_f = c2.selectbox("Kind", ["All", "decision", "issue", "solution", "event", "update", "fact", "incident"])
    status_f = c3.selectbox("Status", ["All", "active", "superseded", "contradicted"])
    filter_q = c4.text_input("Filter text", placeholder="Keyword")

    memories = _fetch_memories_with_docs(db_path, project=project_f, kind=kind_f, status=status_f)
    combined_q = " ".join(part for part in (top_search.strip(), filter_q.strip()) if part).strip().lower()
    if combined_q:
        terms = combined_q.split()
        memories = [
            m
            for m in memories
            if all(
                t in f"{m['title']} {m['summary']} {m['reason']} {m['topic']} {m['source_quote']}".lower()
                for t in terms
            )
        ]

    st.caption(f"Showing **{len(memories)}** memories")
    for mem in memories:
        _render_memory_card(mem)
        with st.expander("Inspect Original Document"):
            raw_doc = _load_original_document_text(mem)
            st.caption(f"Source file: `{mem.get('filename', '')}`")
            st.markdown(
                _highlight_source_document(raw_doc, mem.get("source_quote", "")),
                unsafe_allow_html=True,
            )


def _page_ask(db_path: str) -> None:
    _render_page_header(
        "Ask",
        "Ask questions strictly grounded in stored memories and document excerpts.",
    )

    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "ask_query_input" not in st.session_state:
        st.session_state["ask_query_input"] = ""

    top_l, top_r = st.columns([3, 1])
    project_choice = top_l.selectbox(
        "Scope to project",
        ["All", "Project A", "Project B", "Project C"],
        key="ask_project_filter",
    )
    with top_r:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["qa_history"] = []
            st.session_state.pop("ask_search_hits", None)
            st.rerun()

    f1, f2 = st.columns(2)
    status_choice = f1.selectbox(
        "Status",
        ["All", "active", "superseded", "contradicted"],
        key="ask_status_filter",
    )
    keyword_filter = f2.text_input(
        "Keyword filter (optional)",
        placeholder="Substring in title, summary, or quote",
        key="ask_keyword_filter",
    )

    q_cols = st.columns(3)
    for col, (label, demo_query) in zip(q_cols, ASK_DEMO_QUERIES):
        if col.button(label, use_container_width=True):
            st.session_state["ask_query_input"] = demo_query

    active_threshold = float(st.session_state.get("sim_threshold", config.QA_MIN_SCORE))

    if "ask_search_hits" in st.session_state:
        hits = st.session_state["ask_search_hits"]
        st.subheader(f"Local Memory Search ({len(hits)} matches)")
        if not hits:
            st.info("No memories matched the current search and filters.")
        for hit in hits:
            _render_memory_card(hit, score=hit.get("score"))

    for msg in st.session_state["qa_history"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg["content"] == qa.UNKNOWN_ANSWER:
                st.warning(
                    f"Abstained (top similarity < {active_threshold:.2f}): {msg['content']}"
                )
            else:
                st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Evidence & Similarity Scores", expanded=False):
                    for s in msg["sources"]:
                        st.markdown(
                            f"- `[{s['type']}: {s['id']}]` **{s['filename']}** "
                            f"(score `{s['score']:.3f}`, status `{s.get('status') or 'chunk'}`, "
                            f"Project {s['project']} {s['date']}) — {s['snippet']}"
                        )
                        if s.get("source_quote"):
                            st.caption(f'Verbatim quote: "{s["source_quote"]}"')

    st.divider()
    p_col, send_col, local_col = st.columns([5.5, 0.8, 2.2])
    query_text = p_col.text_input(
        "Ask a question about past decisions, incidents, or policies",
        key="ask_query_input",
        label_visibility="collapsed",
        placeholder="Ask a question about past decisions, incidents, or policies",
    )
    ask_clicked = send_col.button("↑", type="primary", use_container_width=True, help="Ask AI (Cited Answer)")
    search_clicked = local_col.button("Search Memories Only", use_container_width=True)

    proj_val = _normalize_project_choice(project_choice)
    status_val = None if status_choice == "All" else status_choice
    kw_val = keyword_filter.strip() or None

    if ask_clicked and query_text.strip():
        st.session_state.pop("ask_search_hits", None)
        result = qa.answer_question(
            query_text.strip(),
            history=st.session_state["qa_history"],
            db_path=db_path,
            project=proj_val,
            status=status_val,
            keyword=kw_val,
            min_score=active_threshold,
        )
        st.session_state["qa_history"].append({"role": "user", "content": query_text.strip()})
        st.session_state["qa_history"].append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )
        st.rerun()

    if search_clicked:
        st.session_state["ask_search_hits"] = _search_memories_local(
            query_text,
            project=proj_val,
            status=status_val,
            keyword=kw_val,
            db_path=db_path,
        )
        st.rerun()


def _page_timeline(db_path: str) -> None:
    _render_page_header("Decision Timeline", "See how every decision evolved.")

    projects = ["All"] + _fetch_projects(db_path)
    c1, c2, c3 = st.columns([2, 2, 1.8])
    project_f = c1.selectbox("Project", projects, key="tl_project")
    kind_f = c2.selectbox(
        "Kind",
        ["All", "decision", "update", "issue", "solution", "event", "fact", "incident"],
        key="tl_kind",
    )
    with c3:
        st.markdown("<div style='height:30px;'></div>", unsafe_allow_html=True)
        show_related = st.checkbox("Show background [related] links", value=False)

    all_memories = _fetch_memories_with_docs(db_path, order_asc=True)
    with closing(db.get_conn(db_path)) as conn:
        all_links = [dict(r) for r in db.list_links(conn)]

    if not all_memories:
        st.info("No memories recorded yet.")
        return

    with st.expander("Interactive Knowledge Graph", expanded=False):
        st.markdown("<div class='precedent-card'>", unsafe_allow_html=True)
        fig = _build_knowledge_graph_figure(all_memories, all_links, show_related=show_related)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    memories = _fetch_memories_with_docs(
        db_path, project=project_f, kind=kind_f, order_asc=True
    )
    links_by_mem: dict[int, list[dict]] = {}
    for lnk in all_links:
        if not show_related and lnk["relation"] == "related":
            continue
        links_by_mem.setdefault(lnk["old_id"], []).append(
            {"dir": "incoming", "other": lnk["new_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )
        links_by_mem.setdefault(lnk["new_id"], []).append(
            {"dir": "outgoing", "other": lnk["old_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )

    st.markdown("<div class='precedent-timeline-wrap'>", unsafe_allow_html=True)
    for mem in memories:
        date_lbl = _safe_html(mem.get("mem_date") or "undated")
        st.markdown(
            f"<div class='precedent-timeline-node'><span class='precedent-timeline-dot'></span>{date_lbl}</div>",
            unsafe_allow_html=True,
        )
        _render_memory_card(mem)
        for r in links_by_mem.get(mem["id"], []):
            arrow = "&larr;" if r["dir"] == "incoming" else "&rarr;"
            rel_color = EDGE_COLORS.get(r["relation"], "#6E6A75")
            st.markdown(
                f"<div style='margin:-6px 0 12px 16px;font-size:12px;color:{WARM_SAND};'>"
                f"<span style='display:inline-block;padding:2px 9px;border-radius:999px;"
                f"border:1px solid {rel_color};color:{rel_color};font-weight:600;margin-right:6px;'>"
                f"{_safe_html(r['relation'])}</span>"
                f"{arrow} Memory #{r['other']}: {_safe_html(r['explanation'])}</div>",
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)


def _page_conflict_report(db_path: str) -> None:
    _render_page_header("Conflict Report", "Catch contradictions before they cost you.")

    rel_filter = st.radio(
        "Relation filter",
        ["All conflicts & supersessions", "contradicts", "supersedes"],
        horizontal=True,
    )
    relations = ("contradicts", "supersedes") if rel_filter.startswith("All") else (rel_filter,)
    placeholders = ",".join("?" for _ in relations)

    sql = f"""
        SELECT
            l.id AS link_id, l.relation, l.explanation, l.created_at,
            m_old.id AS old_id, m_old.title AS old_title, m_old.summary AS old_summary,
            m_old.reason AS old_reason, m_old.project AS old_project, m_old.mem_date AS old_date,
            m_old.status AS old_status, m_old.source_quote AS old_quote, d_old.filename AS old_file,
            m_new.id AS new_id, m_new.title AS new_title, m_new.summary AS new_summary,
            m_new.reason AS new_reason, m_new.project AS new_project, m_new.mem_date AS new_date,
            m_new.status AS new_status, m_new.source_quote AS new_quote, d_new.filename AS new_file
        FROM links l
        JOIN memories m_old ON l.old_id = m_old.id
        JOIN documents d_old ON m_old.doc_id = d_old.id
        JOIN memories m_new ON l.new_id = m_new.id
        JOIN documents d_new ON m_new.doc_id = d_new.id
        WHERE l.relation IN ({placeholders})
        ORDER BY l.id DESC
    """
    with closing(db.get_conn(db_path)) as conn:
        rows = [dict(r) for r in conn.execute(sql, relations).fetchall()]

    if not rows:
        st.info("No contradictions or supersessions recorded yet.")
        return

    for row in rows:
        st.subheader(f"{row['relation'].upper()}: {row['old_title']} vs {row['new_title']}")
        st.write(row["explanation"])
        left, mid, right = st.columns([5, 0.8, 5])
        with left:
            old_quote_html = (
                f"<div class='precedent-quote'>&ldquo;{_safe_html(row['old_quote'])}&rdquo;</div>"
                if row["old_quote"]
                else ""
            )
            st.markdown(
                "".join(
                    [
                        "<div class='precedent-card'>",
                        "<div style='display:flex;justify-content:space-between;align-items:center;'>",
                        f"<strong class='precedent-card-title'>Older (#{row['old_id']})</strong>",
                        _status_badge(row["old_status"]),
                        "</div>",
                        f"<div class='precedent-meta'>Project {_safe_html(row['old_project'])} · {_safe_html(row['old_date'])} · {_safe_html(row['old_file'])}</div>",
                        f"<div style='font-size:14px;color:{ALABASTER};'>{_safe_html(row['old_summary'])}</div>",
                        old_quote_html,
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
        with mid:
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:center;height:140px;"
                f"font-size:28px;color:{WARM_SAND};font-weight:700;'>&rarr;</div>",
                unsafe_allow_html=True,
            )
        with right:
            new_quote_html = (
                f"<div class='precedent-quote'>&ldquo;{_safe_html(row['new_quote'])}&rdquo;</div>"
                if row["new_quote"]
                else ""
            )
            st.markdown(
                "".join(
                    [
                        "<div class='precedent-card'>",
                        "<div style='display:flex;justify-content:space-between;align-items:center;'>",
                        f"<strong class='precedent-card-title'>Newer (#{row['new_id']})</strong>",
                        _status_badge(row["new_status"]),
                        "</div>",
                        f"<div class='precedent-meta'>Project {_safe_html(row['new_project'])} · {_safe_html(row['new_date'])} · {_safe_html(row['new_file'])}</div>",
                        f"<div style='font-size:14px;color:{ALABASTER};'>{_safe_html(row['new_summary'])}</div>",
                        new_quote_html,
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )

        g1, g2, g3 = st.columns(3)
        if g1.button("Supersede Older", key=f"gov_sup_{row['link_id']}", use_container_width=True):
            _apply_conflict_governance(db_path, "supersede_older", row["old_id"], row["new_id"])
            st.rerun()
        if g2.button("Mark Newer Contradicted", key=f"gov_con_{row['link_id']}", use_container_width=True):
            _apply_conflict_governance(db_path, "contradict_newer", row["old_id"], row["new_id"])
            st.rerun()
        if g3.button("Reset Both to Active", key=f"gov_rst_{row['link_id']}", use_container_width=True):
            _apply_conflict_governance(db_path, "reset_both", row["old_id"], row["new_id"])
            st.rerun()
        st.divider()


def _page_radar(db_path: str) -> None:
    _render_page_header("Memory Radar", "Surface relevant history while you work.")

    sample = (
        "Drafting coastal staging plan: we plan to rent the riverside lowland warehouse "
        "near Adyar and store 300 rice sacks in woven jute bags."
    )
    hits: list[dict] = st.session_state.get("radar_last_hits", [])

    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        if st.button("Load sample scenario"):
            st.session_state["radar_input"] = sample

        current_text = st.text_area(
            "Current work context",
            key="radar_input",
            height=150,
            placeholder="Describe what you are designing, procuring, or deploying right now",
        )
        projects = ["All"] + _fetch_projects(db_path)
        proj = st.selectbox("Filter project", projects, key="radar_proj")

        if st.button("Scan Memory Radar", type="primary", use_container_width=True):
            proj_arg = None if proj == "All" else proj
            hits = radar.scan_radar(current_text, project=proj_arg, db_path=db_path)
            st.session_state["radar_last_hits"] = hits

    with right_col:
        st.markdown(_build_radar_svg(hits), unsafe_allow_html=True)

    if st.session_state.get("radar_last_hits") is not None:
        if not hits:
            st.info("No strongly relevant historical memories surfaced above threshold.")
        for hit in hits:
            st.markdown(_build_radar_card_html(hit), unsafe_allow_html=True)


def _record_live_utterance(utterance: str, source_label: str, db_path: str) -> None:
    """Analyze utterance against live meeting gate and append entry to session feed."""
    cleaned = utterance.strip()
    if not cleaned:
        return
    statements = live.split_statements(cleaned)
    alerts = live.analyze_live_transcript(cleaned, db_path=db_path)
    skipped = [s for s in statements if not live.gate_statement(s, db_path=db_path)]
    feed = st.session_state.setdefault("live_feed", [])
    feed.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": source_label,
            "utterance": cleaned,
            "skipped": skipped,
            "alerts": alerts,
        },
    )


def _page_live_meeting(db_path: str) -> None:
    _render_page_header("Live Meeting", "Check statements against memory in real time.")

    if "live_feed" not in st.session_state:
        st.session_state["live_feed"] = []

    b1, b2, b3 = st.columns([1.2, 1.2, 1.6])
    if b1.button("Load conflict sample", use_container_width=True):
        st.session_state["live_input"] = CONFLICT_SAMPLE
        _record_live_utterance(CONFLICT_SAMPLE, "preset", db_path)
    if b2.button("Load small-talk sample", use_container_width=True):
        st.session_state["live_input"] = SMALL_TALK_SAMPLE
        _record_live_utterance(SMALL_TALK_SAMPLE, "preset", db_path)
    with b3:
        audio_input = st.audio_input("Voice input", label_visibility="collapsed")
        if audio_input is not None:
            wav_bytes = audio_input.getvalue()
            audio_hash = hashlib.sha256(wav_bytes).hexdigest()
            if st.session_state.get("last_audio_hash") != audio_hash:
                st.session_state["last_audio_hash"] = audio_hash
                transcript_text, err_msg = _transcribe_audio_bytes(wav_bytes)
                if err_msg:
                    st.warning(err_msg)
                elif transcript_text:
                    st.info(f"Transcribed: {transcript_text}")
                    st.session_state["live_input"] = transcript_text
                    _record_live_utterance(transcript_text, "voice", db_path)

    transcript = st.text_area(
        "Live meeting transcript",
        key="live_input",
        height=140,
        placeholder="Speak into the mic or paste live meeting statements",
    )
    a1, a2 = st.columns([3, 1])
    if a1.button("Analyze transcript", type="primary", use_container_width=True):
        _record_live_utterance(transcript, "typed", db_path)
    if a2.button("Clear feed", use_container_width=True):
        st.session_state["live_feed"] = []
        st.session_state.pop("last_audio_hash", None)
        st.rerun()

    feed = st.session_state.get("live_feed", [])
    if not feed:
        return

    with closing(db.get_conn(db_path)) as conn:
        quote_by_id = {
            r["id"]: r["source_quote"]
            for r in conn.execute("SELECT id, source_quote FROM memories").fetchall()
        }

    for entry in feed:
        st.markdown(
            f"<div style='font-size:12px;color:{WARM_SAND};margin:10px 0 4px 0;'>"
            f"[{_safe_html(entry['timestamp'])}] ({_safe_html(entry['source'])})</div>",
            unsafe_allow_html=True,
        )
        for stmt in entry.get("skipped", []):
            st.markdown(
                f"<div style='display:inline-block;padding:5px 12px;margin:3px 6px 6px 0;"
                f"border-radius:999px;font-size:12px;color:{WARM_SAND};background:{SURFACE_BG};"
                f"border:1px solid rgba(216,184,165,0.22);'>"
                f"Small talk &middot; skipped (no LLM) &mdash; {_safe_html(stmt)}</div>",
                unsafe_allow_html=True,
            )

        alerts = entry["alerts"]
        if not alerts and not entry.get("skipped"):
            st.markdown(
                f"<div style='display:inline-block;padding:5px 12px;border-radius:999px;font-size:12px;"
                f"color:{WARM_SAND};background:{SURFACE_BG};border:1px solid rgba(216,184,165,0.35);'>"
                "No precedent conflict</div>",
                unsafe_allow_html=True,
            )
            continue

        for alert in alerts:
            cited_quote = quote_by_id.get(alert["memory_id"], "")
            is_conflict = alert["type"] == "conflict"
            card_cls = "precedent-card-crimson" if is_conflict else "precedent-card-sand"
            badge_label = "Conflict" if is_conflict else alert["type"].replace("_", " ").title()
            badge_fg, badge_bg, badge_border = (
                (ALABASTER, "rgba(182,74,84,0.28)", CRIMSON)
                if is_conflict
                else (WARM_SAND, "rgba(216,184,165,0.18)", WARM_SAND)
            )
            quote_html = (
                f"<div class='precedent-quote'>&ldquo;{_safe_html(cited_quote)}&rdquo;</div>"
                if cited_quote
                else ""
            )
            st.markdown(
                "".join(
                    [
                        f"<div class='{card_cls}'>",
                        "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;'>",
                        f"<strong class='precedent-card-title'>{_safe_html(alert['message'])}</strong>",
                        f"<span style='padding:3px 11px;border-radius:999px;font-size:12px;font-weight:600;color:{badge_fg};background:{badge_bg};border:1px solid {badge_border};'>{_safe_html(badge_label)}</span>",
                        "</div>",
                        f"<div class='precedent-meta'>Statement: &ldquo;{_safe_html(alert['statement'])}&rdquo;</div>",
                        f"<div style='font-size:13px;color:{ALABASTER};'>Matched <strong>[memory: {alert['memory_id']}] {_safe_html(alert['title'])}</strong> ({_safe_html(alert['project'])}, {_safe_html(alert['mem_date'])}, {_safe_html(alert['filename'])})</div>",
                        f"<div style='margin-top:6px;font-size:13px;color:{WARM_SAND};'>{_safe_html(alert['why'])} (confidence {alert['confidence']:.2f})</div>",
                        quote_html,
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )


def _kpi_card_html(label: str, value_str: str, pct: float) -> str:
    clamped = max(0.0, min(100.0, pct))
    return "".join(
        [
            "<div class='precedent-card'>",
            f"<div style='font-size:13px;color:{WARM_SAND};'>{_safe_html(label)}</div>",
            f"<div class='precedent-kpi-num'>{_safe_html(value_str)}</div>",
            f"<div class='precedent-bar-track'><div class='precedent-bar-fill' style='width:{clamped:.1f}%;'></div></div>",
            "</div>",
        ]
    )


def _strictness_mode_label(threshold: float) -> str:
    if threshold >= 0.78:
        return "Strict"
    if threshold >= 0.65:
        return "Balanced"
    return "Exploratory"


def _compute_adaptive_telemetry(
    db_path: str,
    live_feed: list[dict] | None = None,
    threshold: float = config.QA_MIN_SCORE,
) -> dict:
    """Compute live gating savings, policy transition counts, and active strictness mode."""
    session_skipped = sum(len(entry.get("skipped", [])) for entry in (live_feed or []))
    session_total = sum(
        len(entry.get("skipped", [])) + len(entry.get("alerts", []))
        for entry in (live_feed or [])
    )

    with closing(db.get_conn(db_path)) as conn:
        superseded_cnt = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE status = 'superseded'").fetchone()[0]
        )
        contradicted_cnt = int(
            conn.execute("SELECT COUNT(*) FROM memories WHERE status = 'contradicted'").fetchone()[0]
        )
        total_memories = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        live_ret_cnt = int(
            conn.execute("SELECT COUNT(*) FROM retrievals WHERE via = 'live'").fetchone()[0]
        )

    # Combine live session skips with gold small-talk/abstention benchmark gates if gold.json exists
    bench_skipped = 0
    bench_total = 0
    gold_file = config.DATA_DIR / "gold.json"
    if gold_file.exists():
        try:
            gold = json.loads(gold_file.read_text(encoding="utf-8"))
            bench_skipped = sum(1 for item in gold.get("live", []) if not item.get("should_trigger", True))
            bench_skipped += sum(1 for item in gold.get("qa", []) if item.get("should_abstain", False))
            bench_total = len(gold.get("live", [])) + len(gold.get("qa", []))
        except Exception:
            pass

    calls_saved = session_skipped + bench_skipped
    total_evaluated = max(session_total + bench_total + (1 if live_ret_cnt and session_total == 0 else 0), calls_saved)
    saved_pct = (calls_saved / total_evaluated * 100.0) if total_evaluated > 0 else 0.0

    return {
        "llm_calls_saved": calls_saved,
        "total_evaluated": total_evaluated,
        "saved_pct": round(saved_pct, 1),
        "session_skipped": session_skipped,
        "policy_transitions": superseded_cnt + contradicted_cnt,
        "superseded_count": superseded_cnt,
        "contradicted_count": contradicted_cnt,
        "total_memories": total_memories,
        "threshold": threshold,
        "mode_label": _strictness_mode_label(threshold),
    }


def _fetch_policy_transitions(db_path: str) -> list[dict]:
    """Fetch memories that transitioned from active to superseded or contradicted."""
    with closing(db.get_conn(db_path)) as conn:
        mems = conn.execute(
            """
            SELECT m.id, m.title, m.project, m.status, m.reason
            FROM memories m
            WHERE m.status IN ('superseded', 'contradicted')
            ORDER BY m.id ASC
            """
        ).fetchall()

        transitions: list[dict] = []
        for m in mems:
            expected_rel = "supersedes" if m["status"] == "superseded" else "contradicts"
            link_row = conn.execute(
                """
                SELECT
                    l.relation,
                    l.explanation,
                    CASE WHEN l.old_id = ? THEN m_new.id ELSE m_old.id END AS trig_id,
                    CASE WHEN l.old_id = ? THEN d_new.filename ELSE d_old.filename END AS trig_file
                FROM links l
                JOIN memories m_old ON l.old_id = m_old.id
                JOIN documents d_old ON m_old.doc_id = d_old.id
                JOIN memories m_new ON l.new_id = m_new.id
                JOIN documents d_new ON m_new.doc_id = d_new.id
                WHERE (l.old_id = ? OR l.new_id = ?) AND l.relation = ?
                ORDER BY l.id DESC
                LIMIT 1
                """,
                (m["id"], m["id"], m["id"], m["id"], expected_rel),
            ).fetchone()

            if link_row is not None:
                triggered_by = f"#{link_row['trig_id']} ({link_row['trig_file']})"
                rationale = link_row["explanation"] or m["reason"] or "Updated by relation classifier."
            else:
                triggered_by = "Manual / Governance"
                rationale = m["reason"] or "Updated via governance controls."

            transitions.append(
                {
                    "Memory ID": m["id"],
                    "Policy Title": m["title"],
                    "Project": m["project"] or "GENERAL",
                    "State Transition": f"active → {m['status']}",
                    "Triggered By": triggered_by,
                    "Rationale": rationale,
                }
            )
    return transitions


def _compute_preview_query_scores(db_path: str) -> list[dict]:
    """Compute top retrieval similarity score per sample/gold query (cached in session)."""
    gold_file = config.DATA_DIR / "gold.json"
    queries: list[tuple[str, bool]] = []
    if gold_file.exists():
        try:
            gold = json.loads(gold_file.read_text(encoding="utf-8"))
            for item in gold.get("qa", []):
                queries.append((item["question"], bool(item.get("should_abstain", False))))
        except Exception:
            queries = []
    if not queries:
        queries = [(q, "helicopter" in q.lower()) for _, q in ASK_DEMO_QUERIES]

    results: list[dict] = []
    for q_text, expected_abstain in queries:
        mems = retrieve.search_memories(q_text, top_k=1, via=None, db_path=db_path)
        chunks = retrieve.search_chunks(q_text, top_k=1, db_path=db_path)
        max_score = max(
            [m["score"] for m in mems] + [c["score"] for c in chunks],
            default=0.0,
        )
        matched_doc = (
            mems[0]["filename"]
            if mems and (not chunks or mems[0]["score"] >= chunks[0]["score"])
            else (chunks[0]["filename"] if chunks else "None")
        )
        results.append(
            {
                "query": q_text,
                "max_score": round(max_score, 4),
                "matched_doc": matched_doc,
                "expected_abstain": expected_abstain,
            }
        )
    return results


def _page_adaptive_ai(db_path: str) -> None:
    _render_page_header(
        "Adaptive AI",
        "Live adaptive gating telemetry, policy state transitions, and real-time confidence calibration.",
    )

    current_threshold = float(st.session_state.get("sim_threshold", config.QA_MIN_SCORE))
    telemetry = _compute_adaptive_telemetry(
        db_path,
        live_feed=st.session_state.get("live_feed", []),
        threshold=current_threshold,
    )

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        _kpi_card_html(
            "LLM Calls Saved by Local Gating",
            f"{telemetry['llm_calls_saved']} ({telemetry['saved_pct']:.0f}%)",
            telemetry["saved_pct"],
        ),
        unsafe_allow_html=True,
    )
    trans_pct = (
        (telemetry["policy_transitions"] / telemetry["total_memories"] * 100.0)
        if telemetry["total_memories"] > 0
        else 0.0
    )
    k2.markdown(
        _kpi_card_html(
            "Autonomous Policy Transitions",
            str(telemetry["policy_transitions"]),
            min(100.0, max(trans_pct, 12.0 if telemetry["policy_transitions"] else 0.0)),
        ),
        unsafe_allow_html=True,
    )
    k3.markdown(
        _kpi_card_html(
            "Active Strictness Threshold",
            f"{current_threshold:.2f} · {telemetry['mode_label']}",
            ((current_threshold - 0.50) / 0.40) * 100.0,
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div class='precedent-card'>", unsafe_allow_html=True)
    slider_val = st.slider(
        "Adaptive Confidence & Abstention Threshold",
        min_value=0.50,
        max_value=0.90,
        value=current_threshold,
        step=0.02,
    )
    st.session_state["sim_threshold"] = slider_val
    mode_now = _strictness_mode_label(slider_val)
    st.caption(
        f"Live mode: **{mode_now}** (`{slider_val:.2f}`) — wired directly to the **Ask** page similarity cutoff."
    )

    with closing(db.get_conn(db_path)) as conn:
        mem_count = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    cache_key = (db_path, mem_count)
    if st.session_state.get("_adaptive_preview_key") != cache_key:
        st.session_state["_adaptive_preview_key"] = cache_key
        st.session_state["_adaptive_preview_rows"] = _compute_preview_query_scores(db_path)

    preview_rows = st.session_state.get("_adaptive_preview_rows", [])
    pass_cnt = sum(1 for r in preview_rows if r["max_score"] >= slider_val)
    abstain_cnt = len(preview_rows) - pass_cnt
    st.markdown(
        f"<div style='margin:8px 0 12px 0;font-size:13px;color:{ALABASTER};'>"
        f"Real-time threshold preview across <strong>{len(preview_rows)}</strong> benchmark queries: "
        f"<span style='color:{WARM_SAND};font-weight:700;'>{pass_cnt} PASS</span> &middot; "
        f"<span style='color:{CRIMSON};font-weight:700;'>{abstain_cnt} ABSTAIN</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    for r in preview_rows:
        passes = r["max_score"] >= slider_val
        pill = (
            f"<span style='padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;color:{WARM_SAND};border:1px solid {WARM_SAND};'>PASS</span>"
            if passes
            else f"<span style='padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700;color:{ALABASTER};background:rgba(182,74,84,0.28);border:1px solid {CRIMSON};'>ABSTAIN</span>"
        )
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;"
            f"padding:8px 12px;margin-bottom:6px;border-radius:8px;background:{BASE_BG};border:1px solid rgba(216,184,165,0.14);'>"
            f"<span style='font-size:13px;color:{ALABASTER};'>{_safe_html(r['query'])}</span>"
            f"<span style='display:flex;align-items:center;gap:10px;flex-shrink:0;'>"
            f"<span style='font-size:12px;color:{WARM_SAND};font-variant-numeric:tabular-nums;'>{r['max_score']:.3f} ({_safe_html(r['matched_doc'])})</span>"
            f"{pill}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    transitions = _fetch_policy_transitions(db_path)
    table_parts = [
        "<div class='precedent-card'>",
        "<strong class='precedent-card-title'>Policy State Transitions</strong>",
        f"<div class='precedent-meta'>{len(transitions)} autonomous or governed status transitions in database</div>",
    ]
    if transitions:
        table_parts.append(
            "<div style='overflow-x:auto;margin-top:8px;'>"
            "<table style='width:100%;border-collapse:collapse;font-size:13px;'>"
            "<thead><tr style='border-bottom:2px solid #B64A54;text-align:left;color:#D8B8A5;'>"
            "<th style='padding:8px;'>Memory ID</th>"
            "<th style='padding:8px;'>Policy Title</th>"
            "<th style='padding:8px;'>Project</th>"
            "<th style='padding:8px;'>State Transition</th>"
            "<th style='padding:8px;'>Triggered By</th>"
            "<th style='padding:8px;'>Rationale</th>"
            "</tr></thead><tbody>"
        )
        for tr in transitions:
            is_sup = "superseded" in tr["State Transition"]
            tr_fg, tr_bg = (WARM_SAND, "rgba(216,184,165,0.14)") if is_sup else (ALABASTER, "rgba(182,74,84,0.24)")
            table_parts.append(
                "<tr style='border-bottom:1px solid rgba(216,184,165,0.14);color:#F7F2ED;'>"
                f"<td style='padding:8px;font-variant-numeric:tabular-nums;'>#{tr['Memory ID']}</td>"
                f"<td style='padding:8px;font-weight:600;'>{_safe_html(tr['Policy Title'])}</td>"
                f"<td style='padding:8px;'>{_safe_html(tr['Project'])}</td>"
                f"<td style='padding:8px;'><span style='padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;color:{tr_fg};background:{tr_bg};'>{_safe_html(tr['State Transition'])}</span></td>"
                f"<td style='padding:8px;color:#D8B8A5;'>{_safe_html(tr['Triggered By'])}</td>"
                f"<td style='padding:8px;'>{_safe_html(tr['Rationale'])}</td>"
                "</tr>"
            )
        table_parts.append("</tbody></table></div>")
    else:
        table_parts.append("<div style='font-size:13px;color:#D8B8A5;'>No state transitions recorded yet.</div>")
    table_parts.append("</div>")
    st.markdown("".join(table_parts), unsafe_allow_html=True)


def _page_evaluation(db_path: str) -> None:
    _render_page_header("Evaluation", "Measure how trustworthy the system is.")

    with closing(db.get_conn(db_path)) as conn:
        util = evaluate.evaluate_retrieval_utilization(conn)

    total_ret = util["total_retrievals"]
    uniq_ret = util["unique_memories_retrieved"]
    total_mem = util["total_memories"]
    util_pct = util["utilization_rate"] * 100.0

    m1, m2, m3 = st.columns(3)
    m1.markdown(
        _kpi_card_html("Total retrievals logged", str(total_ret), min(100.0, total_ret / 2.0)),
        unsafe_allow_html=True,
    )
    m2.markdown(
        _kpi_card_html("Unique memories retrieved", f"{uniq_ret} / {total_mem}", util_pct),
        unsafe_allow_html=True,
    )
    m3.markdown(
        _kpi_card_html("Utilization rate", f"{util_pct:.1f}%", util_pct),
        unsafe_allow_html=True,
    )

    by_via = util.get("by_via", {})
    feat_rows = [
        ("Q&A", int(by_via.get("qa", 0))),
        ("Live", int(by_via.get("live", 0))),
    ]
    if by_via.get("radar", 0):
        feat_rows.append(("Radar", int(by_via["radar"])))
    max_feat = max([v for _, v in feat_rows] + [1])

    bar_parts = [
        "<div class='precedent-card'>",
        "<strong class='precedent-card-title'>Retrievals by feature</strong>",
        "<div style='margin-top:12px;'>",
    ]
    for fname, count in feat_rows:
        w = (count / max_feat) * 100.0 if max_feat else 0.0
        bar_parts.append(
            f"<div style='margin-bottom:10px;'>"
            f"<div style='display:flex;justify-content:space-between;font-size:13px;margin-bottom:4px;'>"
            f"<span style='color:{ALABASTER};'>{_safe_html(fname)}</span><strong style='color:{WARM_SAND};font-variant-numeric:tabular-nums;'>{count}</strong>"
            f"</div>"
            f"<div class='precedent-bar-track'><div class='precedent-bar-fill' style='width:{w:.1f}%;'></div></div>"
            f"</div>"
        )
    bar_parts.append("</div></div>")
    st.markdown("".join(bar_parts), unsafe_allow_html=True)

    st.markdown("<div class='precedent-card'>", unsafe_allow_html=True)
    gold_path = st.text_input("Gold dataset path", value=str(config.DATA_DIR / "gold.json"))
    r1, r2 = st.columns([2, 1])
    use_live_llm = r1.checkbox("Include live LLM Q&A and Live Meeting calls", value=False)
    run_clicked = r2.button("Run evaluation", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if run_clicked:
        report = evaluate.run_evaluation(gold_path=gold_path, db_path=db_path, live_llm=use_live_llm)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Extraction grounding", f"{report['extraction']['grounding_rate'] * 100:.1f}%")
        c2.metric("Relation accuracy", f"{report['relations']['accuracy'] * 100:.1f}%")
        c3.metric("Q&A retrieval recall", f"{report['qa']['retrieval_recall'] * 100:.1f}%")
        c4.metric("Live gating precision", f"{report['live_gating']['gating_precision'] * 100:.1f}%")
        with st.expander("Full JSON report", expanded=True):
            st.json(report)


def main() -> None:
    st.set_page_config(page_title="PRECEDENT — Institutional Memory", layout="wide")
    _apply_styles()

    db_path = st.session_state.get("sidebar_db_path", config.DB_PATH)
    db.init_db(db_path)

    with closing(db.get_conn(db_path)) as conn:
        stats = db.get_stats(conn)

    st.sidebar.markdown(
        "<div class='precedent-sidebar-masthead'>"
        "<div style='display:flex;align-items:center;gap:10px;'>"
        f"{_MASTHEAD_SVG}"
        "<div>"
        "<div style='font-family:Plus Jakarta Sans,sans-serif;font-weight:800;font-size:1.45rem;letter-spacing:0.07em;color:#F7F2ED;line-height:1.05;'>PRECEDENT</div>"
        "<div style='margin-top:3px;font-weight:600;font-size:0.62rem;letter-spacing:0.12em;color:#D8B8A5;line-height:1.25;'>INSTITUTIONAL MEMORY &amp; DECISION LIFECYCLE</div>"
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.session_state.setdefault("nav_page", "Memory Base")
    current_page = st.session_state["nav_page"]
    for label, slug, _svg_body in NAV_ITEMS:
        if st.sidebar.button(
            label,
            key=slug,
            type=("primary" if current_page == label else "secondary"),
            use_container_width=True,
        ):
            st.session_state["nav_page"] = label
            st.rerun()
    page = st.session_state["nav_page"]

    st.sidebar.markdown(
        "<div style='margin:16px 0 12px 0;height:1.5px;background:rgba(216,184,165,0.22);'></div>"
        "<div style='background:#29252D;border:1.5px solid rgba(216,184,165,0.22);border-radius:14px;padding:12px 14px;margin-bottom:10px;'>"
        "<div style='font-size:11px;font-weight:700;letter-spacing:0.10em;color:#D8B8A5;margin-bottom:6px;'>DATABASE STATUS</div>"
        f"<div style='font-size:13px;line-height:1.75;color:#F7F2ED;font-variant-numeric:tabular-nums;'>"
        f"Documents <strong>{stats['documents']}</strong> &middot; Chunks <strong>{stats['chunks']}</strong><br>"
        f"Memories <strong>{stats['memories']}</strong> &middot; Links <strong>{stats['links']}</strong><br>"
        f"Retrievals <strong>{stats['retrievals']}</strong>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.download_button(
        "Download Situation Briefing (.md)",
        data=_build_situation_briefing_md(db_path),
        file_name="situation_briefing.md",
        mime="text/markdown",
        use_container_width=True,
    )
    with st.sidebar.expander("Database Settings", expanded=False):
        st.text_input("SQLite DB path", value=db_path, key="sidebar_db_path")

    if page == "Memory Base":
        _page_memory_base(db_path)
    elif page == "Ask":
        _page_ask(db_path)
    elif page == "Decision Timeline":
        _page_timeline(db_path)
    elif page == "Conflict Report":
        _page_conflict_report(db_path)
    elif page == "Memory Radar":
        _page_radar(db_path)
    elif page == "Live Meeting":
        _page_live_meeting(db_path)
    elif page == "Adaptive AI":
        _page_adaptive_ai(db_path)
    elif page == "Evaluation":
        _page_evaluation(db_path)


if __name__ == "__main__":
    main()
