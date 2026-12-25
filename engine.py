#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAG engine — GitHub / Streamlit edition.

Adapted from the workshop notebook "1430_hands-on-part-1_EN.ipynb"
(AI for Official Statistics — hands-on lab, part 1). This module is the
framework-agnostic retrieval engine (toolbox T1-T6: extraction, chunking,
hybrid search, reranking, guardrails, generation) consumed by the Streamlit
front-end in app.py. It has no UI dependency of its own.

Configuration lives in environment variables — the Streamlit app copies
st.secrets into the environment before importing this module, so on Streamlit
Community Cloud everything is set in the app's "Settings → Secrets" box
(see README.md for the full table):
  RAG_DOCUMENTS   comma-separated sources: URLs, folders, file paths, "example"
  DOCUMENT_LANGUAGE / CHUNK_STRATEGY / RERANKING / TOP_K / MAX_CHARS / ...
  GROQ_API_KEY (secret) / GROQ_MODEL · ANTHROPIC_API_KEY · OPENAI_API_KEY
  WEB_PASSWORD (secret) / WEB_USERNAME — password gate for the web app
  USE_EMBEDDINGS / INSTALL_EMBEDDINGS — neural search (see below)

Neural embeddings activate automatically when `sentence-transformers` is
installed; otherwise the engine falls back to offline LSA (TF-IDF + SVD),
which is fast and fits the ~800 MB RAM of the Streamlit Cloud free tier.
Runtime pip installs are disabled by default (INSTALL_EMBEDDINGS=0) so the
app never downloads a multi-gigabyte PyTorch wheel behind your back — install
sentence-transformers explicitly when you want it.

Self-test (offline, no UI):
  python engine.py --selftest
  RAG_DOCUMENTS=example USE_EMBEDDINGS=0 python engine.py --selftest   # fast, fully offline
  RAG_SELFTEST=1 python engine.py                                      # equivalent
"""


import io, os, re, sys, json, time, base64, shutil, hashlib, tempfile, threading
import contextlib, importlib.util, inspect, unicodedata, subprocess
import urllib.request, urllib.error
import html as _html
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# 0 · Environment and settings (everything is overridable from environment
# variables or Streamlit secrets — see README.md)
# ─────────────────────────────────────────────────────────────────────────────
ON_SPACE = bool(os.environ.get("SPACE_ID") or os.environ.get("SPACE_HOST"))  # false on GitHub / Streamlit Cloud

def _env_flag(name, default):
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else raw.strip().lower() in ("1", "true", "yes", "on")

def _env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default

def _env_list(name, default):
    raw = os.environ.get(name)
    if not raw:
        return list(default)
    return [s.strip() for s in re.split(r"[;,]", raw) if s.strip()]

# Writable data: /data when Persistent storage is attached, /tmp otherwise.
if ON_SPACE and Path("/data").exists() and os.access("/data", os.W_OK):
    DATA_DIR = Path("/data")
else:
    DATA_DIR = Path(tempfile.gettempdir()) / ("rag_space" if ON_SPACE else "rag_local")
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = DATA_DIR / "cache";   CACHE_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = DATA_DIR / "outputs"; OUTPUT_DIR.mkdir(exist_ok=True)
PDF_DIR = DATA_DIR / "pdf";       PDF_DIR.mkdir(exist_ok=True)

DEFAULT_DOCUMENTS = ["example",
                     "https://ess.gov.et/wp-content/uploads/2026/12/1.inflation-report-nov-efy-2019-final.pdf"]
DOCUMENTS = _env_list("RAG_DOCUMENTS", DEFAULT_DOCUMENTS)
DOCUMENT_LANGUAGE = os.environ.get("DOCUMENT_LANGUAGE", "en").strip().lower() or "en"
USE_OCR = _env_flag("USE_OCR", False)
OCR_LANGUAGE = os.environ.get("OCR_LANGUAGE", "eng")
REMOVE_HEADERS = _env_flag("REMOVE_HEADERS", True)
EXTRACT_TABLES = _env_flag("EXTRACT_TABLES", True)
DROP_TABLE_OF_CONTENTS = _env_flag("DROP_TABLE_OF_CONTENTS", True)
MAX_PAGES_PER_DOCUMENT = _env_int("MAX_PAGES_PER_DOCUMENT", 0)
USE_CACHE = _env_flag("USE_CACHE", True)

PROVIDER = os.environ.get("PROVIDER", "groq").strip().lower()     # "auto", "groq", "anthropic", "openai", "ollama", "none"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
MODEL_FOLLOW_UP = _env_flag("MODEL_FOLLOW_UP", True)

CHUNK_STRATEGY = os.environ.get("CHUNK_STRATEGY", "smart").strip().lower()
RERANKING = os.environ.get("RERANKING", "smart").strip().lower()   # "smart" is free; "cross-encoder" is the most accurate
CROSS_ENCODER_MODEL = os.environ.get("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
WINDOW_SENTENCES = _env_int("WINDOW_SENTENCES", 3)
WINDOW_STRIDE = _env_int("WINDOW_STRIDE", 2)
MAX_CHARS = _env_int("MAX_CHARS", 700)
MIN_CHARS = _env_int("MIN_CHARS", 280)
OVERLAP_SENTENCES = _env_int("OVERLAP_SENTENCES", 1)
NEIGHBOUR_CONTEXT = _env_flag("NEIGHBOUR_CONTEXT", True)
CONTEXT_CHARS = _env_int("CONTEXT_CHARS", 1800)
TOP_K = _env_int("TOP_K", 4)
USE_EMBEDDINGS = _env_flag("USE_EMBEDDINGS", True)
# No runtime pip install by default: on Streamlit Community Cloud a hidden
# download of PyTorch (~2.5 GB) would break the build. Install
# sentence-transformers explicitly (see requirements.txt) to enable embeddings.
INSTALL_EMBEDDINGS = _env_flag("INSTALL_EMBEDDINGS", False)
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
_manual_threshold = os.environ.get("MANUAL_THRESHOLD", "").strip()
MANUAL_THRESHOLD = float(_manual_threshold) if _manual_threshold else None

WEB_USERNAME = os.environ.get("WEB_USERNAME", "workshop")
WEB_PASSWORD = os.environ.get("WEB_PASSWORD", "")   # Space secret; empty = no password

LANG = DOCUMENT_LANGUAGE if DOCUMENT_LANGUAGE in ("en", "fr") else "en"

def ensure_package(module, package):
    try:
        importlib.import_module(module)
    except ImportError:
        print(f"Installing {package}…", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=False)

import pymupdf
import numpy as np
import pandas as pd

# ── Presentation palette (used by the sources panel) ─────────────────────────
C = dict(green="#00A86A", dark_green="#00704A", forest="#00553A", gold="#F5C242",
         ochre="#D49A00", teal="#0E7C86", terra="#C4621D", brick="#B83B2E",
         ink="#231F20", slate="#5E6964", mist="#F4F7F5", mint="#E8F5EF",
         sage="#D5DED9", grey="#A9B5B0")
_CSS = f"""<style>
.rg {{font-family:'Segoe UI',Calibri,system-ui,sans-serif;color:{C['ink']};}}
.rg-title {{font-weight:700;font-size:15px;margin:6px 0;color:{C['ink']};}}
.rg-note {{font-size:12.5px;color:{C['slate']};font-style:italic;margin:6px 0 2px 0;}}
.rg-card {{background:#fff;border:1px solid {C['sage']};border-radius:12px;padding:14px 18px;margin:10px 0;color:{C['ink']};}}
.rg-pill {{display:inline-block;border-radius:12px;padding:2px 10px;font-size:11.5px;font-weight:700;margin:0 6px 3px 0;}}
.rg-src {{font-size:12.5px;color:{C['slate']};border-top:1px dashed {C['sage']};padding-top:6px;margin-top:6px;}}
</style>"""

def pill(text, color):
    return (f'<span class="rg-pill" style="background:{color}22;color:{color};'
            f'border:1px solid {color};">{_html.escape(str(text))}</span>')

def callout_text(text):
    print(f"[app] {re.sub('<[^>]+>', '', text)}", flush=True)

# ═════════════════════════════════════════════════════════════════════════════
# T1 · Example reports and page thumbnails (from the notebook, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
_REPORT_HTML = """
<h1>Annual Labour Market Report 2025</h1>
<p class="warn">FICTITIOUS DATA — training document. None of the figures in this report are real.</p>
<h2>1. Foreword</h2>
<p>This report presents the main results of the Continuous Labour Force Survey (CLFS) conducted in 2025 by the National Statistics Institute. It covers the population aged 15 and over living in ordinary households. Quarterly estimates are seasonally adjusted.</p>
<h2>2. Key findings</h2>
<ul>
<li>The average annual unemployment rate stands at 7.9% in 2025, compared with 8.4% in 2024.</li>
<li>The activity rate reaches 61.2% on an annual average.</li>
<li>The share of informal employment in total employment is estimated at 71.5%.</li>
<li>Youth unemployment (people aged 15 to 24) remains high, at 17.6%.</li>
</ul>
<h2>3. Working-age population</h2>
<p>In 2025, the working-age population numbers 11.2 million people. Women account for 50.8% of it. The labour force is estimated at 6.85 million people, of whom 6.31 million are employed and 0.54 million are unemployed.</p>
<p>The working-age population grows by 2.7% per year, faster than employment, which keeps continuous pressure on the labour market.</p>
<h2>4. Activity and employment</h2>
<p>Table 1 shows the quarterly trend of the main indicators. The employment rate rises by 0.9 points between the first and the fourth quarter.</p>
<p><b>Table 1 — Quarterly labour market indicators in 2025 (%)</b></p>
<table>
<tr><th>Indicator</th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>
<tr><td>Activity rate</td><td>60.9</td><td>61.5</td><td>61.1</td><td>61.3</td></tr>
<tr><td>Employment rate</td><td>55.8</td><td>56.7</td><td>56.4</td><td>56.7</td></tr>
<tr><td>Unemployment rate</td><td>8.3</td><td>7.8</td><td>7.7</td><td>7.6</td></tr>
<tr><td>Time-related underemployment</td><td>12.9</td><td>12.4</td><td>12.2</td><td>12.0</td></tr>
</table>
<p>Source: National Statistics Institute, CLFS 2025 (fictitious data).</p>
<h2>5. Unemployment</h2>
<p>Unemployment affects women (9.3%) more than men (6.7%). It is higher in urban areas (10.4%) than in rural areas (5.2%). Table 2 details the unemployment rate by region.</p>
<p><b>Table 2 — Unemployment rate by region in 2025 (%)</b></p>
<table>
<tr><th>Region</th><th>Men</th><th>Women</th><th>Total</th></tr>
<tr><td>Coast</td><td>8.1</td><td>11.2</td><td>9.6</td></tr>
<tr><td>Centre</td><td>6.4</td><td>8.9</td><td>7.6</td></tr>
<tr><td>North</td><td>5.9</td><td>8.0</td><td>6.9</td></tr>
<tr><td>South</td><td>6.2</td><td>8.7</td><td>7.4</td></tr>
</table>
<p>The average job search lasts 14 months. One unemployed person in three has been looking for work for more than two years.</p>
<h2>6. Informal employment</h2>
<p>Informal employment covers jobs with neither social protection nor a written contract. Its share reaches 71.5% of total employment, and 88.3% in agriculture. The average monthly income of an informal worker is 42% lower than that of a formal-sector employee.</p>
<h2>7. Methodology</h2>
<p>The survey is based on a two-stage random sample. Six hundred enumeration areas are selected with probability proportional to size, then twenty dwellings are drawn in each area, giving 12,000 dwellings per quarter.</p>
<p>The response rate is 91%. Unit non-response is corrected by reweighting within homogeneous groups defined by region and area of residence. Concepts follow the recommendations of the 19th International Conference of Labour Statisticians.</p>
<h2>8. Release and confidentiality</h2>
<p>Quarterly results are published 45 days after the end of the reference quarter. Anonymised microdata files are available to researchers in the secure data access centre of the Institute, after signing a confidentiality undertaking.</p>
<h2>9. Glossary</h2>
<p><b>Unemployed person</b>: a person aged 15 or over, without work, available for work and actively seeking work during the past four weeks.</p>
<p><b>Activity rate</b>: ratio of the labour force to the working-age population.</p>
<p><b>Time-related underemployment</b>: situation of employed persons who wish to work more hours and are available to do so.</p>
"""

_BULLETIN_HTML = """
<h1>Quarterly Employment Bulletin — first quarter 2026</h1>
<p class="warn">FICTITIOUS DATA — training document. None of the figures in this bulletin are real.</p>
<h2>Unemployment</h2>
<p>In the first quarter of 2026, the unemployment rate stands at 7.4% of the labour force, down 0.2 points from the fourth quarter of 2025. It reaches 16.9% among young people aged 15 to 24, 8.8% among women and 6.2% among men.</p>
<h2>Activity and employment</h2>
<p>The activity rate is 61.4% and the employment rate reaches 56.9%. Time-related underemployment affects 11.8% of employed persons.</p>
<h2>Revisions and release</h2>
<p>The fourth-quarter 2025 estimates published in the annual report are confirmed. The series are seasonally adjusted. The next bulletin will be released in mid-August 2026.</p>
"""

_CENSUS_HTML = """
<h1>General Population and Housing Census 2024 — Main results</h1>
<p class="warn">FICTITIOUS DATA — training document. None of the figures in this document are real.</p>
<h2>Headcount</h2>
<p>On 15 March 2024, the census reference date, the resident population of the country stands at 18,452,300 people, compared with 14,208,900 at the 2013 census. The average annual growth rate between the two censuses is estimated at 2.4%.</p>
<h2>Regional distribution</h2>
<p><b>Table 1 — Resident population by region in 2024</b></p>
<table>
<tr><th>Region</th><th>Population</th><th>Share (%)</th><th>Urban share (%)</th></tr>
<tr><td>Coast</td><td>5,112,000</td><td>27.7</td><td>78.4</td></tr>
<tr><td>Centre</td><td>4,870,500</td><td>26.4</td><td>44.1</td></tr>
<tr><td>North</td><td>4,305,800</td><td>23.3</td><td>29.6</td></tr>
<tr><td>South</td><td>4,164,000</td><td>22.6</td><td>31.2</td></tr>
</table>
<p>The share of the population living in urban areas reaches 47.3% nationwide.</p>
<h2>Households</h2>
<p>The census counts 3,618,100 ordinary households. The average household size is 5.1 people, compared with 5.4 in 2013. One household in four is headed by a woman.</p>
"""

_REPORT_CSS = """
body {font-family: sans-serif; font-size: 10.5pt; line-height: 1.45;}
h1 {font-size: 20pt; color: #00553A; margin-bottom: 4pt;}
h2 {font-size: 14pt; color: #00704A; margin-top: 14pt; margin-bottom: 4pt;}
p.warn {color: #B83B2E; font-weight: bold;}
table {border-collapse: collapse; margin: 6pt 0;}
th {background-color: #E8F5EF; border: 0.5pt solid #5E6964; padding: 3pt 6pt;}
td {border: 0.5pt solid #5E6964; padding: 3pt 6pt;}
"""

def _render_pdf(html, path, title, running_header, annex=None):
    story = pymupdf.Story(html=html, user_css=_REPORT_CSS)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page_size = pymupdf.paper_rect("a5")
    more = True
    while more:
        device = writer.begin_page(page_size)
        more, _ = story.place(page_size + (42, 60, -42, -54))
        story.draw(device)
        writer.end_page()
    writer.close()
    doc = pymupdf.open("pdf", buffer.getvalue())
    for n, page in enumerate(doc, 1):
        page.insert_text((42, 34), running_header, fontsize=7.5, color=(0.37, 0.41, 0.39))
        page.draw_line((42, 40), (page.rect.width - 42, 40), color=(0, 0.66, 0.42), width=0.8)
        page.insert_text((page.rect.width - 70, page.rect.height - 28), f"Page {n}", fontsize=7.5,
                         color=(0.37, 0.41, 0.39))
    if annex:                                          # scanned annex: an image, no text layer
        draft = pymupdf.open()
        sheet = draft.new_page(width=page_size.width, height=page_size.height)
        sheet.insert_textbox(sheet.rect + (42, 60, -42, -60), annex, fontsize=11)
        scan = doc.new_page(width=page_size.width, height=page_size.height)
        scan.insert_image(scan.rect, stream=sheet.get_pixmap(dpi=150, colorspace=pymupdf.csGRAY).tobytes("png"))
    doc.set_metadata({"title": title, "author": "National Statistics Institute (fictitious)"})
    doc.subset_fonts()
    doc.save(str(path), garbage=3, deflate=True)
    return Path(path)

def create_example_documents(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return [
        _render_pdf(_REPORT_HTML, folder / "labour_market_report_2025_fictitious.pdf",
                    "Annual Labour Market Report 2025 (fictitious)",
                    "National Statistics Institute · Annual Report 2025 (fictitious)",
                    "Annex - Internal memo (scanned document)\n\nThe next general population census is "
                    "scheduled for November 2027. The provisional budget for the operation amounts to "
                    "38 million currency units."),
        _render_pdf(_BULLETIN_HTML, folder / "employment_bulletin_Q1_2026_fictitious.pdf",
                    "Quarterly Employment Bulletin Q1 2026 (fictitious)",
                    "National Statistics Institute · Employment Bulletin (fictitious)"),
        _render_pdf(_CENSUS_HTML, folder / "census_2024_fictitious.pdf",
                    "Population Census 2024 (fictitious)",
                    "National Statistics Institute · Census 2024 (fictitious)"),
    ]

def render_page(data, number, boxes=(), dpi=60):
    """PNG (base64) of page `number` (1-based), with highlighted boxes."""
    doc = pymupdf.open("pdf", data)
    page = doc[number - 1]
    for box in boxes:
        page.draw_rect(pymupdf.Rect(box), color=(0.96, 0.76, 0.26), fill=(0.96, 0.76, 0.26),
                       fill_opacity=0.33, width=1.2)
    return base64.b64encode(page.get_pixmap(dpi=dpi).tobytes("png")).decode()

def thumbnail_html(data, number, boxes=(), dpi=60, width=150, caption=None):
    img = render_page(data, number, boxes, dpi)
    text = caption if caption is not None else f"page {number}"
    return (f'<div style="display:inline-block;margin:4px 8px 4px 0;vertical-align:top;text-align:center;">'
            f'<img src="data:image/png;base64,{img}" style="width:{width}px;border:1px solid #D5DED9;'
            f'border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.12);">'
            f'<div style="font-size:11px;color:#5E6964;max-width:{width}px;">{text}</div></div>')

# ═════════════════════════════════════════════════════════════════════════════
# T2 · Diagnosis and structured extraction (from the notebook, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
def diagnose(doc):
    rows = []
    for page in doc:
        chars = len(page.get_text().strip())
        images = len(page.get_images(full=True))
        status = "text" if chars >= 50 else ("scanned" if images else "empty")
        rows.append({"Page": page.number + 1, "Characters": chars, "Images": images, "Status": status})
    return pd.DataFrame(rows)

@dataclass
class Element:
    type: str           # "heading", "paragraph", "table" or "ocr"
    text: str
    page: int
    box: tuple
    level: int = 0
    section: str = ""
    path: str = ""

FOOTNOTE_MARKER = re.compile(r"(?<=[a-z\)\u201d\"])\.(\d{1,3})(?=\s+[A-Z\u201c\"])")

def _nfkc(t):
    return unicodedata.normalize("NFKC", t)

def page_lines(page):
    lines = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            lines.append({"text": _nfkc("".join(s["text"] for s in line["spans"])).strip(),
                          "size": round(max(s["size"] for s in spans), 1),
                          "bold": any((s["flags"] & 16) or "Bold" in s.get("font", "") for s in spans),
                          "box": pymupdf.Rect(line["bbox"]), "block": block["number"]})
    return lines

def _signature(text):
    return re.sub(r"\d+", "#", text.lower()).strip()

def _tables(page):
    if not EXTRACT_TABLES:
        return []
    with contextlib.redirect_stdout(io.StringIO()):
        found = page.find_tables().tables
    result = []
    for t in found:
        rows = [[_nfkc((c or "").replace("\n", " ")).strip() for c in r] for r in t.extract()]
        headers = [_nfkc((c or "").replace("\n", " ")).strip() for c in t.header.names]
        if rows and rows[0] == headers:
            rows = rows[1:]
        if rows and len(headers) >= 2:
            result.append({"box": pymupdf.Rect(t.bbox), "headers": headers, "rows": rows})
    return result

def linearise(table, caption):
    sentences = []
    for row in table["rows"]:
        if not any(row):
            continue
        values = "; ".join(f"{table['headers'][j]}: {row[j]}" for j in range(1, len(row))
                           if j < len(table["headers"]) and row[j])
        sentences.append(f"{row[0]} — {values}.")
    return (f"{caption}\n" if caption else "") + "\n".join(sentences)

def ocr_page(page):
    ensure_package("pytesseract", "pytesseract")
    import pytesseract
    from PIL import Image
    installed = set(pytesseract.get_languages(config=""))
    language = "+".join(l for l in OCR_LANGUAGE.split("+") if l in installed) or "eng"
    if language != OCR_LANGUAGE:
        print(f"OCR language '{OCR_LANGUAGE}' unavailable: using '{language}'.", flush=True)
    pix = page.get_pixmap(dpi=300)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    text = _nfkc(pytesseract.image_to_string(image, lang=language))
    return [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 3]

CAPTION = re.compile(r"^(Table|Figure|Chart|Graph|Tableau|Graphique)\b")
LEADER_LINE = re.compile(r"\.{4,}\s*\d{1,4}\s*$|\u2026{2,}")
PAGE_NUMBER_ONLY = re.compile(r"^(page\s*)?[ivxlcdm\d]{1,6}$", re.I)
NUMBERED_HEADING = re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}[.)]?\s+\S")

def extract_structure(doc):
    last = doc.page_count if not MAX_PAGES_PER_DOCUMENT else min(doc.page_count, MAX_PAGES_PER_DOCUMENT)
    pages = {p.number + 1: page_lines(p) for p in doc if p.number < last}
    with_text = [n for n, l in pages.items() if l]
    repeated = set()
    if REMOVE_HEADERS and len(with_text) >= 2:
        counts = Counter()
        for n in with_text:
            height = doc[n - 1].rect.height
            counts.update({_signature(l["text"]) for l in pages[n]
                           if l["box"].y1 < height * 0.1 or l["box"].y0 > height * 0.9})
        repeated = {s for s, c in counts.items() if c >= max(2, 0.5 * len(with_text))}
    weights = Counter()
    for l in (l for n in with_text for l in pages[n]):
        weights[l["size"]] += len(l["text"])
    body = weights.most_common(1)[0][0] if weights else 10
    heading_sizes = sorted({l["size"] for n in with_text for l in pages[n]
                            if l["size"] >= body * 1.2 and len(l["text"]) <= 120}, reverse=True)
    level_of = {s: i + 1 for i, s in enumerate(heading_sizes)}
    def is_running_line(line, page):
        if _signature(line["text"]) in repeated:
            return True
        height = page.rect.height
        in_margin = line["box"].y1 < height * 0.08 or line["box"].y0 > height * 0.92
        return REMOVE_HEADERS and len(with_text) < 2 and in_margin and line["size"] < body * 0.85 and len(line["text"]) < 90
    elements, removed, dropped_toc = [], 0, 0
    for n in sorted(pages):
        page = doc[n - 1]
        if not pages[n]:
            if USE_OCR and page.get_images():
                for paragraph in ocr_page(page):
                    elements.append(Element("ocr", paragraph, n, tuple(page.rect)))
            continue
        tables = _tables(page)
        pieces, current = [], None
        for l in pages[n]:
            if is_running_line(l, page) or PAGE_NUMBER_ONLY.match(l["text"]):
                removed += 1
                continue
            if DROP_TABLE_OF_CONTENTS and LEADER_LINE.search(l["text"]):
                dropped_toc += 1
                continue
            if any(l["box"].intersects(t["box"]) for t in tables):
                continue
            numbered = (NUMBERED_HEADING.match(l["text"]) and len(l["text"]) <= 90
                        and l["size"] >= body * 0.98 and l["bold"])
            if l["size"] in level_of or numbered:
                if current: pieces.append(current); current = None
                if pieces and pieces[-1][1].type == "heading" and pieces[-1][2] == l["block"]:
                    heading = pieces[-1][1]
                    heading.text += " " + l["text"]
                    heading.box = tuple(pymupdf.Rect(heading.box) | l["box"])
                else:
                    pieces.append((l["box"].y0, Element("heading", l["text"], n, tuple(l["box"]),
                                                        level_of.get(l["size"], len(heading_sizes) + 1)), l["block"]))
                continue
            if current and current[2] == l["block"]:
                el = current[1]
                if el.text.endswith("-") and l["text"][:1].islower():
                    el.text = el.text[:-1] + l["text"]
                else:
                    el.text += " " + l["text"]
                el.box = tuple(pymupdf.Rect(el.box) | l["box"])
            else:
                if current: pieces.append(current)
                current = (l["box"].y0, Element("paragraph", l["text"], n, tuple(l["box"])), l["block"])
        if current: pieces.append(current)
        for t in tables:
            pieces.append((t["box"].y0, Element("table", "", n, tuple(t["box"])), None, t))
        pieces.sort(key=lambda p: p[0])
        for p in pieces:
            el = p[1]
            if el.type == "table":
                previous = elements[-1] if elements else None
                table = p[3]
                if (previous is not None and previous.type == "table" and previous.page == n - 1
                        and len(previous.table["headers"]) == len(table["headers"])):
                    previous.table["rows"] += [table["headers"]] + table["rows"]
                    previous.text = linearise(previous.table, previous.caption)
                    previous.extra.append((n, tuple(table["box"])))
                    continue
                caption = ""
                if previous and previous.type == "paragraph" and CAPTION.match(previous.text):
                    caption = previous.text
                    elements.pop()
                el.text = linearise(table, caption)
                el.table, el.caption, el.extra = table, caption, []
            elements.append(el)
    section, stack = "", {}
    for i, el in enumerate(elements):
        if el.type == "heading":
            document_title = i == 0 and el.level == 1 and len(heading_sizes) > 1
            section = "" if document_title else el.text
            if not document_title:
                stack = {lvl: t for lvl, t in stack.items() if lvl < el.level}
                stack[el.level] = el.text
        else:
            el.text = FOOTNOTE_MARKER.sub(". ", el.text)
        el.section = section if el.type != "ocr" else f"Page {el.page} (OCR text)"
        el.path = " › ".join(stack[lvl] for lvl in sorted(stack)) or el.section
    return elements, {"headers removed": removed, "contents lines dropped": dropped_toc,
                      "body size": body, "heading sizes": heading_sizes, "pages read": len(pages)}

# ═════════════════════════════════════════════════════════════════════════════
# T3 · Splitting into passages (from the notebook, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Passage:
    id: int
    doc_id: int
    doc: str
    section: str
    text: str
    index_text: str
    boxes: list
    kind: str = "text"

    @property
    def pages(self):
        return sorted({p for p, _ in self.boxes})

    path: str = ""
    parent_id: int = -1

    @property
    def pages_label(self):
        pages = self.pages
        return f"p. {pages[0]}" if len(pages) == 1 else f"pp. {pages[0]}–{pages[-1]}"

    @property
    def citation(self):
        return f"{self.doc} · {self.section or 'start of document'} · {self.pages_label}"

def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ý0-9«•–-])", text) if s.strip()]

def split_passages(document, start=0, max_chars=1000, overlap=2, min_chars=280):
    passages = []
    def add(section, units, kind="text"):
        text = ("\n" if kind == "table" else " ").join(u[0] for u in units)
        boxes = list(dict.fromkeys((u[1], u[2]) for u in units))
        if len(text.strip()) < 40 or text.strip().lower() in seen:
            return
        seen.add(text.strip().lower())
        breadcrumb = path or section
        if (passages and len(text) < min_chars and passages[-1].kind == kind == "text"
                and passages[-1].section == section and len(passages[-1].text) + len(text) <= max_chars * 1.4):
            previous = passages[-1]
            previous.text += " " + text
            previous.index_text += " " + text
            previous.boxes += [b for b in boxes if b not in previous.boxes]
            return
        header = f"{document.title} — {breadcrumb}" if breadcrumb else document.title
        passages.append(Passage(start + len(passages), document.id, document.short, section, text,
                                f"{header}. {text}", boxes, kind, breadcrumb))
    seen = set()
    buffer, section, path = [], None, ""
    def flush():
        nonlocal buffer
        i = 0
        while i < len(buffer):
            batch, length, j = [], 0, i
            while j < len(buffer) and (not batch or length + len(buffer[j][0]) <= max_chars):
                batch.append(buffer[j]); length += len(buffer[j][0]) + 1; j += 1
            add(section, batch)
            if j >= len(buffer):
                break
            i = max(j - overlap, i + 1)
        buffer = []
    for el in document.elements:
        if el.type == "heading":
            continue
        if el.section != section:
            flush()
            section, path = el.section, el.path
        if el.type == "table":
            flush()
            lines = el.text.split("\n")
            batch = []
            for line in lines:
                if batch and sum(len(x) for x in batch) + len(line) > max_chars:
                    add(section, [(x, el.page, el.box) for x in ([lines[0]] if batch[0] != lines[0] else []) + batch], "table")
                    batch = []
                batch.append(line)
            if batch:
                add(section, [(x, el.page, el.box) for x in ([lines[0]] if batch[0] != lines[0] else []) + batch], "table")
            for p in passages:
                if p.kind == "table" and p.boxes and p.boxes[0] == (el.page, el.box):
                    p.boxes += [b for b in getattr(el, "extra", []) if b not in p.boxes]
            continue
        buffer += [(s, el.page, el.box) for s in _sentences(el.text)]
    flush()
    return passages

CHUNKING_LEVELS = {
    "fixed":     ("1 · Fixed blocks", ""),
    "sentences": ("2 · Sentence windows", ""),
    "sections":  ("3 · Structural passages", ""),
    "hybrid":    ("4 · Two granularities", ""),
    "smart":     ("5 · Two granularities, tables and context", ""),
}

def _document_pieces(document):
    return [(el.text, el.page, el.box) for el in document.elements if el.text.strip()]

def make_passages(document, start=0):
    if CHUNK_STRATEGY not in ("fixed", "sentences"):
        return split_passages(document, start, MAX_CHARS, OVERLAP_SENTENCES, MIN_CHARS)
    passages, pieces = [], _document_pieces(document)
    def add(text, boxes):
        text = " ".join(text.split())
        if len(text) < 40:
            return
        passages.append(Passage(start + len(passages), document.id, document.short, "", text,
                                f"{document.title}. {text}", list(dict.fromkeys(boxes)), "text", ""))
    if CHUNK_STRATEGY == "fixed":
        overlap, buffer, boxes = int(MAX_CHARS * 0.12), "", []
        for text, page, box in pieces:
            boxes.append((page, box))
            for word in text.split():
                if len(buffer) + len(word) + 1 > MAX_CHARS:
                    add(buffer, boxes)
                    buffer, boxes = buffer[-overlap:], boxes[-2:]
                buffer += " " + word
        add(buffer, boxes)
    else:
        units = [(s, page, box) for text, page, box in pieces for s in (_sentences(text) or [text])]
        for i in range(0, max(1, len(units) - WINDOW_SENTENCES + 1), WINDOW_STRIDE):
            window = units[i:i + WINDOW_SENTENCES]
            add(" ".join(u[0] for u in window), [(u[1], u[2]) for u in window])
    return passages

def build_search_units(passages, strategy=None, size=None, stride=None):
    strategy = strategy or CHUNK_STRATEGY
    size, stride = size or WINDOW_SENTENCES, stride or WINDOW_STRIDE
    for p in passages:
        p.parent_id = p.id
    if strategy not in ("hybrid", "smart"):
        return list(passages)
    units, next_id = list(passages), max((p.id for p in passages), default=-1) + 1
    for p in passages:
        if p.kind == "table":
            if strategy != "smart":
                continue
            lines = p.text.split("\n")
            caption = lines[0] if lines and " — " not in lines[0] else ""
            for line in (lines[1:] if caption else lines):
                if len(line) < 15:
                    continue
                text = f"{caption} {line}".strip()
                units.append(Passage(next_id, p.doc_id, p.doc, p.section, text,
                                     f"{p.path or p.section}. {text}", p.boxes, "table", p.path, p.id))
                next_id += 1
            continue
        sentences = _sentences(p.text) or [p.text]
        for i in range(0, max(1, len(sentences) - size + 1), stride):
            text = " ".join(sentences[i:i + size])
            if len(text) < 60:
                continue
            units.append(Passage(next_id, p.doc_id, p.doc, p.section, text,
                                 f"{p.path or p.section}. {text}", p.boxes, p.kind, p.path, p.id))
            next_id += 1
    return units

# ═════════════════════════════════════════════════════════════════════════════
# T4 · Search: normalisation, glossary, BM25, semantic search, fusion, rerank
# ═════════════════════════════════════════════════════════════════════════════
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

STOPWORDS = set("""a an the and or of in on at to for from by with is are was were be been being what which who
whom whose when where why how does do did can could will would shall should may might it its this that these those
there their they them his her he she we you i as than then so such not no nor about into over under also any all
each per much many get give tell me please document documents report reports say says said information show between stand stands standing acronym abbreviation abbreviations initials mean means called number numbers proposed propose proposes presented described mentioned according
le la les l un une des de du d et en au aux est sont ete ce cet cette ces qui que quoi quel quelle quels quelles
comment combien quand ou il elle se sa son ses leur leurs ne pas plus par pour sur dans avec y t n s qu etait
sera peut peuvent fait faire lors entre apres avant tout toute tous toutes ainsi dont tres rapport dit indique selon
informations donne donnent parle concernant sujet ils elles eux lui chez aussi meme""".split())

SUFFIXES = {
    "en": sorted(["ational", "ations", "ation", "ments", "ment", "ness", "ings", "ing", "ities", "ity", "ies",
                  "ied", "ers", "er", "ed", "es", "ly", "al", "s", "e"], key=len, reverse=True),
    "fr": sorted(["ements", "ement", "ations", "ation", "itions", "ition", "ances", "ance", "ences", "ence",
                  "euses", "euse", "eurs", "eur", "ites", "ite", "iques", "ique", "ives", "ive", "ifs", "if",
                  "elles", "elle", "iels", "iel", "aux", "ants", "ant", "ents", "ent", "ees", "ee", "es", "er",
                  "age", "s", "e", "x"], key=len, reverse=True),
}

GLOSSARIES = {
    "en": {
        "inhabitants": "population resident people", "residents": "population resident",
        "how many people": "population", "people live": "population",
        "jobless": "unemployment unemployed", "out of work": "unemployment unemployed",
        "young people": "youth 15 24", "youth": "young 15 24",
        "woman": "women", "man": "men", "female": "women", "male": "men",
        "city": "urban", "cities": "urban", "towns": "urban", "countryside": "rural", "villages": "rural",
        "proportion": "share rate", "percentage": "share rate",
        "microdata": "anonymised files", "individual data": "microdata anonymised",
        "get access": "available access", "obtain": "available access",
        "released": "release published", "come out": "released published", "published": "released",
        "when": "published released date", "publication": "published released",
        "did not respond": "non-response reweighting", "non-response": "reweighting",
        "first quarter": "q1", "second quarter": "q2", "third quarter": "q3", "fourth quarter": "q4",
        "change": "down up", "changed": "down up", "evolve": "down up", "trend": "down up",
        "informal": "social protection contract", "wage": "income", "salary": "income", "earnings": "income",
        "sample": "dwellings drawn areas", "definition": "glossary", "what is meant by": "glossary",
        "next census": "census scheduled", "household size": "average size household",
        # inflation-domain entries (CPI / statistical bulletins, e.g. ESS monthly reports)
        "headline": "general inflation year-on-year", "overall": "general inflation",
        "consumer prices": "consumer price index inflation", "prices": "price index inflation",
        "price": "price index inflation", "inflation rate": "year-on-year general food non-food",
        "inflation": "year-on-year general food non-food",
        "food prices": "food non-food inflation", "food price": "food non-food inflation",
        "product groups": "food non-food cereals vegetables beverages housing",
        "product group": "food non-food cereals vegetables beverages housing",
        "commodities": "items products food non-food", "goods": "items products",
        "rose": "increased up", "fell": "decreased down", "drivers": "major increased items",
    },
    "fr": {
        "habitants": "population residente personnes", "gens": "population personnes",
        "vivent": "population residente", "combien de personnes": "population",
        "ville": "urbain", "villes": "urbain", "campagne": "rural",
        "sans emploi": "chomage chomeur", "chomeurs": "chomage", "travail": "emploi",
        "jeunes": "15 24 ans", "proportion": "taux part", "pourcentage": "taux part",
        "microdonnees": "fichiers donnees individuelles anonymises",
        "chercheur": "chercheurs", "obtenir": "acceder accessibles acces",
        "sort": "publie publies diffusion paraitra", "sortent": "publie publies diffusion paraitra",
        "sortira": "paraitra publie", "publication": "publies paraitra", "quand": "date publies paraitra",
        "pas repondu": "non reponse repondération", "non-reponse": "repondération",
        "premier trimestre": "t1", "deuxieme trimestre": "t2", "second trimestre": "t2",
        "troisieme trimestre": "t3", "quatrieme trimestre": "t4",
        "evolue": "hausse baisse", "evolution": "hausse baisse", "varie": "hausse baisse",
        "informel": "informelle protection sociale contrat", "salaire": "revenu",
        "echantillon": "logements tirage zones", "definition": "glossaire", "signifie": "glossaire",
        "prochain recensement": "recensement programme", "taille des menages": "taille moyenne menage",
    },
}
GLOSSARY = GLOSSARIES[LANG]

def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")

def stem(word):
    if any(ch.isdigit() for ch in word):
        return word
    for _ in range(2 if LANG == "en" else 1):
        for suffix in SUFFIXES[LANG]:
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[: -len(suffix)]
                break
    return word

def analyse(text):
    t = strip_accents(text.lower())
    if LANG == "en":
        t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
        tokens = re.findall(r"[a-z0-9]+(?:\.\d+)?", t)
    else:
        t = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", t)
        tokens = re.findall(r"[a-z0-9]+(?:,\d+)?", t)
    return [stem(w) for w in tokens if w not in STOPWORDS and len(w) > 1]

import difflib

VOCABULARY_FORMS = {}
TRIGRAM_INDEX = {}

def _trigrams(word):
    padded = f"  {word} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}

def build_vocabulary(passages):
    forms = {}
    for p in passages:
        for word in re.findall(r"[^\W\d_]{3,}", strip_accents(p.text.lower())):
            if word not in STOPWORDS:
                forms.setdefault(stem(word), Counter())[word] += 1
    VOCABULARY_FORMS.clear()
    VOCABULARY_FORMS.update({root: c.most_common(1)[0][0] for root, c in forms.items()})
    TRIGRAM_INDEX.clear()
    for root in VOCABULARY_FORMS:
        for gram in _trigrams(root):
            TRIGRAM_INDEX.setdefault(gram, set()).add(root)

def closest_term(root, minimum=0.86):
    if len(root) < 4 or root in VOCABULARY_FORMS:
        return None
    candidates = Counter()
    for gram in _trigrams(root):
        for other in TRIGRAM_INDEX.get(gram, ()):
            candidates[other] += 1
    best, best_score = None, minimum
    for other, _ in candidates.most_common(40):
        if abs(len(other) - len(root)) > 2:
            continue
        score = difflib.SequenceMatcher(None, root, other).ratio()
        if score > best_score:
            best, best_score = other, score
    return best

def fix_spelling(question):
    corrections = []
    def replace(match):
        word = match.group(0)
        plain = strip_accents(word.lower())
        if plain in STOPWORDS or stem(plain) in VOCABULARY_FORMS:
            return word
        near = closest_term(stem(plain))
        if not near:
            return word
        corrections.append((word, VOCABULARY_FORMS[near]))
        return VOCABULARY_FORMS[near]
    return (re.sub(r"[^\W\d_]{4,}", replace, question) if VOCABULARY_FORMS else question), corrections

ACRONYMS = {}
_ACRONYM_IN_TEXT = re.compile(r"([A-Z][\w’'\-]*(?:\s+[a-z\w’'\-]+){1,5}(?:\s+[A-Z][\w’'\-]*)?)\s*\(([A-Z]{2,6})s?\)")
_ACRONYM_IN_LIST = re.compile(r"(?:^|\n|;|—|\|)\s*([A-Z]{2,6})\s*(?:[—:\-–]|\s{2,})\s*([A-Z][^.;\n|]{4,60})")

def build_acronyms(passages):
    found = {}
    for p in passages:
        for expansion, acronym in _ACRONYM_IN_TEXT.findall(p.text):
            found.setdefault(acronym, Counter())[expansion.strip()] += 1
        for acronym, expansion in _ACRONYM_IN_LIST.findall(p.text):
            found.setdefault(acronym, Counter())[expansion.strip()] += 1
    return {a: counts.most_common(1)[0][0] for a, counts in found.items()
            if counts.most_common(1)[0][1] >= 1 and len(counts.most_common(1)[0][0].split()) >= 2}

def expand_query(question):
    q = " " + re.sub(r"[^a-z0-9-]+", " ", strip_accents(question.lower())) + " "
    added = [(key, terms) for key, terms in GLOSSARY.items() if f" {key} " in q]
    for acronym, expansion in ACRONYMS.items():
        if f" {acronym.lower()} " in q:
            added.append((acronym, expansion))
    return question + " " + " ".join(t for _, t in added), added

def concepts(question):
    _, added = expand_query(question)
    synonyms = {}
    for key, terms in added:
        for word in analyse(key) or [stem(strip_accents(key.split()[-1]))]:
            synonyms.setdefault(word, set()).update(analyse(terms))
    return [(t, {t} | synonyms.get(t, set())) for t in dict.fromkeys(analyse(question))]

class BM25Index:
    def __init__(self, passages, k1=1.5, b=0.75):
        from scipy.sparse import csr_matrix
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [analyse(p.index_text) for p in passages]
        n = len(self.docs)
        self.vocabulary, rows, cols, values = {}, [], [], []
        for i, d in enumerate(self.docs):
            for term, f in Counter(d).items():
                j = self.vocabulary.setdefault(term, len(self.vocabulary))
                rows.append(i); cols.append(j); values.append(f)
        self.matrix = csr_matrix((values, (rows, cols)), shape=(n, max(1, len(self.vocabulary))), dtype=np.float32)
        lengths = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avg_len = max(1e-9, float(lengths.mean()) if n else 1.0)
        self.norm = (self.k1 * (1 - self.b + self.b * lengths / self.avg_len)).astype(np.float32)
        df = np.asarray((self.matrix > 0).sum(axis=0)).ravel()
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        self.idf_vector = idf.astype(np.float32)
        self.idf = {t: float(idf[j]) for t, j in self.vocabulary.items()}
        self.idf_max = max(self.idf.values()) if self.idf else 1.0

    def search(self, question, k=30):
        terms = [t for t in analyse(expand_query(question)[0]) if t in self.vocabulary]
        if not terms:
            return []
        columns = [self.vocabulary[t] for t in dict.fromkeys(terms)]
        frequencies = self.matrix[:, columns].toarray()
        weights = self.idf_vector[columns] * (self.k1 + 1)
        scores = (weights * frequencies / (frequencies + self.norm[:, None])).sum(axis=1)
        order = [i for i in np.argsort(-scores)[:k] if scores[i] > 0]
        return [(self.passages[i], float(scores[i])) for i in order]

class SemanticIndex:
    def __init__(self, passages):
        self.passages, self.mode, self.error = passages, None, None
        texts = [p.index_text for p in passages]
        if USE_EMBEDDINGS:
            try:
                if INSTALL_EMBEDDINGS:
                    ensure_package("sentence_transformers", "sentence-transformers")
                from sentence_transformers import SentenceTransformer
                if EMBEDDING_MODEL not in _EMBEDDING_CACHE:
                    _EMBEDDING_CACHE[EMBEDDING_MODEL] = SentenceTransformer(EMBEDDING_MODEL)
                self.model = _EMBEDDING_CACHE[EMBEDDING_MODEL]
                key = hashlib.sha1((EMBEDDING_MODEL + "|" + "|".join(texts)).encode("utf-8")).hexdigest()[:16]
                cached = CACHE_DIR / f"embeddings_{key}.npy"
                if USE_CACHE and cached.exists():
                    self.matrix = np.load(cached)
                else:
                    self.matrix = self.model.encode(texts, normalize_embeddings=True, batch_size=32,
                                                    show_progress_bar=len(texts) > 200)
                    if USE_CACHE:
                        np.save(cached, self.matrix)
                self.mode, self.name = "embeddings", f"Embeddings · {EMBEDDING_MODEL.split('/')[-1]}"
            except Exception as error:
                self.error = type(error).__name__
                print(f"[app] embeddings unavailable ({self.error}): offline LSA fallback.", flush=True)
        if self.mode is None:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                              strip_accents="unicode", sublinear_tf=True)
            m = self.vectorizer.fit_transform(texts)
            self.svd = TruncatedSVD(n_components=max(1, min(96, m.shape[0] - 1, m.shape[1] - 1)), random_state=0)
            self.normalizer = Normalizer()
            self.matrix = self.normalizer.fit_transform(self.svd.fit_transform(m))
            self.mode, self.name = "lsa", "Approximate semantic search · offline LSA"

    def _encode(self, text):
        if self.mode == "embeddings":
            return self.model.encode([text], normalize_embeddings=True)
        return self.normalizer.transform(self.svd.transform(self.vectorizer.transform([text])))

    def search(self, question, k=30):
        scores = (self.matrix @ self._encode(expand_query(question)[0]).T).ravel()
        order = np.argsort(-scores)[:k]
        return [(self.passages[i], float(scores[i])) for i in order]

_EMBEDDING_CACHE = {}

def rrf_fusion(rankings, k=60, top=12):
    scores, objects = {}, {}
    for ranking in rankings:
        for rank, (p, _) in enumerate(ranking, start=1):
            scores[p.id] = scores.get(p.id, 0.0) + 1.0 / (k + rank)
            objects[p.id] = p
    order = sorted(scores, key=scores.get, reverse=True)[:top]
    return [(objects[i], scores[i]) for i in order]

QUESTION_TYPES = {
    "count": re.compile(r"\b(how many|how much|number of|combien|nombre de)\b", re.I),
    "date": re.compile(r"\b(when|what date|which year|quand|en quelle annee)\b", re.I),
    "list": re.compile(r"\b(list|name the|which \w+ (are|were|have|took)|what are the|quels|quelles)\b", re.I),
    "definition": re.compile(r"\b(what is an?|what are an?|define|definition of|stands? for|what does \w+ mean|"
                             r"signifie|qu'est-ce)\b", re.I),
}
NUMBER_IN_TEXT = re.compile(r"\b\d[\d.,]*\b|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                            r"deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze)\b", re.I)
CROSS_REFERENCE = re.compile(r"\b(figure|table|tableau|graph|chart|annex|annexe|section|page|p\.)\s*\d+", re.I)
ENUMERATION = re.compile(r"(?:,|;|\band\b|\bet\b)[^,;]{2,70}(?:,|;|\band\b|\bet\b)", re.I | re.S)
A_YEAR = re.compile(r"\b(19|20)\d{2}\b")

def question_type(question):
    for name, pattern in QUESTION_TYPES.items():
        if pattern.search(question):
            return name
    return "other"

def carries_a_number(sentence):
    return bool(NUMBER_IN_TEXT.search(CROSS_REFERENCE.sub(" ", sentence)))

RERANKING_LEVELS = {
    "none":          "0 · None",
    "coverage":      "1 · Question coverage",
    "smart":         "2 · Coverage, density and answer type",
    "cross-encoder": "3 · Neural cross-encoder",
}

class Reranker:
    def __init__(self, bm25, mode=None):
        self.bm25 = bm25
        self.mode = mode or RERANKING
        self.cross = None
        if self.mode == "cross-encoder":
            try:
                ensure_package("sentence_transformers", "sentence-transformers")
                from sentence_transformers import CrossEncoder
                self.cross = CrossEncoder(CROSS_ENCODER_MODEL)
            except Exception as error:
                print(f"[app] cross-encoder unavailable ({type(error).__name__}): reranking falls back to smart.",
                      flush=True)
                self.mode = "smart"

    @property
    def name(self):
        return RERANKING_LEVELS[self.mode]

    def answer_type_bonus(self, kind, passage):
        if kind == "count":
            return 1 if carries_a_number(passage.text) else 0
        if kind == "list":
            return 1 if ENUMERATION.search(passage.text) else 0
        if kind == "date":
            return 1 if A_YEAR.search(passage.text) else 0
        return 0

    def weight(self, term):
        return self.bm25.idf.get(term, self.bm25.idf_max * 1.5)

    def coverage(self, question, passage):
        present = set(analyse(passage.index_text))
        items = concepts(question)
        total = sum(self.weight(t) for t, _ in items)
        return sum(self.weight(t) for t, g in items if g & present) / total if total else 0.0

    def rerank(self, question, candidates, density=None, kind="other"):
        scores = [self.coverage(question, p) for p, _ in candidates]
        if self.mode == "none":
            order = range(len(candidates))
        elif self.mode == "coverage":
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        elif self.cross is not None:
            pairs = [(question, " ".join(p.text.split())[:900]) for p, _ in candidates]
            neural = self.cross.predict(pairs, show_progress_bar=False)
            order = sorted(range(len(candidates)), key=lambda i: -float(neural[i]))
        else:
            density = density or {}
            order = sorted(range(len(candidates)),
                           key=lambda i: (-round(scores[i] / 0.02),
                                          -self.answer_type_bonus(kind, candidates[i][0]),
                                          -density.get(candidates[i][0].id, 0.0), i))
        return [(candidates[i][0], scores[i]) for i in order]

def diversify(ranked, k, several_documents):
    cap = max(1, k - 1) if several_documents else k
    chosen, count = [], Counter()
    for p, s in ranked:
        if count[p.doc_id] < cap:
            chosen.append((p, s)); count[p.doc_id] += 1
        if len(chosen) == k:
            return chosen
    for p, s in ranked:
        if (p, s) not in chosen and len(chosen) < k:
            chosen.append((p, s))
    return chosen

# ═════════════════════════════════════════════════════════════════════════════
# T5 · Conversation memory (from the notebook, unchanged)
# ═════════════════════════════════════════════════════════════════════════════
FOLLOW_UP_STARTS = ("and ", "and,", "what about", "how about", "same for", "same question", "same thing",
                    "also ", "for ", "et ", "et,", "pour ", "qu en est il", "qu'en est-il", "meme question",
                    "idem", "aussi ", "meme chose", "et si ")
INTERROGATIVE = re.compile(r"^(what|which|how|who|when|where|why|is |are |does |do |did |can |could |was |were |"
                           r"will |should |quel|quelle|quels|quelles|combien|comment|qui|quand|ou |pourquoi|"
                           r"est-ce|que |qu'|y a-t-il)")
CATEGORIES = {
    "region": r"\b(coast|centre|center|north|south|littoral|nord|sud)\b",
    "sex": r"\b(women|woman|men|man|female|male|femmes?|hommes?)\b",
    "quarter": r"\b(q[1-4]|t[1-4]|(?:first|second|third|fourth) quarter|"
               r"(?:premier|deuxieme|second|troisieme|quatrieme) trimestre)\b",
    "area": r"\b(urban|rural|cities|city|countryside|urbain|villes?|campagnes?)\b",
    "age": r"\b(young people|youth|adults|older people|jeunes|adultes|seniors)\b",
    "year": r"\b((?:19|20)\d{2})\b",
    "indicator": r"\b((?:unemployment|activity|employment) rate|underemployment|informal employment|"
                 r"taux (?:de chomage|d'activite|d'emploi)|sous-emploi|emploi informel)\b",
}

def _aligned(text):
    return "".join((strip_accents(ch) or ch)[:1] for ch in text.lower())

def is_follow_up(question, history):
    if not history:
        return False
    q = _aligned(question).strip()
    if q.startswith(tuple(_aligned(s) for s in FOLLOW_UP_STARTS)):
        return True
    return len(analyse(question)) <= 2 and not INTERROGATIVE.match(q)

PROMPT_FOLLOW_UP = """You rewrite questions. Using the conversation history, rewrite the user's LAST question so
that it can be understood on its own, without the history. Do not answer the question. Return only the
rewritten question, in the same language as the user's question, on a single line."""

def rewrite_follow_up(question, history, use_model=True):
    if not is_follow_up(question, history):
        return question, False, None
    previous = history[-1]["standalone_question"]
    if use_model and LLM.available:
        try:
            turns = "\n".join(f"User: {h['standalone_question']}\nAssistant: {h['answer'][:200]}"
                              for h in history[-3:])
            text = LLM.generate(PROMPT_FOLLOW_UP, f"HISTORY\n{turns}\n\nLAST QUESTION\n{question}",
                                max_tokens=120).strip().strip('"«» ').splitlines()[0]
            if 5 < len(text) < 300:
                return text, True, "model"
        except Exception:
            pass
    result, q_al, replaced = previous, _aligned(question), 0
    for pattern in CATEGORIES.values():
        new = re.search(pattern, q_al)
        if not new:
            continue
        old = re.search(pattern, _aligned(result))
        if old:
            result = result[:old.start()] + question[new.start():new.end()] + result[old.end():]
            replaced += 1
    if not replaced:
        rest = re.sub(r"^\s*(and|what about|how about|same for|also|et|pour|qu'en est-il|aussi)\b[\s,]*", "",
                      question, flags=re.I)
        result = previous.rstrip(" ?") + " — " + rest.rstrip(" ?") + "?"
    return result, True, "rules"

# ═════════════════════════════════════════════════════════════════════════════
# Language model client (Groq / Anthropic / OpenAI / Ollama — secrets are env vars)
# ═════════════════════════════════════════════════════════════════════════════
def _secret(name):
    return os.environ.get(name)

def _post(url, payload, headers, timeout=120):
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))

def _ollama_running():
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except Exception:
        return False

class LLMClient:
    """One interface for Ollama, Groq, Anthropic or OpenAI. Temperature 0, quota-aware."""

    MIN_PAUSE = {"groq": 2.2, "anthropic": 0.5, "openai": 0.5, "ollama": 0.0}

    def __init__(self, choice="auto"):
        self.found = {"ollama": _ollama_running(),
                      "groq": bool(_secret("GROQ_API_KEY")),
                      "anthropic": bool(_secret("ANTHROPIC_API_KEY")),
                      "openai": bool(_secret("OPENAI_API_KEY"))}
        if choice == "none":
            order = []
        elif choice == "auto":
            order = ["ollama", "groq", "anthropic", "openai"]
        else:
            order = [choice] + [p for p in ("ollama", "groq", "anthropic", "openai") if p != choice]
        self.name = next((p for p in order if self.found.get(p)), "none")
        self.model = {"ollama": OLLAMA_MODEL, "groq": GROQ_MODEL, "anthropic": ANTHROPIC_MODEL,
                      "openai": OPENAI_MODEL}.get(self.name, "—")
        self.calls, self.waited, self._last = 0, 0.0, 0.0

    @property
    def available(self):
        return self.name != "none"

    def _call(self, system, message, max_tokens):
        if self.name == "ollama":
            d = _post("http://localhost:11434/api/chat",
                      {"model": self.model, "stream": False, "options": {"temperature": 0},
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": message}]}, {}, timeout=600)
            return d["message"]["content"]
        if self.name == "groq":
            payload = {"model": self.model, "temperature": 0, "max_completion_tokens": max_tokens + 600,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": message}]}
            if "gpt-oss" in self.model:
                payload["reasoning_effort"] = "low"
            d = _post("https://api.groq.com/openai/v1/chat/completions", payload,
                      {"Authorization": f"Bearer {_secret('GROQ_API_KEY')}"})
            return d["choices"][0]["message"].get("content") or ""
        if self.name == "anthropic":
            d = _post("https://api.anthropic.com/v1/messages",
                      {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                       "system": system, "messages": [{"role": "user", "content": message}]},
                      {"x-api-key": _secret("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"})
            return "".join(b.get("text", "") for b in d["content"])
        if self.name == "openai":
            d = _post("https://api.openai.com/v1/chat/completions",
                      {"model": self.model, "temperature": 0, "max_completion_tokens": max_tokens,
                       "messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": message}]},
                      {"Authorization": f"Bearer {_secret('OPENAI_API_KEY')}"})
            return d["choices"][0]["message"]["content"]
        raise RuntimeError("No model provider available.")

    def generate(self, system, message, max_tokens=400, attempts=5):
        for attempt in range(attempts):
            wait = self.MIN_PAUSE.get(self.name, 0) - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last = time.time()
                text = self._call(system, message, max_tokens)
                self.calls += 1
                return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            except urllib.error.HTTPError as error:
                if error.code == 429 and attempt < attempts - 1:
                    delay = min(float(error.headers.get("retry-after") or 2 ** (attempt + 2)), 90)
                    print(f"[app] rate limit reached ({self.name}): retrying in {delay:.0f} s", flush=True)
                    self.waited += delay
                    time.sleep(delay)
                    continue
                detail = error.read().decode("utf-8", "ignore")[:200]
                raise RuntimeError(f"HTTP {error.code}: {detail}") from error

LLM = LLMClient("none" if PROVIDER == "none" else PROVIDER)
callout_text(f"model provider: {LLM.name} · {LLM.model}" if LLM.available
             else "no model connected — extractive mode (answers are quoted from the documents)")

# ═════════════════════════════════════════════════════════════════════════════
# T6 · The library: loading, indexing, answers, checks, feedback
# ═════════════════════════════════════════════════════════════════════════════
REFUSAL = "Information not available in the documents."

STRICT_PROMPT = f"""You are the documentation assistant of a national statistics office.
You answer from excerpts of one or more PDF documents.
Rules, in order of priority:
1. Answer ONLY from the numbered sources provided. If they do not contain the answer,
   write exactly: "{REFUSAL}" and nothing else.
2. Never use your general knowledge, even if you think you know the answer.
3. Copy figures exactly, with their unit, their period and the document they come from.
4. If the question compares periods or documents, give each value with its source.
5. End every sentence with the number of its source in square brackets, for example [1].
6. Table sources are written "label — column: value; …".
7. Answer in the same language as the question, in four sentences at most."""

COMPARISON = re.compile(r"\b(chang\w*|evolv\w*|evolu\w*|trend|between|entre|compar\w*|versus|vs|difference|"
                        r"increase\w*|decrease\w*|hausse|baisse|progress\w*|par rapport)\b")
PRONOUN_START = re.compile(r"^(It|Its|They|Their|This|These|Il|Elle|Ils|Elles|Ce|Cette|Ces|Sa|Son)\b")

@dataclass
class PDFDocument:
    id: int
    filename: str
    title: str
    data: bytes
    pages: int
    diagnosis: object
    elements: list
    info: dict

    @property
    def short(self):
        t = re.sub(r"\s*\((fictitious|fictif|fictive)\)\s*$", "", self.title)
        return t if len(t) <= 42 else t[:40].rstrip() + "…"

    @property
    def scanned_pages(self):
        return self.diagnosis.loc[self.diagnosis["Status"] == "scanned", "Page"].tolist()

def is_refusal(text):
    t = strip_accents(text.lower())
    return any(m in t for m in ["information not available", "does not contain", "do not contain",
                                "no information", "i don't know", "i do not know", "cannot answer",
                                "does not mention", "not mentioned", "does not specify",
                                "information non disponible", "ne contient pas", "ne contiennent pas",
                                "pas d'information", "aucune information", "je ne sais pas",
                                "ne permet pas de repondre", "ne precise pas", "ne mentionne pas"])

def _normalise_numbers(text):
    t = text.replace("\u00a0", " ").replace("\u202f", " ")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d) (?=\d{3}\b)", "", t)
    return re.sub(r"(?<=\d),(?=\d)", ".", t)

def check_figures(text, passages):
    without_refs = re.sub(r"\[\d+\]", " ", _normalise_numbers(text))
    numbers = list(dict.fromkeys(re.findall(r"\d+(?:\.\d+)?", without_refs)))
    source = _normalise_numbers(" ".join(p.text for p, _ in passages))
    missing = [n for n in numbers if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d|\.\d)", source)]
    return {"numbers": len(numbers), "missing": missing}

def missing_terms(question, passage):
    present = set(analyse(passage.index_text))
    absent = {t for t, g in concepts(question) if not g & present}
    words = []
    for word in re.findall(r"[\w'-]+", question):
        if any(t in absent for t in analyse(word)) and word not in words:
            words.append(word)
    return words

def relax_query(question, results, vocabulary):
    items = concepts(question)
    if not results or len(items) < 2:
        return ""
    if any(not (group & vocabulary) for _, group in items):
        return ""
    present = set()
    for p, _ in results:
        present |= set(analyse(p.index_text))
    kept = [t for t, group in items if group & present]
    return " ".join(kept) if 1 < len(kept) < len(items) else ""

FEEDBACK = []
_FEEDBACK_LOCK = threading.Lock()

def record_feedback(turn, useful, comment="", channel="web"):
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "channel": channel, "useful": bool(useful),
           "question": turn.get("question", ""), "standalone_question": turn.get("standalone_question", ""),
           "answer": turn.get("answer", ""), "sources": " | ".join(turn.get("citations", [])),
           "comment": comment}
    with _FEEDBACK_LOCK:
        FEEDBACK.append(row)
        path = OUTPUT_DIR / "user_feedback.csv"
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8-sig")
    return row

def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if len(s.strip()) > 15]

LIST_INTRO = re.compile(r"(:|following|as follows|are:|comprend|suivants?|suivantes?)\s*$", re.I)

def _best_sentence(items, passage, weight, text=None, kind="other"):
    sentences = _split_sentences(text or passage.text)
    best, best_score = None, 0.0
    for n, sentence in enumerate(sentences):
        terms = set(analyse(sentence))
        if passage.kind == "table" and n > 0:
            terms |= set(analyse(sentences[0]))
        score = sum(weight(t) for t, g in items if g & terms)
        if kind == "count":
            score *= 1.6 if carries_a_number(sentence) else 0.6
        elif kind == "list":
            names = len(re.findall(r"(?<!^)(?<![.!?]\s)\b[A-Z][a-z]{2,}", sentence))
            score *= (1.35 if ENUMERATION.search(sentence) else 0.9) * (1 + 0.07 * min(names, 6))
        elif kind == "date" and re.search(r"\b(19|20)\d{2}\b|\b\d{1,2} (January|February|March|April|May|June|July|"
                                          r"August|September|October|November|December)\b", sentence):
            score *= 1.4
        if score > best_score:
            text = sentence
            if n > 0 and PRONOUN_START.match(text):
                text = sentences[n - 1] + " " + text
            if passage.kind == "table" and n > 0:
                text = f"{sentences[0]}: {text}"
            extra = n + 1
            while (extra < len(sentences) and len(text) < 420
                   and (LIST_INTRO.search(text) or len(text) < 130)):
                text += " " + sentences[extra]
                extra += 1
            best, best_score = text, score
    return best, best_score

class Library:
    def __init__(self):
        self.documents, self.passages = [], []
        self.threshold, self.calibration, self.ready = 0.5, None, False
        self.folder = PDF_DIR

    BROWSER_HEADERS = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/125.0.0.0 Safari/537.36"),
        "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    }

    @staticmethod
    def direct_url(url):
        drive = re.search(r"(?:drive|docs)\.google\.com/(?:file/d/|open\?id=|uc\?id=|.*[?&]id=)([\w-]{20,})", url)
        if drive:
            return f"https://drive.usercontent.google.com/download?id={drive.group(1)}&export=download&confirm=t", f"gdrive_{drive.group(1)[:10]}.pdf"
        if "dropbox.com" in url:
            base = re.sub(r"[?&]dl=[01]", "", url)
            return base + ("&" if "?" in base else "?") + "dl=1", None
        if "1drv.ms" in url or "sharepoint.com" in url:
            return url + ("&" if "?" in url else "?") + "download=1", None
        return url, None

    def download(self, url, timeout=90):
        url, forced_name = self.direct_url(url)
        name = forced_name or re.sub(r"[^\w.-]", "_", url.split("?")[0].rstrip("/").split("/")[-1]) or "document"
        target = self.folder / (name if name.lower().endswith(".pdf") else name + ".pdf")
        if target.exists() and target.stat().st_size > 1000:
            return target
        headers = dict(self.BROWSER_HEADERS)
        headers["Referer"] = "/".join(url.split("/")[:3]) + "/"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content = response.read()
            if content[:4] == b"%PDF":
                target.write_bytes(content)
                return target
            first = "the address returned a web page, not a PDF (sharing link, login page or antivirus warning)"
            page = content[:4000].decode("utf-8", "ignore")
            token = re.search(r'name="(confirm|uuid)" value="([^"]+)"', page)
            if token:
                with urllib.request.urlopen(urllib.request.Request(
                        f"{url}&{token.group(1)}={token.group(2)}", headers=headers), timeout=timeout) as response:
                    content = response.read()
                if content[:4] == b"%PDF":
                    target.write_bytes(content)
                    return target
        except Exception as error:
            first = f"{type(error).__name__}: {str(error)[:80]}"
        if shutil.which("curl"):
            command = ["curl", "-sSL", "--max-time", str(timeout), "-A", headers["User-Agent"],
                       "-H", f"Accept: {headers['Accept']}", "-H", f"Referer: {headers['Referer']}",
                       "-o", str(target), url]
            if subprocess.run(command, capture_output=True).returncode == 0 and target.exists() \
                    and target.read_bytes()[:4] == b"%PDF":
                return target
            target.unlink(missing_ok=True)
        raise RuntimeError(f"download failed — {first}. Check that the link is public ('anyone with the link')")

    def _resolve(self, sources):
        paths, failures = [], []
        for s in ([sources] if isinstance(sources, (str, Path)) else sources):
            s = str(s)
            try:
                if s == "example":
                    paths += create_example_documents(self.folder / "examples")
                elif s.startswith(("http://", "https://")):
                    paths.append(self.download(s))
                elif Path(s).is_dir():
                    found = sorted(Path(s).rglob("*.pdf"))
                    paths += found
                    if not found:
                        failures.append((s, "no PDF in this folder"))
                elif Path(s).exists():
                    paths.append(Path(s))
                else:
                    failures.append((s, "source not found"))
            except Exception as error:
                failures.append((s.split("/")[-1][:60], str(error)[:200]))
        self._source_failures = failures
        return paths

    @staticmethod
    def _to_json(elements, info):
        def clean(t):
            return {"box": list(map(float, t["box"])), "headers": t["headers"], "rows": t["rows"]}
        return json.dumps({"info": info, "elements": [
            {"type": e.type, "text": e.text, "page": e.page, "box": list(map(float, e.box)),
             "level": e.level, "section": e.section,
             "table": clean(e.table) if getattr(e, "table", None) else None,
             "caption": getattr(e, "caption", ""), "extra": [[p, list(map(float, b))] for p, b in getattr(e, "extra", [])]}
            for e in elements]}, ensure_ascii=False)

    @staticmethod
    def _from_json(text):
        payload = json.loads(text)
        elements = []
        for item in payload["elements"]:
            e = Element(item["type"], item["text"], item["page"], tuple(item["box"]), item["level"], item["section"])
            if item["table"]:
                e.table = {"box": pymupdf.Rect(item["table"]["box"]), "headers": item["table"]["headers"],
                           "rows": item["table"]["rows"]}
                e.caption, e.extra = item["caption"], [(p, tuple(b)) for p, b in item["extra"]]
            elements.append(e)
        return elements, payload["info"]

    def _cache_key(self, data):
        settings = f"{REMOVE_HEADERS}|{EXTRACT_TABLES}|{USE_OCR}|{OCR_LANGUAGE}|{DROP_TABLE_OF_CONTENTS}|{MAX_PAGES_PER_DOCUMENT}|v2"
        return hashlib.sha1(data + settings.encode("utf-8")).hexdigest()[:16]

    def load(self, sources):
        added, errors = [], []
        known = {d.filename for d in self.documents}
        paths = self._resolve(sources)
        errors += getattr(self, "_source_failures", [])
        for number, path in enumerate(paths, 1):
            try:
                data = Path(path).read_bytes()
                if not data.startswith(b"%PDF"):
                    raise ValueError("not a PDF file")
                doc = pymupdf.open(stream=data, filetype="pdf")
                if doc.needs_pass:
                    raise ValueError("password-protected PDF")
                if Path(path).name in known:
                    continue
                start = time.time()
                cache_file = CACHE_DIR / f"extraction_{self._cache_key(data)}.json"
                if USE_CACHE and cache_file.exists():
                    elements, info = self._from_json(cache_file.read_text(encoding="utf-8"))
                    origin = "from cache"
                else:
                    elements, info = extract_structure(doc)
                    origin = "extracted"
                    if USE_CACHE:
                        cache_file.write_text(self._to_json(elements, info), encoding="utf-8")
                print(f"  {number}/{len(paths)} · {Path(path).name[:48]} · {doc.page_count} pages · "
                      f"{origin} in {time.time() - start:.1f} s", flush=True)
                title = ((doc.metadata or {}).get("title") or "").strip()
                if not title:
                    title = elements[0].text if elements and elements[0].type == "heading" else Path(path).stem.replace("_", " ")
                d = PDFDocument(len(self.documents), Path(path).name, title, data, doc.page_count,
                                diagnose(doc), elements, info)
                d.path = str(path)
                self.documents.append(d); added.append(d); known.add(d.filename)
            except Exception as error:
                errors.append((Path(path).name, str(error)[:120]))
        self.ready = False
        return added, errors

    def index(self):
        self.passages = []
        for d in self.documents:
            self.passages += make_passages(d, len(self.passages))
        if not self.passages:
            raise ValueError("No passages: check that the PDFs contain text (or turn on OCR).")
        start = time.time()
        self.units = build_search_units(self.passages)
        self.by_id = {p.id: p for p in self.passages}
        ACRONYMS.clear()
        ACRONYMS.update(build_acronyms(self.passages))
        build_vocabulary(self.passages)
        self.bm25 = BM25Index(self.units)
        self.semantic = SemanticIndex(self.units)
        self.reranker = Reranker(self.bm25)
        print(f"  {len(self.passages)} passages / {len(self.units)} search units indexed in "
              f"{time.time() - start:.1f} s ({self.semantic.name}) · calibrating the threshold…", flush=True)
        start = time.time()
        self.calibrate()
        print(f"  threshold {self.threshold:.2f} calibrated in {time.time() - start:.1f} s", flush=True)
        self.ready = True

    def calibrate(self):
        off_topic = {
            "en": ["Which team won the last football World Cup?",
                   "What is the traditional recipe for couscous?",
                   "What will the weather be like tomorrow in the capital?",
                   "What is the price of maize per kilogram at the market?",
                   "How many measles vaccines were administered?",
                   "What is the national cocoa production?",
                   "Who wrote this year's best-selling novel?",
                   "How many hospitals are there in the North region?"],
            "fr": ["Quelle équipe a gagné la dernière coupe du monde de football ?",
                   "Quelle est la recette traditionnelle du couscous ?",
                   "Quel temps fera-t-il demain dans la capitale ?",
                   "Quel est le prix du maïs au kilogramme sur les marchés ?",
                   "Combien de vaccins ont été administrés contre la rougeole ?",
                   "Quelle est la production nationale de cacao ?",
                   "Qui est l'auteur du roman le plus vendu cette année ?",
                   "Combien d'hôpitaux compte la région du Nord ?"],
        }[LANG]
        headings = [re.sub(r"^\s*[\dIVX]+[.)]?\s*", "", e.text) for d in self.documents
                    for e in d.elements if e.type == "heading" and e.level > 1]
        on_topic = [f"What does the document say about: {h}?" for h in dict.fromkeys(headings)][:15]
        rows = [{"Question": q, "Answer exists": True, "Confidence": round(self.confidence(q), 3)} for q in on_topic]
        rows += [{"Question": q, "Answer exists": False, "Confidence": round(self.confidence(q), 3)} for q in off_topic]
        self.calibration = pd.DataFrame(rows)
        ceiling = self.calibration.loc[~self.calibration["Answer exists"], "Confidence"].max()
        self.calibrated_threshold = round(min(ceiling + 0.05, 0.7), 2)
        self.threshold = MANUAL_THRESHOLD if MANUAL_THRESHOLD is not None else self.calibrated_threshold

    def confidence(self, question):
        r = self.search(question, 1)
        return r[0][1] if r else 0.0

    def search(self, question, k=None, docs=None, kind=None):
        k = k or TOP_K
        allowed = set(range(len(self.documents))) if docs is None else set(docs)
        keep = lambda ranking: [(p, s) for p, s in ranking if p.doc_id in allowed]
        lexical = keep(self.bm25.search(question, 40))
        density = {u.id: s for u, s in lexical}
        candidates = rrf_fusion([lexical, keep(self.semantic.search(question, 40))], top=14)
        ranked = self.reranker.rerank(question, candidates, density, kind or question_type(question))
        seen, mapped = set(), []
        for unit, score in ranked:
            parent = self.by_id.get(unit.parent_id, unit)
            if parent.id in seen:
                continue
            seen.add(parent.id)
            mapped.append((parent, score))
        return diversify(mapped, k, len(allowed) > 1)

    def answer(self, question, history=None, docs=None, k=None, threshold=None, guardrails=True, memory=True):
        if not self.ready:
            raise RuntimeError("The index is not ready yet — try again in a moment.")
        start = time.time()
        threshold = self.threshold if threshold is None else threshold
        standalone, rewritten, method = (rewrite_follow_up(question, history or [], MODEL_FOLLOW_UP)
                                         if memory else (question, False, None))
        standalone, corrections = fix_spelling(standalone)
        kind = question_type(standalone)
        results = self.search(standalone, k, docs, kind)
        conf = results[0][1] if results else 0.0
        relaxed = None
        if conf < threshold:
            reduced = relax_query(standalone, results, set(self.bm25.vocabulary))
            if reduced and reduced.lower() != standalone.lower():
                fallback = self.search(reduced, k, docs, kind)
                if fallback and fallback[0][1] > conf:
                    results, conf, relaxed = fallback, fallback[0][1], reduced
        alternative = None
        if docs is not None and set(docs) != set(range(len(self.documents))):
            best = self.search(standalone, 1, None)
            if best and best[0][0].doc_id not in set(docs) and best[0][1] >= max(conf + 0.15, threshold):
                alternative = best[0][0].doc
        r = {"question": question, "standalone_question": standalone, "rewritten": rewritten,
             "rewrite_method": method, "confidence": conf, "passages": results, "reason": None, "relaxed": relaxed,
             "corrections": corrections, "chunking": CHUNK_STRATEGY, "reranking": self.reranker.mode,
             "guardrails": guardrails, "time": time.strftime("%H:%M:%S"), "alternative": alternative,
             "missing_terms": missing_terms(standalone, results[0][0]) if results else [],
             "check": None, "citations": [p.citation for p, _ in results], "kind": kind}
        if guardrails:
            years = set(re.findall(r"\b(?:19|20)\d{2}\b", standalone))
            content = " ".join(p.index_text for p, _ in results)
            absent_years = sorted(y for y in years if y not in content)
            if conf < threshold:
                r["reason"] = f"confidence {conf:.2f} below threshold {threshold:.2f}"
            elif absent_years:
                r["reason"] = f"year(s) {', '.join(absent_years)} not found in the passages"
            if r["reason"]:
                return {**r, "answer": REFUSAL, "refused": True, "mode": "guardrail",
                        "duration_s": round(time.time() - start, 2)}
        text, mode = None, "extractive"
        if LLM.available:
            try:
                sources = "\n\n".join(f"[{i}] ({p.citation}{', table' if p.kind == 'table' else ''})\n{self.context_of(p)}"
                                      for i, (p, _) in enumerate(results, 1))
                text = LLM.generate(STRICT_PROMPT, f"SOURCES\n\n{sources}\n\nQUESTION\n{standalone}")
                mode = f"{LLM.name} · {LLM.model}"
            except Exception as error:
                r["reason"] = f"model unavailable ({str(error)[:80]}): extractive mode"
        if text is None:
            text = self._extract(standalone, results, kind)
        refused = is_refusal(text)
        if not refused:
            r["check"] = check_figures(text, results)
        return {**r, "answer": text, "refused": refused, "mode": mode,
                "duration_s": round(time.time() - start, 2)}

    DEFINITION_QUESTION = re.compile(r"\b(stands? for|stand|mean|means|abbreviation|acronym|signifie|veut dire)\b", re.I)

    def context_of(self, passage):
        if not NEIGHBOUR_CONTEXT:
            return passage.text
        family = [p for p in self.passages if p.doc_id == passage.doc_id and p.section == passage.section]
        try:
            position = family.index(passage)
        except ValueError:
            return passage.text
        pieces, size, before, after = [passage.text], len(passage.text), position - 1, position + 1
        while size < CONTEXT_CHARS and (before >= 0 or after < len(family)):
            if before >= 0 and size + len(family[before].text) <= CONTEXT_CHARS:
                pieces.insert(0, family[before].text); size += len(family[before].text); before -= 1
            elif after < len(family) and size + len(family[after].text) <= CONTEXT_CHARS:
                pieces.append(family[after].text); size += len(family[after].text); after += 1
            else:
                break
        return " ".join(dict.fromkeys(pieces))

    def _extract(self, question, results, kind="other"):
        if self.DEFINITION_QUESTION.search(question):
            for acronym in sorted(ACRONYMS, key=len, reverse=True):
                if re.search(rf"\b{re.escape(acronym)}\b", question):
                    expansion = ACRONYMS[acronym]
                    for j, (p, _) in enumerate(results):
                        sentence = next((s for s in _split_sentences(p.text)
                                         if expansion.lower() in s.lower() or f"({acronym})" in s), None)
                        if sentence:
                            return f"{acronym} — {expansion}. {sentence} [{j + 1}]"
                    return f"{acronym} — {expansion}."
        items = concepts(question)
        candidates = []
        for j, (p, _) in enumerate(results):
            sentence, score = _best_sentence(items, p, self.reranker.weight, kind=kind)
            if sentence:
                candidates.append((score * (1 - 0.02 * j), j, p, sentence))
        if not candidates:
            return REFUSAL
        candidates.sort(key=lambda c: -c[0])
        score0, j0, p0, sentence0 = candidates[0]
        text = f"{sentence0} [{j0 + 1}]"
        if COMPARISON.search(strip_accents(question.lower())):
            others = [c for c in candidates[1:] if c[2].doc_id != p0.doc_id and c[0] >= 0.5 * score0]
            if others:
                _, j1, p1, sentence1 = others[0]
                text += f" — {p1.doc}: {sentence1} [{j1 + 1}]"
        return text

    def thumbnail(self, passage, **kw):
        doc = self.documents[passage.doc_id]
        first = passage.pages[0]
        return thumbnail_html(doc.data, first, [b for pg, b in passage.boxes if pg == first], **kw)

    def card_html(self, r, thumbnails=True):
        badges = pill("DECLINED", C["ochre"]) if r["refused"] else pill("ANSWER", C["dark_green"])
        badges += pill(f"confidence {r['confidence']:.2f}", C["teal"]) + pill(r["mode"], C["grey"])
        if not r["guardrails"]:
            badges += pill("guardrails off", C["brick"])
        chk = r.get("check")
        if chk and chk["numbers"]:
            badges += (pill(f"figures checked {chk['numbers']}/{chk['numbers']}", C["dark_green"]) if not chk["missing"]
                       else pill(f"figure(s) not in sources: {', '.join(chk['missing'])}", C["brick"]))
        if r.get("relaxed"):
            badges += pill(f"relaxed search: {r['relaxed']}", C["ochre"])
        if r.get("corrections"):
            badges += pill("spelling: " + ", ".join(f"{a} → {b}" for a, b in r["corrections"]), C["teal"])
        notes = ""
        if r["rewritten"]:
            notes += (f'<div style="font-size:12.5px;color:{C["teal"]};margin-top:6px;">Understood as: '
                      f'<i>{_html.escape(r["standalone_question"])}</i> '
                      f'<span style="color:{C["slate"]};">({r["rewrite_method"]})</span></div>')
        if not r["refused"] and r.get("missing_terms"):
            notes += (f'<div style="font-size:12.5px;color:{C["ochre"]};margin-top:6px;">Not found in the main '
                      f'source: <b>{_html.escape(", ".join(r["missing_terms"]))}</b> — check that the answer really '
                      f'addresses your question.</div>')
        if r.get("alternative"):
            notes += (f'<div style="font-size:12.5px;color:{C["teal"]};margin-top:6px;">A more relevant answer is '
                      f'probably in <b>{_html.escape(r["alternative"])}</b>, excluded by the filter.</div>')
        reason = f'<div class="rg-note">Reason: {_html.escape(r["reason"])}</div>' if r.get("reason") else ""
        answer = re.sub(r"\[(\d+)\]", lambda m: f'<sup style="background:{C["mint"]};color:{C["dark_green"]};'
                        f'border-radius:4px;padding:0 4px;font-weight:700;">{m.group(1)}</sup>', _html.escape(r["answer"]))
        sources = []
        for i, (p, s) in enumerate(r["passages"], 1):
            thumb = self.thumbnail(p, dpi=55, width=105) if thumbnails and i <= 2 and not r["refused"] else ""
            sources.append(
                f'<div style="display:flex;gap:10px;align-items:flex-start;margin:6px 0;">{thumb}<div style="flex:1;">'
                f'<b>[{i}]</b> {pill(p.doc, C["dark_green"])}<b>{_html.escape(p.section or "start")}</b> · '
                f'p. {", ".join(map(str, p.pages))} · {p.kind} · confidence {s:.2f}<br>'
                f'<span style="color:{C["slate"]};">“{_html.escape(" ".join(p.text.split())[:220])}…”</span></div></div>')
        return (f'<div class="rg rg-card" style="border-left:6px solid {C["ochre"] if r["refused"] else C["green"]};margin:0;">'
                f'<div>{badges}<span style="float:right;color:{C["slate"]};font-size:11px;">{r["time"]} · {r["duration_s"]} s</span></div>'
                f'{notes}<div style="font-size:14.5px;margin:10px 0;line-height:1.55;">{answer}</div>{reason}'
                f'<details {"open" if not r["refused"] else ""}><summary style="cursor:pointer;color:{C["dark_green"]};'
                f'font-weight:600;font-size:13px;">Sources ({len(r["passages"])})</summary>'
                f'<div class="rg-src">{"".join(sources) or "No source."}</div></details></div>')

    def summary(self):
        return pd.DataFrame([{"No.": d.id, "Document": d.title, "File": d.filename, "Pages": d.pages,
                              "Scanned pages": ", ".join(map(str, d.scanned_pages)) or "—",
                              "Tables": sum(e.type == "table" for e in d.elements),
                              "Passages": sum(p.doc_id == d.id for p in self.passages) if self.passages else "—"}
                             for d in self.documents])

LIB = Library()
_INDEX_LOCK = threading.Lock()

def suggested_questions(n=5):
    """Questions that fit the loaded documents (used for the suggestion buttons)."""
    if LIB.documents and all("fictitious" in d.filename for d in LIB.documents):
        return ["What is the unemployment rate for women in the Coast region?", "And for men?",
                "How did the unemployment rate change between the fourth quarter of 2025 and the first quarter of 2026?",
                "What is the average household size?", "What is the price of maize?"][:n]
    generic = ["What is the year-on-year inflation rate?",
               "Which product groups drive inflation?",
               "And for food prices?",
               "What does CPI stand for?",
               "What is the price of maize per kilogram?"]
    if not (LIB.ready and LIB.documents):
        return generic[:n]
    headings = [re.sub(r"^\s*[\dIVX]+[.)]?\s*", "", e.text).strip()
                for d in LIB.documents for e in d.elements
                if e.type == "heading" and e.level > 1 and e.page > 2 and 12 < len(e.text) < 70
                and len(e.text.split()) >= 2 and e.text.lower() not in d.title.lower()]
    questions = [f"What does the document say about: {h}?" for h in dict.fromkeys(headings)][:max(1, n - 2)]
    if ACRONYMS:
        questions.append(f"What does {sorted(ACRONYMS, key=lambda a: -len(ACRONYMS[a]))[0]} stand for?")
    questions.append("What is the price of maize per kilogram?")
    return questions[:n]

def ensure_ready():
    """Block until the index is ready. Indexes on demand if the startup pass failed."""
    if LIB.ready and LIB.documents:
        return None
    try:
        with _INDEX_LOCK:
            if LIB.ready and LIB.documents:
                return None
            if not LIB.documents:
                LIB.load(DOCUMENTS)
            if not LIB.documents:
                return "no document could be loaded — check the RAG_DOCUMENTS setting or the URLs"
            LIB.index()
        return None
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:200]}"

def startup_index():
    start = time.time()
    try:
        with _INDEX_LOCK:
            if not LIB.documents:
                added, errors = LIB.load(DOCUMENTS)
                for name, why in errors:
                    print(f"[startup] skipped {name}: {why}", flush=True)
            if LIB.documents:
                LIB.index()
        print(f"[startup] ready: {len(LIB.documents)} document(s), {len(LIB.passages)} passages "
              f"in {time.time() - start:.1f} s · threshold {LIB.threshold:.2f}", flush=True)
    except Exception as error:
        print(f"[startup] indexing failed ({type(error).__name__}: {str(error)[:160]}); "
              f"the app will retry on the first question.", flush=True)


# ═════════════════════════════════════════════════════════════════════════════
# Presentation helpers shared by the Streamlit front-end (app.py)
# ═════════════════════════════════════════════════════════════════════════════
def _doc_labels():
    return [f"{d.id} · {d.short}" for d in LIB.documents]


def _library_summary():
    mode = (f"model **{LLM.name} · {LLM.model}**" if LLM.available
            else "**extractive mode** (quotes from the documents)")
    state = "" if (LIB.ready and LIB.passages) else " · *indexing…*"
    return (f"**{len(LIB.documents)} document(s)** · {len(LIB.passages)} passages · "
            f"threshold {LIB.threshold:.2f} · {mode}{state}")


def _serialise(r):
    return {"question": r["question"], "standalone_question": r["standalone_question"],
            "answer": r["answer"], "refused": r["refused"], "confidence": round(r["confidence"], 3),
            "reason": r["reason"], "mode": r["mode"], "guardrails": r["guardrails"],
            "check": r["check"], "time": r["time"],
            "sources": [{"document": p.doc, "section": p.section, "pages": p.pages, "kind": p.kind,
                         "confidence": round(s, 3), "text": p.text} for p, s in r["passages"]]}


def run_selftest():
    """Offline validation of the whole retrieval chain (no UI, no server)."""
    print("SELFTEST · loading and indexing the documents…", flush=True)
    error = ensure_ready()
    assert error is None, f"indexing failed: {error}"
    print(f"documents: {[(d.id, d.short, d.pages) for d in LIB.documents]}", flush=True)
    print(f"threshold: {LIB.threshold:.2f} · semantic: {LIB.semantic.name} · reranking: {LIB.reranker.name} "
          f"· model: {LLM.name if LLM.available else 'extractive'}", flush=True)
    tests = list(dict.fromkeys([suggested_questions()[0], "And in more detail?",
                                "What is the price of maize per kilogram?"]))
    for q in tests:
        r = LIB.answer(q)
        print(f"\nQ: {q}\n   confidence {r['confidence']:.2f} · refused {r['refused']} · mode {r['mode']} "
              f"· {r['duration_s']} s\n   A: {r['answer'][:260]}", flush=True)
        assert isinstance(r["answer"], str) and r["answer"], "empty answer"
    print("\nSELFTEST PASSED", flush=True)


if __name__ == "__main__":
    if os.environ.get("RAG_SELFTEST") or "--selftest" in sys.argv:
        run_selftest()
    else:
        print("This is the engine module — run the web app with:  streamlit run app.py\n"
              "Self-test:                                          python engine.py --selftest")
