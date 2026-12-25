#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAG Document Assistant — GitHub + Streamlit Community Cloud edition.

Front-end for the retrieval engine in engine.py, adapted from the workshop
notebook "1430_hands-on-part-1_EN.ipynb" (AI for Official Statistics —
hands-on lab, part 1).

Deploy: push this folder to a GitHub repository, then create the app on
https://share.streamlit.io (sign in with GitHub). Streamlit Cloud clones the
repository and redeploys automatically on every push. Configuration and
secrets live in the app's "Settings → Secrets" box (TOML) or, locally, in
.streamlit/secrets.toml (never committed).

Run locally:   streamlit run app.py
Self-test:     python engine.py --selftest
"""
import json
import os
import threading
import time

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# 0 · Secrets and configuration
# Streamlit secrets become environment variables BEFORE the engine is imported,
# so every RAG_* setting from README.md can be configured in the Cloud "Secrets"
# box exactly like an environment variable.
# ─────────────────────────────────────────────────────────────────────────────
def _load_secrets():
    try:
        return {k: v for k, v in st.secrets.items() if isinstance(v, str)}
    except Exception:                       # no secrets file (local run, CI)
        return {}


SECRETS = _load_secrets()
for _key, _value in SECRETS.items():
    os.environ.setdefault(_key, _value)


def _setting(name, default=""):
    value = os.environ.get(name, "")
    return value if value else default


WEB_PASSWORD = _setting("WEB_PASSWORD")     # empty = no password gate
WEB_USERNAME = _setting("WEB_USERNAME", "workshop")

import engine as rg                          # noqa: E402  (after the secrets are set)
from engine import (C, _CSS, _INDEX_LOCK, LIB, MANUAL_THRESHOLD, TOP_K,   # noqa: E402
                    ensure_ready, record_feedback, startup_index, suggested_questions)

st.set_page_config(page_title="RAG document assistant", layout="wide",
                   initial_sidebar_state="expanded")

BANNER = (
    '<div style="background:linear-gradient(120deg,#00553A 0%,#00A86A 100%);border-radius:14px;'
    'padding:16px 22px;color:#fff;font-family:\'Segoe UI\',Calibri,sans-serif;">'
    '<div style="color:#F5C242;font-size:11px;font-weight:700;letter-spacing:2.5px;">'
    'DOCUMENT ASSISTANT · RAG</div>'
    '<div style="font-size:24px;font-weight:800;">Ask questions about your PDF reports</div>'
    '<div style="font-size:13px;color:#E6F6EE;">Sourced answers, highlighted pages, and a '
    'refusal when the information is not in the documents.</div></div>')


def _error_card(message):
    return (f"<div class='rg rg-card' style='border-left:6px solid {C['brick']};margin:0;'>"
            f"<b>The index is not available</b>"
            f"<div style='margin-top:6px;color:{C['slate']};'>{message}</div></div>")


# ─────────────────────────────────────────────────────────────────────────────
# 1 · Password gate (optional — active when WEB_PASSWORD is set)
# ─────────────────────────────────────────────────────────────────────────────
if WEB_PASSWORD and not st.session_state.get("authenticated"):
    st.markdown(BANNER, unsafe_allow_html=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Restricted access** — enter the workshop credentials to continue.")
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        if st.button("Sign in", type="primary", key="signin"):
            if user.strip() == WEB_USERNAME and pwd == WEB_PASSWORD:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Wrong username or password.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# 2 · Start the engine once per server process (background indexing thread)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def _start_engine():
    threading.Thread(target=startup_index, daemon=True).start()
    return True


_start_engine()

ss = st.session_state
ss.setdefault("turns", [])                  # [{question, card, memory, result, feedback}]
ss.setdefault("upload_message", "")

# The slider's initial value means "automatic (calibrated)": moving it switches to manual.
initial_threshold = float(MANUAL_THRESHOLD if MANUAL_THRESHOLD is not None else LIB.threshold)

# ─────────────────────────────────────────────────────────────────────────────
# 3 · Sidebar — library, documents, settings, conversation tools
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(rg._library_summary(), unsafe_allow_html=True)

    labels = rg._doc_labels()
    selected = st.multiselect("Documents searched", options=labels,
                              default=labels, key="docs_select",
                              help="Nothing ticked = search everything.")
    if st.button("Sync document list", use_container_width=True):
        ss.pop("docs_select", None)
        st.rerun()

    uploads = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Add and index", type="primary", use_container_width=True,
                 disabled=not uploads):
        paths = []
        for f in uploads or []:
            target = rg.PDF_DIR / f.name
            target.write_bytes(f.getvalue())
            paths.append(str(target))
        try:
            with _INDEX_LOCK:
                added, errors = LIB.load(paths)
                if LIB.documents:
                    LIB.index()
            ss["upload_message"] = (f"Added {len(added)} document(s)."
                                    + "".join(f" · skipped {n}: {e}" for n, e in errors))
            ss.pop("docs_select", None)     # re-tick everything including the new docs
            st.rerun()
        except Exception as error:
            st.error(f"Indexing failed: {type(error).__name__}: {str(error)[:200]}")

    with st.expander("Settings", expanded=False):
        st.slider("Passages provided", 1, 8, TOP_K, 1, key="top_k")
        st.slider("Confidence threshold", 0.0, 1.0, initial_threshold, 0.01, key="threshold",
                  help="Untouched = calibrated automatically at startup. Move it to force a manual threshold.")
        st.toggle("Guardrails", value=True, key="guardrails")
        st.toggle("Conversation memory", value=True, key="memory_on")

    with st.expander("Indexed library", expanded=False):
        try:
            st.dataframe(LIB.summary(), hide_index=True)
        except Exception:
            st.caption("No document indexed yet.")

    st.divider()
    if st.button("New conversation", use_container_width=True):
        ss.pop("turns", None)
        st.rerun()
    if ss["turns"]:
        payload = json.dumps({"documents": [d.title for d in LIB.documents],
                              "turns": [rg._serialise(t["result"]) for t in ss["turns"]]},
                             ensure_ascii=False, indent=2)
        st.download_button("Export conversation (JSON)", payload,
                           file_name=time.strftime("conversation_%Y%m%d_%H%M%S.json"),
                           mime="application/json", use_container_width=True)
    if ss["upload_message"]:
        st.caption(ss["upload_message"])
    st.caption("Use the Helpful / Not helpful buttons under an answer to give feedback "
               "(saved to user_feedback.csv on the server).")

# ─────────────────────────────────────────────────────────────────────────────
# 4 · Main area — banner, suggestions, conversation
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(BANNER, unsafe_allow_html=True)
if not (LIB.ready and LIB.documents):
    st.info("Indexing the documents in the background — the first question may take a moment.")

for i, turn in enumerate(ss["turns"]):
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(_CSS + turn["card"], unsafe_allow_html=True)
        if turn.get("memory"):
            left, right, rest = st.columns([1.2, 1.8, 7])
            with left:
                if st.button("Helpful", key=f"up_{i}", use_container_width=True,
                             disabled=turn.get("feedback") is not None):
                    record_feedback(turn["memory"], True, channel="web")
                    turn["feedback"] = "helpful"
                    st.rerun()
            with right:
                if st.button("Not helpful", key=f"down_{i}", use_container_width=True,
                             disabled=turn.get("feedback") is not None):
                    record_feedback(turn["memory"], False, channel="web")
                    turn["feedback"] = "not_helpful"
                    st.rerun()
            if turn.get("feedback"):
                st.caption("Thank you — feedback saved.")

suggestions = suggested_questions(4) if callable(suggested_questions) else []
if suggestions:
    cols = st.columns(len(suggestions))
    for col, s in zip(cols, suggestions):
        if col.button(s, key=f"suggestion_{abs(hash(s))}", use_container_width=True):
            ss["pending"] = s
            st.rerun()

question = st.chat_input("Ask a question about the documents…")
pending = ss.pop("pending", None)
if question or pending:
    q = (question or pending or "").strip()
    if q:
        error = ensure_ready()
        if error:
            ss["turns"].append({"question": q, "card": _error_card(error), "memory": None,
                                "result": None, "feedback": None})
            st.rerun()
        docs_value = list(ss.get("docs_select") or [])
        ids = [int(x.split(" · ")[0]) for x in docs_value] or None   # nothing ticked = all
        hist = ([{"standalone_question": t["memory"]["standalone_question"],
                  "answer": t["memory"]["answer"]} for t in ss["turns"] if t.get("memory")]
                if ss.get("memory_on", True) else None)
        thr_value = float(ss.get("threshold", initial_threshold))
        thr = None if abs(thr_value - initial_threshold) < 1e-9 else thr_value
        r = LIB.answer(q, history=hist, docs=ids, k=int(ss.get("top_k", TOP_K)),
                       threshold=thr, guardrails=ss.get("guardrails", True),
                       memory=ss.get("memory_on", True))
        text = r["answer"]
        if r["rewritten"]:
            text = f"*Understood as: {r['standalone_question']}*\n\n" + text
        if r["reason"]:
            text += f"\n\n*Reason: {r['reason']}*"
        if not r["refused"]:
            text += "\n\n" + "\n".join(f"**[{i}]** {p.citation}"
                                       for i, (p, _) in enumerate(r["passages"], 1))
        memory_entry = {"question": r["question"], "standalone_question": r["standalone_question"],
                        "answer": r["answer"], "citations": r["citations"]}
        ss["turns"].append({"question": q, "card": LIB.card_html(r), "memory": memory_entry,
                            "result": r, "feedback": None})
        st.rerun()
