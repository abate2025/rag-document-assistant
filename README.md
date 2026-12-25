# RAG Document Assistant

[![CI](https://github.com/YOUR-USERNAME/YOUR-REPOSITORY/actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Retrieval-augmented question answering over institutional PDF reports, adapted from the
workshop notebook *"1430_hands-on-part-1_EN.ipynb"* (AI for Official Statistics — hands-on
lab, part 1). The repository is ready to deploy on **Streamlit Community Cloud**, which
builds the app straight from your GitHub account — no server to manage, free tier included.

- Multiple PDFs (built-in examples + the ESS monthly inflation bulletin), drag-and-drop upload
- Hybrid search (BM25 + semantic index with RRF fusion, reranking), 5 chunking strategies
- Guardrails: calibrated confidence threshold, year check, strict grounded prompt, figure checking
- Sources with highlighted page thumbnails, conversation memory, feedback buttons, JSON export
- Answers are written by a Groq model when `GROQ_API_KEY` is set; otherwise the assistant
  quotes the most relevant sentences (extractive mode) — everything else keeps working

## Architecture

```mermaid
flowchart LR
    A["PDFs<br/>(upload / URL / examples)"] --> B["T1 - Extraction<br/>PyMuPDF, tables, optional OCR"]
    B --> C["T2 - Chunking<br/>smart sentence windows"]
    C --> D["T3 - Hybrid search<br/>BM25 + LSA/embeddings, RRF fusion"]
    D --> E["T4 - Reranking<br/>coverage, density, question type"]
    E --> F["T5 - Guardrails<br/>threshold, year check, figures"]
    F --> G["T6 - Answer<br/>Groq model or extractive quotes"]
    G --> H["Cited sources card<br/>with page thumbnails"]
```

## Repository layout

| File | Role |
|---|---|
| `app.py` | Streamlit front-end: password gate, sidebar, chat, sources card, feedback |
| `engine.py` | Framework-agnostic retrieval engine (notebook toolbox T1-T6). Self-test: `python engine.py --selftest` |
| `requirements.txt` | Python dependencies, sized for the Streamlit Cloud free tier (~800 MB RAM) |
| `packages.txt` | apt packages (Tesseract) for OCR of scanned PDFs — delete to skip |
| `.streamlit/config.toml` | Theme and server settings |
| `.streamlit/secrets.toml.example` | Template for local secrets (copy to `.streamlit/secrets.toml`) |
| `.github/workflows/ci.yml` | CI on every push: syntax check, engine self-test, app boot check |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then edit it
streamlit run app.py
```

The app opens on http://localhost:8501. Neural embeddings activate automatically if you
also `pip install sentence-transformers` — otherwise the offline LSA index is used, which
is the default on Streamlit Cloud.

## Deploy to Streamlit Community Cloud (from your GitHub account)

1. Create a new **GitHub repository** and push this folder
   (web upload: "Add file - Upload files", or `git init && git add . && git commit -m "RAG assistant" && git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git && git push -u origin main`).
2. Open [share.streamlit.io](https://share.streamlit.io) and **sign in with GitHub**.
3. "Create app" - "Paste GitHub URL": pick your repository, branch `main`,
   main file path `app.py`. In "Advanced settings" choose Python **3.12** and paste your
   secrets (TOML) — see below. Click **Deploy**; the first build takes 3-6 minutes.
4. Your app goes live at `https://YOUR-USERNAME-YOUR-REPOSITORY.streamlit.app`.
5. Later edits: **every `git push` to `main` redeploys the app automatically.**
6. Secrets can be changed any time under **App - Settings - Secrets**; saving reboots the app.

Replace `YOUR-USERNAME` / `YOUR-REPOSITORY` in the CI badge and deploy link above after the
first push. One-click form: `https://share.streamlit.io/deploy?repository=YOUR-USERNAME/YOUR-REPOSITORY&branch=main&mainModule=app.py`

## Configuration and secrets

Where they live: Streamlit Cloud "App - Settings - Secrets" (one TOML block) or
`.streamlit/secrets.toml` locally. All values are strings; an empty string disables the
feature. Every setting is read as an environment variable, so the names below also work
in a local shell.

| Name | Kind | What it does |
|---|---|---|
| `GROQ_API_KEY` | secret | Free key from console.groq.com/keys — the model writes the answers. Without it: extractive mode. |
| `WEB_PASSWORD` | secret | If set, the whole app asks for username + password (recommended before sharing). |
| `WEB_USERNAME` | variable | Username for the password gate (default `workshop`). |
| `RAG_DOCUMENTS` | variable | Comma-separated sources loaded at startup: URLs, folders, file paths, or `example`. Default: the three example reports + the ESS inflation bulletin URL. |
| `DOCUMENT_LANGUAGE` | variable | `en` (default) or `fr` — picks the stop words, stems and glossary. |
| `CHUNK_STRATEGY` | variable | `fixed` \| `sentences` \| `sections` \| `hybrid` \| `smart` (default `smart`). |
| `RERANKING` | variable | `none` \| `coverage` \| `smart` (default) \| `cross-encoder` (needs sentence-transformers). |
| `TOP_K`, `MAX_CHARS`, `MIN_CHARS`, `OVERLAP_SENTENCES`, `WINDOW_SENTENCES`, `WINDOW_STRIDE`, `CONTEXT_CHARS`, `NEIGHBOUR_CONTEXT` | variables | Passage sizing (defaults match the tuned notebook). |
| `MANUAL_THRESHOLD` | variable | Fix the refusal threshold (default: calibrated automatically at startup). |
| `GROQ_MODEL` | variable | Default `openai/gpt-oss-20b`. Also `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` (+`_MODEL`) are honoured; `PROVIDER=auto` picks the first available. |
| `USE_OCR` / `OCR_LANGUAGE` | variables | `1` reads scanned pages via Tesseract (needs `packages.txt`), e.g. `eng+fra`. |
| `MAX_PAGES_PER_DOCUMENT` | variable | `0` (default) reads everything; e.g. `40` to sample a very long report. |
| `USE_EMBEDDINGS` / `INSTALL_EMBEDDINGS` | variables | Neural search switches: see the next section. |

## Neural embeddings (optional)

The semantic index has two modes:

- **Offline LSA** (default on Streamlit Cloud): TF-IDF + SVD, no model download, low memory.
  Verified against the workshop retrieval probes.
- **Neural embeddings**: sentence-transformers multilingual MiniLM — better recall, but adds
  PyTorch (~250 MB runtime RAM). Enabled automatically when the package is installed:

```bash
pip install sentence-transformers torch     # local / CI machines with RAM to spare
# On Streamlit Cloud this exceeds the free-tier memory — keep LSA there.
```

`INSTALL_EMBEDDINGS=0` (the default) forbids runtime `pip install`, so the engine never
downloads PyTorch behind your back; it falls back to LSA and says so in the logs.

## Self-test

```bash
python engine.py --selftest                                        # offline LSA, example corpus
RAG_DOCUMENTS=example USE_EMBEDDINGS=0 python engine.py --selftest # fully offline, explicit
```

The CI workflow runs the same checks plus a Streamlit boot probe on every push.

## Shared-app caveat

All users of a deployed app share the same library: a PDF uploaded by one becomes searchable
by all. Each user keeps their own conversation. Set `WEB_PASSWORD` before sharing the link
publicly, and do not use the app for unpublished documents. On Streamlit Cloud, uploads,
caches and feedback live in an ephemeral `/tmp` folder and are cleared when the app reboots
(editing secrets or pushing code reboots it).

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| "This app has gone to sleep" | Free apps sleep after inactivity | Open the link again; it wakes automatically. |
| App crashes on a large PDF | Free-tier RAM limit | Set `MAX_PAGES_PER_DOCUMENT=40`, keep `USE_OCR=0`, stick to LSA. |
| Build fails on Streamlit Cloud | Dependency problem | Check `requirements.txt`; try raising the Python version to 3.12 in app settings. |
| `HTTP 403` in the logs for a URL | Institutional site refusing automated downloads | Preload via Google Drive sharing link or upload the PDF in the app. |
| `Rate limit reached` | Groq free quota | The app waits and retries automatically; for heavy use try `PROVIDER=auto`. |
| Semantic mode says "offline LSA" | sentence-transformers not installed | Expected on Streamlit Cloud; install locally to enable embeddings. |
| Secrets edited but behaviour unchanged | App not rebooted | Saving secrets reboots the app; wait about a minute. |

## License

MIT — see [LICENSE](LICENSE). The retrieval engine is adapted from the workshop notebook
*"1430_hands-on-part-1_EN.ipynb"* for the AI for Official Statistics hands-on lab.
