# FileFetch

A Windows-first, offline-capable local document search and question-answering desktop app built with **Python**, **FastAPI**, **React + TypeScript**, **`pywebview` (Microsoft Edge WebView2)**, **SQLite FTS5 + Local Embeddings (Hybrid Search)**, and optional local **Ollama** answer generation.

**Workflow:** Select folder → index documents → ask a question → review cited excerpts → open the original file.

---

## Privacy & Local-Only Design

- **100% local:** Original documents, extracted passages, SQLite FTS5 & vector indexes, and question processing stay on your computer.
- **Localhost only & no telemetry:** FastAPI binds strictly to `127.0.0.1` on a free local port; Ollama connects only to `http://127.0.0.1:11434`. Zero analytics or external CDN calls.
- **Read-only on source folders:** Your source files are never modified. The SQLite index is stored outside your document folders at `%LOCALAPPDATA%\FileFetch\index.db` (overrideable with `FILEFETCH_DATA_DIR`).
- **Offline after setup:** Once installed (along with any optional local Ollama models), no internet connection is required.
- **Prompt-injection safety:** Document text is wrapped as untrusted evidence only; instructions embedded inside documents are ignored.

---

## Supported File Types & Preserved Locations

| Format | Extractor | Preserved Source Location |
|---|---|---|
| Text-based PDF (`.pdf`) | `pypdf` | Page number (`Page 1`, etc.). Image-only PDFs are flagged as **Needs OCR** without blocking the rest of the folder. |
| Word (`.docx`) | `python-docx` | Heading + paragraph/table position (`Heading "Timeline" — Paragraph 3`, `Table 1, Rows 2-4`). Word tables are retained. |
| Excel (`.xlsx`) | `openpyxl` | Sheet name, row range, and column headers (`Sheet "Q2 Forecast", Rows 2-6 (Columns: ...)`). |
| CSV (`.csv`) | Python `csv` | Line range and column headers (`Lines 2-5 (Columns: ...)`). |
| Plain Text / Markdown (`.txt`, `.md`, `.markdown`) | Built-in | Line range (and Markdown section heading when present). |

---

## Key Features

- **Hybrid Search (SQLite FTS5 + Local Embeddings):** Combines exact keyword/phrase/identifier/filename ranking (`DOC-104`, `delivery_status`, `"15 June"`) with optional local vector embeddings (`nomic-embed-text` via Ollama) so natural-language questions match even when wording differs from the document. Automatically falls back to pure SQLite FTS5 when Ollama is unavailable.
- **Token-by-Token Streaming & Strict Citation Verification:** Retrieved source cards appear immediately while answers stream live token-by-token. Every `[S#]` citation is verified against actual retrieved passages—clickable chips scroll directly to the supporting source card, and any answer that fails citation checks is hidden so only verified excerpts are displayed.
- **Abstention, Disagreement & Calculation Guardrails:**
  - Absent evidence returns **`I couldn’t verify this from the indexed files.`**
  - Conflicting sources show each value with its separate citation.
  - Full-table spreadsheet calculation requests point to the relevant workbook/sheet without estimating partial totals.
- **Incremental Refresh:** Adds new/modified files, removes deleted files, prevents duplicates on repeat refreshes, and purges stale passages if a changed file becomes unreadable.
- **Native Windows Desktop App & Installer:** Opens in a native Edge WebView2 window with window-owned Windows Explorer **Browse folder...** and **Open original** (`os.startfile`), plus an Inno Setup wizard (`FileFetch-Setup-1.0.0.exe`) with license agreement, LLM model selection (`phi3:mini`, `nomic-embed-text`, `gemma4:e2b`), desktop shortcut choice, and live first-launch download progress bar (skipping any models already installed).

---

## Quick Start for Developers (Windows)

### Prerequisites
- **Windows 10 / 11** (Microsoft Edge WebView2 Runtime — pre-installed on Windows 11 and modern Windows 10)
- **Python 3.12+** and **Node.js 20+**

### 1. Install dependencies & build the React UI

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --prefer-binary -r requirements.txt

cd frontend
npm install
npm run build
cd ..
```

### 2. Launch FileFetch Desktop App

Double-click **`run_desktop.bat`** (or run `.\run_desktop.bat` from PowerShell).

For live frontend/backend hot-reload during development, run **`dev_desktop.bat`** (FastAPI on `127.0.0.1:8000` + Vite on `127.0.0.1:5173`).

---

## Using FileFetch Without Ollama (Fully Offline)

Ollama is **optional**. Without Ollama running:
- Switch to **Search** mode (or submit in **Ask** mode to automatically receive ranked source excerpts).
- Search by keywords, exact quoted phrases (`"15 June"`), exact identifiers (`DOC-104`, `delivery_status`), or filenames (`q2_budget.xlsx`).
- Click **Open original** on any source card to open the source document in its default Windows application.

---

## Optional Local AI Setup (Ollama)

Open **Setup & Models** in the FileFetch sidebar to:
1. Install or start local **Ollama** (`http://127.0.0.1:11434`) with one click.
2. Download recommended local models with a live progress bar (any model already installed on your PC is skipped automatically):
   - **`phi3:mini`** (~2.2 GB) — fast chat model for 8 GB+ RAM
   - **`nomic-embed-text`** (~274 MB) — enables Hybrid Semantic Search
   - **`gemma4:e2b`** (~7.2 GB) — larger chat model for 16 GB+ RAM

---

## Building the Distributable Windows Installer (`FileFetch-Setup-1.0.0.exe`)

1. Install **Inno Setup 6** once on your build machine:

   ```powershell
   winget install --id JRSoftware.InnoSetup -e
   ```

2. Run the automated packaging script:

   ```powershell
   powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
   ```

   This builds `frontend/dist`, bundles a self-contained **Windows Embeddable Python 3.12** runtime with `requirements-desktop.txt`, verifies all imports, and compiles **`dist\installer\FileFetch-Setup-1.0.0.exe`**.

---

## Demo Data & Automated Tests

Fictional sample documents live in `demo_docs/` and can be regenerated with:

```powershell
.\.venv\Scripts\python.exe scripts\generate_demo_docs.py
```

Run the automated test suite:

```powershell
# Offline, hybrid-mock, API, streaming, and acceptance tests (scenarios 1-9)
.\.venv\Scripts\python.exe -m pytest -m "not live_ollama" -v

# Live local Ollama integration tests (requires Ollama running locally)
.\.venv\Scripts\python.exe -m pytest -m "live_ollama" -v
```
