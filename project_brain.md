# PHISHGUARD — Project Brain (Working Memory & Change Log)

> **Working-Memory Instruction**
> Before changing this project, read this file first. After every completed task or meaningful change, update this file with a short entry describing the date, files changed, what changed, checks actually run and their results, and any remaining follow-up. Do not claim a check or training run happened unless it was actually executed. Keep the current-state summary accurate, avoid copying source code, and keep the change log concise by combining or pruning old low-value entries when needed.

---

## Current State Summary

- **Purpose & Status:** PHISHGUARD is a URL-only phishing website detection prototype comparing Decision Tree, Random Forest, and XGBoost, paired with a multi-page light analytics Flask web app (`Scanner`, `URL Analysis`, `Model Dashboard`, `What Makes It Different`) and JSON API. Core data loading, 22-feature extraction, training/evaluation, multi-page web app, tests, and `README.md` are implemented and verified.
- **Architecture & File Responsibilities:**
  - `phishguard/features.py`: Deterministic 22-feature URL-only lexical/structural extractor (`FEATURE_NAMES`), safe URL parser (`parse_url_safely`), fixed shortener/keyword lists.
  - `phishguard/data.py`: UTF-8-BOM CSV loader (`load_url_dataset`), missing-row filtering, URL trimming/deduplication, and explicit binary label mapping (`map_numeric_label`).
  - `train_models.py`: CLI training/evaluation pipeline producing saved models, `metadata.json`, metric tables, and matplotlib plots.
  - `app.py`, `templates/{base,scanner,analysis,dashboard,different}.html`, `static/style.css`, `static/dashboard.js`: Multi-page Flask UI (`/` scanner landing, `/analysis` & `POST /` submitted URL verdict + `"Check another URL"` `/reset`, `/dashboard` held-out test analytics, `/different` codebase differentiators), JSON API (`/api/predict`, `/api/results`, `/health`), allowlisted `/outputs/<filename>` plots, dynamic results loader (`load_research_results` with JSON + CSV fallback), interactive accessible SVG charts (0–100% default scale + zoom toggle, metric filters, tooltips, FPR/ROC-AUC toggle, confusion matrices with FP/FN counts, feature importances), conditional `URL Analysis` nav tab, and explicit safety disclaimers.
  - `tests/`: Unit/integration tests across `test_features.py`, `test_data.py`, `test_train_models.py`, and `test_app.py`.
- **Non-Negotiable Data & Safety Rules:**
  - PhiUSIIL source labels (`1 = legitimate`, `0 = phishing`) are explicitly mapped via `--numeric-label-convention one-is-legitimate` to internal `0 = legitimate`, `1 = phishing`.
  - Only `URL` and `label` columns are used; all 54 precomputed webpage/HTML columns in `PhiUSIIL_Phishing_URL_Dataset.csv` are ignored.
  - Both training and Flask inference share the exact 22 URL-only features in `FEATURE_NAMES` order.
  - Submitted URLs are analyzed strictly as strings; the app never fetches, resolves DNS, or opens submitted URLs.
- **Training, Evaluation & Output Paths:**
  - Stratified 80:20 split (`test_size=0.20`, `random_state=42`) after URL deduplication (`235,795` raw → `425` duplicates removed → `235,370` unique: `188,296` train / `47,074` test); classifiers fit on training split only.
  - Saved artifacts under `outputs/`: `model_comparison.csv`, `model_comparison.json`, 3 confusion matrix PNGs, `performance_comparison.png`, `false_positive_rate.png`, 2 feature-importance PNGs, and `outputs/models/{decision_tree,random_forest,xgboost}.joblib` + `outputs/models/metadata.json`.
- **Latest Verified Check:**
  - `.venv\Scripts\python.exe -m unittest discover -s tests -v`: **26/26 tests passed** (`OK` in `2.571s`), covering URL features, CSV deduplication/mapping, synthetic training, multi-page flows (`/`, `/analysis`, `/reset`, `/dashboard`, `/different`), `/api/results` matching `outputs/model_comparison.json`, and missing-artifact handling.
  - Browser verification on `http://127.0.0.1:5000` (`1280x800` desktop & `390x844` mobile): zero console/network errors; verified Scanner (`/`), illustrative example buttons, all 3 model scans (Decision Tree, Random Forest, XGBoost), `"Check another URL"` flow (`/reset` hiding `URL Analysis` nav link), Model Dashboard (`/dashboard`) loading `/api/results` across page refresh with interactive chart controls/tooltips, What Makes It Different (`/different`), and zero horizontal overflow on mobile (followed by minor tooltip vertical clamp tweak in `static/dashboard.js` and `26/26` test re-run).
  - Verified full training run on `PhiUSIIL_Phishing_URL_Dataset.csv` (`XGBoost` Acc `0.995879`, F1 `0.995157`, AUC `0.997830`; `Decision Tree` Acc `0.995794`, FPR `0.000556`; `Random Forest` Acc `0.995581`, AUC `0.996978`).
- **Known Limitations & Next Useful Steps:**
  - Random stratified split can overestimate generalization across related domains/campaigns; domain-grouped or time-based evaluation is not yet implemented.
  - Class probabilities are uncalibrated; `"Legitimate"` is not a guarantee of safety.
  - Next useful step: launch `.venv\Scripts\python.exe app.py` for manual browser verification or add domain-grouped cross-validation.

---

## Change Log

- **2026-12-03:** Inspected paper and CSVs (`PhiUSIIL_Phishing_URL_Dataset.csv`, `phishing_model_comparison_results.csv`); implemented `phishguard/features.py`, `phishguard/data.py`, and initial unit tests (`16/16` passing) + verified full CSV deduplication/extraction (`235,370` rows).
- **2026-12-03:** Added `requirements.txt`, `.venv` (Python 3.12.10), `train_models.py`, and `tests/test_train_models.py`; executed full PhiUSIIL training run generating `outputs/` models, metadata, metrics, and 7 PNG plots (`17/17` tests passing).
- **2026-12-03:** Built Flask app (`app.py`, `templates/index.html`, `static/style.css`, `tests/test_app.py`), audited codebase for label consistency, leakage, and zero network calls, created `README.md`, and verified `23/23` tests passing.
- **2026-12-03:** Created `project_brain.md` as working memory and change log without modifying code or retraining models.
- **2026-12-03:** Redesigned Flask UI (`app.py`, `templates/index.html`, `static/style.css`, `tests/test_app.py`) into a dark charcoal research dashboard with top bar, empty scan state, held-out test results from `outputs/`, `/outputs/<filename>` plot route, and "How It Works" section; fixed IPv4 subdomain explanation wording; verified `24/24` unit tests and live browser desktop + `390x844` mobile layout.
- **2026-12-03:** Switched Flask UI (`app.py`, `templates/index.html`, `static/style.css`, `tests/test_app.py`) to a Data Science Hub-inspired light analytics dashboard (warm off-white background, white cards, blue accent, 2-column desktop analytics grid with SVG model comparison, FPR/ROC-AUC, Actual/Predicted confusion matrices, and fitted feature importances); fixed desktop confusion-matrix overflow; verified `24/24` tests and `1280x800` / `390x844` browser views.
- **2026-12-03:** Added `GET /api/results` (JSON + CSV fallback) and `static/dashboard.js` (`app.py`, `templates/index.html`, `static/style.css`, `tests/test_app.py`) to power interactive accessible SVG charts with honest `0–100%` default scale, zoom/metric/model toggles, and hover/focus tooltips; expanded sticky navigation (`Scanner`, `Model Results`, `How It Works`, `Training`, `About`), fixed mobile `scroll-margin-top`, and added "How the Models Were Trained" + "About" sections; verified `25/25` unit tests and live desktop + `390x844` mobile browser checks.
- **2026-12-03:** Refined UI (`templates/index.html`, `static/style.css`, `static/dashboard.js`, `tests/test_app.py`): diagnosed static-chart root cause (startup-cached Jinja SVG without JSON endpoint/JS interactivity/full 0–100% scale); placed real-time URL verdict with SVG icon first above Held-Out Test Statistical Analysis; added illustrative example buttons, CSS radius tokens (`--radius-sm`/`--radius-md`), active 3-tab sticky nav (`Analysis`, `Statistical Analysis`, `What Makes It Different`) with IntersectionObserver, loading/empty/error states for `/api/results`, and explicit FP/FN summary counts; removed `How It Works`, `How the Models Were Trained`, and `About` from the web page while keeping training docs in `README.md` and `project_brain.md`; verified `25/25` tests and live desktop/mobile browser checks.
- **2026-12-03:** Added `.gitignore` (excluding `.venv/`, `*.csv`, `*.pdf`, `outputs/`, caches, `.env*`, keys, logs) and updated `README.md`; ran secret/path scan and `25/25` tests; initialized Git on `main`, committed 16 files (`74b54a3f83c4ed7097ec6f44ba007528dc6ba3ab`), and pushed to `https://github.com/sumraaa/PHISHGUARD.git` (verified via `git ls-remote origin`).
- **2026-12-03:** Refactored Flask UI into a multi-page app (`app.py`, `templates/{base,scanner,analysis,dashboard,different}.html`, removed `templates/index.html`, updated `static/style.css`, `static/dashboard.js`, `tests/test_app.py`, `README.md`): dedicated `/` Scanner landing page, `/analysis` (conditional nav link + `"Check another URL"` `/reset`), separate `/dashboard` held-out test analytics, and `/different` differentiators; fixed mobile tooltip clamping in `static/dashboard.js`; verified `26/26` unit tests and live desktop + `390x844` mobile browser checks across all routes and models.
