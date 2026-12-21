# Adaptive Multimodal Clinical Decision Support Framework

## Build and Deployment Manual

**Project:** Adaptive Multimodal Clinical Decision Support Framework for Cardiovascular Risk Assessment  
**Guide date:** 2026-09-28  
**Audience:** Final-year B.Tech implementation team  
**Safety boundary:** Educational research prototype only. It is not a medical device, clinical risk calculator, diagnostic service, or treatment recommendation system.

> **Scope provenance.** This guide uses the architecture and stack excerpt supplied in the conversation. The full review/report was not available in the workspace. Accordingly, the pipeline and listed technologies below are treated as confirmed from that excerpt; objectives, exact proposed method details, dataset commitments, outcome definition, and Phase 2 requirements not specified there are marked as assumptions or recommendations. Reconcile them against the full review/report before submission. External links and product limits were checked on 2026-09-28 and can change.

## Contents

3. [Project Overview](#3-project-overview)  
4. [Scope Definition](#4-scope-definition)  
5. [Final Architecture](#5-final-architecture)  
6. [Final Tech Stack](#6-final-tech-stack)  
7. [AI Development Strategy](#7-ai-development-strategy)  
8. [GitHub Repository Structure](#8-github-repository-structure)  
9. [Dataset Strategy](#9-dataset-strategy)  
10. [ML Development](#10-ml-development)  
11. [Adaptive Fusion Implementation](#11-adaptive-fusion-implementation)  
12. [Missing-Modality Training](#12-missing-modality-training)  
13. [Confidence and Uncertainty](#13-confidence-and-uncertainty)  
14. [Explainable AI](#14-explainable-ai)  
15. [Recommendation Engine](#15-recommendation-engine)  
16. [Backend](#16-backend)  
17. [Database](#17-database)  
18. [Frontend](#18-frontend)  
19. [Integration](#19-integration)  
20. [Testing](#20-testing)  
21. [Evaluation](#21-evaluation)  
22. [GitHub Workflow](#22-github-workflow)  
23. [AI Coding Prompts](#23-ai-coding-prompts)  
24. [Open-Source and GitHub Resources](#24-open-source-and-github-resources)  
25. [Security and Privacy](#25-security-and-privacy)  
26. [Deployment](#26-deployment)  
27. [Demo Workflow](#27-demo-workflow)  
28. [30-Day Development Plan](#28-30-day-development-plan)  
29. [Common Mistakes](#29-common-mistakes)  
30. [Final Checklist](#30-final-checklist)

---

## 3. Project Overview

### Source-grounded project statement

The supplied architecture describes a decision-support prototype that accepts (1) structured patient data, (2) blood reports as PDF/image, and (3) an optional ECG signal. It validates and preprocesses each input, encodes them separately (MLP, MLP, 1D CNN), combines available embeddings using a mask and attention-weighted fusion, predicts a cardiovascular-related output, optionally estimates reliability and missing-test value in Phase 2, generates rules-based suggestions, and presents results and history in a doctor dashboard.

The core contribution is **adaptive inference when one or more input modalities are unavailable**. An absent ECG must be represented as unavailable, not as a normal ECG. An unreadable blood value must remain unknown, not be converted to zero or a reference-range value.

### Problem statement and objective

The excerpt does not include the report's formal problem statement, objective wording, or references. The following is a faithful working formulation, not a quote from the missing report:

> Build and evaluate a research prototype that combines structured patient information, blood-report measurements, and ECG signals when present, while maintaining an explicit availability mask so prediction can operate on supported subsets of modalities. Show the inputs, missing modalities, model output, reliability limitations, explanations, and transparent decision-support suggestions.

### Limitations the prototype must acknowledge

- No public row-level linkage has been established between UCI Heart Disease, a commonly redistributed Framingham CSV, PTB-XL ECGs, and example blood reports.
- UCI Heart Disease is small and its label is angiographic disease presence, not a prospective calibrated probability of future cardiovascular events.
- PTB-XL labels ECG statements/diagnoses; those labels are not the same endpoint as the UCI angiographic label or a Framingham 10-year outcome.
- OCR can misread a digit, decimal, unit, or analyte. Every extracted value needs source text, confidence/status, and user confirmation before modeling.
- A model trained on one historical dataset can be miscalibrated on another hospital, population, device, lab, or period.
- Dataset benchmark metrics are not evidence of patient benefit or clinical readiness.

---

## 4. Scope Definition

### Confirmed from the supplied excerpt

| Area | Supplied design |
|---|---|
| Inputs | Patient form, blood-report PDF/image, optional ECG signal file |
| Preprocessing | Clean/validate form, OCR and unit fix, filter/segment ECG |
| Encoders | Patient MLP, blood MLP, ECG 1D CNN |
| Fusion | Availability mask, attention weighting, fused embedding |
| Prediction | Classifier, probability, displayed Low/Moderate/High category |
| Phase 2 | Reliability/confidence, suggest a missing test to collect |
| Suggestions | Rules map displayed risk and abnormal values to guideline-based suggestions |
| UI | Doctor dashboard showing risk, confidence, reasons, suggestions, history |
| Proposed stack | React.js, Tailwind CSS, Recharts, FastAPI, XGBoost/LightGBM, PyTorch, NeuroKit2/SciPy, Tesseract/PaddleOCR/OpenCV, PostgreSQL, SHAP Phase 2, Docker, Git/GitHub |

### MVP, advanced, Phase 2, and defer

**MVP (first demonstrable release):**

1. React form with explicit modality present/missing statuses.
2. FastAPI request validation and one supported tabular baseline with honest endpoint naming.
3. Blood-report parsing for a narrow, documented set of analytes; user reviews and confirms extracted values.
4. ECG file validation and an ECG-only PTB-XL research experiment. The UI accepts only a documented signal format.
5. A PyTorch fusion module implementing the supplied mask and normalized weighted sum, with unit tests for all non-empty masks.
6. Patient-history storage for de-identified/synthetic demo records, model/version metadata, and visible limitations.
7. A responsive doctor dashboard, API tests, reproducible local setup, and a deployment containing **no real patient data**.

**Advanced after the baseline is reproducible:** supervised patient/blood encoders, ECG 1D-CNN experiment, trained adaptive fusion, per-mask evaluation, explanation endpoints, private object storage, and end-to-end browser testing.

**Phase 2 (explicit in excerpt):** reliability estimation, calibrated uncertainty, and a suggestion about which unavailable test could add information. SHAP is also listed as Phase 2 in the proposed stack. Add these only after out-of-sample evaluation and show limitations.

**Defer:** clinical integration, autonomous triage, medication advice, real patient records, external LLM interpretation of reports, EHR connectivity, mobile app, live streaming ECG, microservices/Kubernetes, and claims of clinical validation.

### Methodology change register

| Supplied proposal | Practical implementation | Why | Objective impact |
|---|---|---|---|
| XGBoost or LightGBM for tabular baseline and PyTorch for fusion | Use XGBoost as the first baseline; implement the fusion model in PyTorch after a baseline and data audit | Tree boosting is a strong practical tabular comparator; custom mask/attention logic belongs in a neural model | No change to the objective; separates baseline evidence from the research contribution |
| User excerpt says FastAPI is async by default and handles multiple requests efficiently | Use synchronous FastAPI `def` endpoints for CPU-bound inference initially; move long OCR/training to a worker only if needed | `async` does not make CPU-bound model inference faster; blocking work in an async route can stall the event loop | No change to objective; improves runtime correctness |
| Signal preprocessing says filter and segment | For PTB-XL 10-second, 12-lead records, preserve source sampling rate and the authors' recommended splits; use a documented, conservative filter only after inspecting signal units/metadata. Do not force R-peak segmentation for a fixed-window CNN | Filtering, resampling, and beat segmentation can erase diagnostically useful morphology or alter the task | Same high-level objective; implementation is traceable and dataset-specific |
| All datasets might be read as one pool | Train separate tabular and ECG experiments; do not join unmatched datasets. Train multimodal prediction only on genuinely paired patients and a shared endpoint | Joining separate cohorts by row order or fabricating matches is invalid | The central multimodal objective remains; evidence claims are limited until paired data exists |
| “Risk” and three category labels | Store the predicted endpoint, model probability, and display category separately. Call UCI output a disease-presence proxy, not future risk | The UCI target is not 10-year risk and the source does not define validated category cutoffs | Objective is preserved as decision support; labels become scientifically accurate |
| A PDF library is needed for text and scanned pages | Use `pypdf` for embedded text and `pypdfium2` for local rasterization, then Tesseract/OpenCV for OCR | Current pypdf is BSD-3-Clause; pypdfium2 is Apache-2.0/BSD-3-Clause with PDFium dependency licenses to retain. Verify the exact wheel/build license manifest before redistribution | No objective impact; keeps scanned-page OCR local and avoids adopting a strong-copyleft PDF parser by default |

### Required decision before claiming a trained multimodal model

Answer these questions from the full report and dataset documentation: What is the exact outcome and prediction horizon? Which single cohort contains patient form fields, blood measurements, and raw ECG for the same people? Which rows/labels are allowed? What are the intended category thresholds and clinical reference sources? If no aligned cohort is available, the honest deliverable is a working adaptive-fusion **software prototype** plus separate modality experiments, not validated multimodal risk-performance results.

---

## 5. Final Architecture

### Architecture diagram

```mermaid
flowchart TD
  U[Doctor / demonstrator] --> FE[React + TypeScript dashboard]
  FE -->|HTTPS + bearer token| API[FastAPI REST API]
  API --> AUTH[JWT verification and role/owner checks]
  API --> VAL[Pydantic request and upload validation]
  VAL --> PIPE[Assessment orchestrator]
  PIPE --> PAT[Patient form normalizer]
  PIPE --> OCR[Blood PDF/image parser + review status]
  PIPE --> ECG[WFDB/CSV validation and ECG preprocessing]
  PAT --> MASK[Availability mask + quality flags]
  OCR --> MASK
  ECG --> MASK
  MASK --> E1[Patient MLP encoder]
  MASK --> E2[Blood MLP encoder]
  MASK --> E3[ECG 1D-CNN encoder]
  E1 --> FUSE[Masked attention fusion]
  E2 --> FUSE
  E3 --> FUSE
  FUSE --> PRED[Endpoint-specific classifier]
  PRED --> CAL[Phase 2: calibration and uncertainty]
  PRED --> RULES[Versioned recommendation rules]
  CAL --> RES[Result + model version + explanation]
  RULES --> RES
  RES --> DB[(PostgreSQL / Supabase)]
  OCR --> STORE[(Private object storage; demo only)]
  ECG --> STORE
  DB --> API
  API --> FE
```

### Component contract

| Component | Input → output | Suggested module | API/database boundary | Next component |
|---|---|---|---|---|
| Patient form | Typed fields → normalized feature object and field-level missingness | `backend/app/services/patient_pipeline.py`; `ml/src/preprocessing/patient.py` | `POST /assessments`; assessment/vitals rows | Availability detector |
| Blood OCR | PDF/image → extracted text, candidate analytes, unit, source span, confidence, review state | `backend/app/services/ocr_pipeline.py`; `ml/src/preprocessing/blood.py` | `POST /blood-report/upload`; file key + `blood_reports` row | Human confirmation, then blood encoder |
| ECG pipeline | CSV/WFDB file + explicit sampling rate/lead names → validated signal array and quality flags | `backend/app/services/ecg_pipeline.py`; `ml/src/preprocessing/ecg.py` | `POST /ecg/upload`; `ecg_records` row | ECG encoder |
| Availability detector | Modality payloads and quality states → Boolean mask and reason per modality | `ml/src/fusion/masking.py` | Serialized in assessment and prediction record | Encoders/fusion |
| Encoders | Normalized patient/lab vector or `(12, samples)` ECG → 32-d vector per modality | `ml/src/models/encoders.py` | No direct persistence required | Adaptive fusion |
| Fusion | Embeddings + mask → 32-d fused vector and modality weights | `ml/src/fusion/adaptive_fusion.py` | Store mask and weights for audit | Classifier |
| Risk prediction | Fused vector → endpoint probability/logit and display category | `ml/src/models/predictor.py` | `POST /risk/predict`; `risk_predictions` row | Calibration/explanations |
| Calibration/uncertainty | Raw probability + held-out calibration data/model → calibrated probability, metrics and reliability status | `ml/src/calibration/` | Persist calibrator/model version and calibrated output | Result renderer |
| Recommendation engine | Model output, confirmed abnormality flags, availability → versioned non-prescriptive suggestions | `backend/app/services/recommendations.py` | Persist `recommendations` rows | Doctor dashboard |
| Database/storage | Owner-scoped metadata and private file keys | `supabase/migrations/`, `backend/app/db/` | Never expose service credentials to browser | History/dashboard |
| Doctor dashboard | API result/history → explicit display of inputs, missing data, endpoint, probability, explanations, disclaimer | `frontend/src/features/` | API client only | Clinician review/demo |

**Build rule:** preprocessing and model transforms must be versioned and identical between training and inference. Store modality availability separately from a feature value; the mask is not inferred from imputed zeroes.

---

## 6. Final Tech Stack

### One recommended stack

| Layer | Choice | Rationale / installation |
|---|---|---|
| Frontend | **React + TypeScript + Vite** | A dashboard is a client-side application; SSR/SEO from Next.js is not needed for the MVP. Vite scaffolds fast and produces static output for simple hosting. `npm create vite@latest frontend -- --template react-ts` |
| Styling | **Tailwind CSS v4** | Matches the proposed stack; Vite plugin setup is current. See [Tailwind with Vite](https://tailwindcss.com/docs/installation/using-vite). |
| Charts | **Recharts** | React chart components for history/trends. `npm install recharts`. Keep charts descriptive; do not imply clinical thresholds. [Docs](https://recharts.org/en-US/) |
| Forms | **React Hook Form + Zod** | Typed form state and client validation; backend still validates independently. `npm install react-hook-form zod @hookform/resolvers`. |
| API state | **TanStack Query** | Request state, retries, caching for API data. `npm install @tanstack/react-query`. |
| Routing | **React Router** | Straightforward multi-page dashboard. `npm install react-router-dom`. |
| Backend | **FastAPI + Pydantic + SQLAlchemy 2 + Alembic** | One Python API for validation, files, inference, and DB. Install in an isolated Python environment; `uv add "fastapi[standard]" sqlalchemy alembic psycopg[binary] pydantic-settings python-multipart pyjwt cryptography`. Official [FastAPI docs](https://fastapi.tiangolo.com/). |
| Database/auth/storage | **Supabase PostgreSQL + Supabase Auth + private Supabase Storage** | Managed Postgres and integrated auth/storage. Browser uses Auth only; FastAPI verifies JWT and performs DB access. Never expose service-role/secret keys in frontend. Free plan is for a demo, pauses after inactivity, and has quotas; see [pricing](https://supabase.com/pricing). Do not store real patient data on the student demo tier. |
| Tabular ML | **Python, pandas, scikit-learn, XGBoost** | XGBoost is the primary baseline, with sklearn preprocessing/pipeline/metrics. Do not start with LightGBM too; compare it later only if time/data justify it. `uv add pandas numpy scikit-learn xgboost joblib ucimlrepo`. [XGBoost docs](https://xgboost.readthedocs.io/en/stable/). |
| Fusion / ECG model | **PyTorch** | Custom encoders, masked attention and modality dropout. `uv add torch`. Choose the install command for the local CPU/CUDA platform at [PyTorch Start Locally](https://pytorch.org/get-started/locally/). CPU is sufficient for small experiments. |
| ECG loading/processing | **WFDB + SciPy + NeuroKit2** | WFDB handles PTB-XL files/metadata; SciPy for explicitly configured filters; NeuroKit2 for optional ECG processing/quality/peak analysis. `uv add wfdb scipy neurokit2`. [WFDB docs](https://wfdb.readthedocs.io/en/latest/), [NeuroKit docs](https://neuropsychology.github.io/NeuroKit/). |
| OCR | **Tesseract + pytesseract + OpenCV; pypdf for digital PDF text; pypdfium2 for scanned-page rendering** | Local OCR avoids sending reports to an external service. `uv add --project backend pytesseract opencv-python-headless pypdf pypdfium2 pillow`; install the Tesseract executable separately (Windows installer/official [installation docs](https://tesseract-ocr.github.io/tessdoc/Installation.html)). Retain PDFium wheel license notices. OCR results require review. |
| Explainability/calibration | **SHAP + sklearn calibration utilities** | Use TreeExplainer for XGBoost; use Integrated Gradients or signal ablation/occlusion analysis for ECG rather than claiming pixel-level clinical causal reasons. `uv add shap`. See [SHAP docs](https://shap.readthedocs.io/en/latest/) and [sklearn calibration guide](https://scikit-learn.org/stable/modules/calibration.html). |
| Deployment | **Vercel static frontend + Render Docker FastAPI + Supabase** | One low-friction deploy target per layer; free tiers are limited and can sleep/pause. Render free web services have limited RAM and cold starts; use CPU-light artifacts, or the lowest paid instance if model imports exceed free memory. Recheck [Render pricing](https://render.com/pricing), [Vercel pricing](https://vercel.com/pricing), [Supabase pricing](https://supabase.com/pricing). |
| Local environment | **Docker Compose for PostgreSQL; uv for Python; npm for UI** | Fast local setup. Train models locally; no GPU is required for the MVP. |

**React vs Next.js:** choose React/Vite. This is an authenticated operational dashboard, not a content site. A separate API is required for Python ML regardless, so Next.js server routes would add a second backend surface without helping the model.

**FastAPI async note:** choose FastAPI for shared Python types and ML integration, not because all work becomes asynchronous automatically. Use synchronous route functions for quick CPU inference or offload expensive OCR/training to a job worker. Never train a model inside the request handler.

### One architecture diagram

```mermaid
flowchart LR
  Browser[React + TypeScript + Vite + Tailwind + Recharts]
  API[FastAPI + Pydantic + SQLAlchemy]
  ML[sklearn + XGBoost + PyTorch + WFDB/SciPy + Tesseract]
  DB[(Supabase PostgreSQL)]
  FILES[(Supabase private Storage)]
  AUTH[Supabase Auth]
  Browser -->|JWT HTTPS REST| API
  Browser --> AUTH
  API --> AUTH
  API --> ML
  API --> DB
  API --> FILES
  DB --> API
  API --> Browser
```

---

## 7. AI Development Strategy

### Fast, controlled workflow

| Stage | Primary tool | Use it for | Provide | Verify / don't delegate blindly |
|---|---|---|---|---|
| Scope and architecture | ChatGPT or Claude web | Turn the review/report into a requirements map, identify contradictions, draw data flow | Full report with sensitive items removed; this excerpt; planned folder tree | Manually approve endpoint, target, data lineage, and scientific claims |
| Literature/dataset review | ChatGPT/Claude with web citations; official source pages | Compare dataset documentation, licensing, label, access and split recommendations | Dataset pages and exact questions | Open the original dataset license and paper; do not accept generated citations without checking |
| UI exploration | v0 or Figma AI, optionally | Generate a dashboard component/layout mockup from requirements | Synthetic sample response JSON, no PHI | Export as a reference, then adapt to React/Tailwind; inspect accessibility, responsive states and package choices |
| Daily implementation | **GitHub Copilot in VS Code Agent mode** | Small, test-first edits across the existing repo; ask it to inspect nearby code first | Relevant files, task, acceptance criteria, failing test | Review diff, run tests, typecheck, inspect security. Don't allow an agent to upload data, push secrets, or deploy without approval |
| Long coding task | Copilot coding agent / GitHub issue | Isolated, testable issue such as OCR parser tests | Issue with exact files, acceptance tests and no-data constraints | Review its PR like a human contributor; run CI locally |
| Debugging | Copilot Chat in VS Code; ChatGPT for a second explanation | Diagnose one traceback/test failure | Error output, minimal reproduction, versions, relevant source | Reproduce first; don't apply unexplained speculative fixes |
| ML review | ChatGPT/Claude as reviewer; Copilot for implementation | Ask about leakage, endpoint/metric mismatch, split design | Dataset card, target definition, split code, full pipeline | Independently verify patient grouping, preprocessing fit boundaries, and held-out test isolation |
| Docs | Copilot/ChatGPT | Generate README/API docs from real code | OpenAPI schema, scripts, config names | Run every command; compare docs to actual routes and generated metrics |
| Deploy | Copilot + platform docs | Create Docker/config, diagnose build/runtime logs | Redacted logs, Dockerfile, env var *names* only | Never paste secret values; verify health check, CORS, persistence, cost limits, and no real-data exposure |

**Minimal tool recommendation:** start with GitHub Copilot already in VS Code, plus one general reasoning/research chat tool (ChatGPT or Claude; not both required). Cursor is an alternative editor, not a necessary second subscription. Gemini is useful when the report already lives in Google Docs/Drive and for Google ecosystem research; it is not a replacement for local tests. Current plan limits/prices vary by region and change: [Copilot plans](https://github.com/features/copilot/plans), [Cursor pricing](https://cursor.com/pricing), [ChatGPT plans](https://chatgpt.com/pricing), [Claude plans](https://claude.com/pricing), [Gemini plans](https://gemini.google/subscriptions/). A verified student may have education benefits; check the official program.

### Reusable AI loop

1. State one outcome and the exact files in scope.
2. Ask the tool to inspect the current file tree and tests before suggesting code.
3. Request a small change with acceptance tests, no unrelated refactor, and pinned/library APIs checked against official docs.
4. Review every diff. Ask what failure modes remain.
5. Run format, unit test, integration test/build, and manual UI check as appropriate.
6. Record the decision and actual metric; never let AI invent a result.
7. Use only de-identified/synthetic inputs in prompts. Do not paste real patient text, ECG, credentials, signed URLs, or database dumps.

---

## 8. GitHub Repository Structure

```text
project-root/
├── frontend/
│   ├── src/app/                 # Router, providers, shell
│   ├── src/features/            # patients, uploads, assessment, history, explanations
│   ├── src/components/          # shared form/chart/status components
│   ├── src/lib/                 # API client, auth, schemas, formatting
│   ├── public/                  # non-sensitive static assets
│   ├── package.json             # dependencies/scripts; commit
│   └── vite.config.ts           # Tailwind plugin and Vite config; commit
├── backend/
│   ├── app/api/routes/          # REST route handlers
│   ├── app/core/                # settings, JWT, errors, limits
│   ├── app/db/                  # SQLAlchemy models/session/repositories
│   ├── app/schemas/             # Pydantic request/response contracts
│   ├── app/services/            # OCR, assessment orchestration, rules
│   ├── app/main.py              # FastAPI app
│   ├── pyproject.toml           # deps/config; commit
│   └── Dockerfile               # deployment image; commit
├── ml/
│   ├── src/data/                # import, schema and split audit
│   ├── src/preprocessing/       # tabular, blood, ECG transforms
│   ├── src/models/              # baseline, encoders, prediction head
│   ├── src/fusion/              # availability mask and fusion
│   ├── src/calibration/         # Phase 2 calibration/uncertainty
│   ├── src/explainability/      # SHAP / ECG attribution experiments
│   └── src/evaluation/          # metrics, mask matrix, plots
├── datasets/
│   ├── raw/                     # downloaded datasets; NEVER commit
│   ├── interim/                 # derived files; NEVER commit
│   └── processed/               # derived files; NEVER commit
├── models/
│   ├── metadata/                # model cards, metrics, checksums; commit
│   └── artifacts/               # large/derived weights; normally ignore
├── notebooks/                  # exploration only; scrub output/IDs before commit
├── tests/
│   ├── unit/                    # ML/backend unit tests
│   ├── integration/             # API + DB + model contracts
│   └── e2e/                     # browser tests if added
├── supabase/
│   ├── migrations/              # SQL schema and RLS; commit
│   └── tests/                   # RLS tests; commit
├── scripts/                     # reproducible download/train/evaluate commands
├── docs/                        # guide, dataset cards, model card, API notes
├── .github/workflows/           # CI; commit
├── .env.example                 # variable names/placeholders only; commit
├── .gitignore                   # commit
├── docker-compose.yml           # local dev only; commit
├── README.md                    # setup, safety, results; commit
└── LICENSE                      # choose a project license; commit
```

**Commit:** application source, migrations, tests, docs, small non-sensitive illustrative fixtures explicitly labeled synthetic, requirements/lock files, model metadata, and lightweight weights only if license and hosting make this appropriate.

**Never commit:** `.env`, API/JWT/DB keys, private signing keys, real patient data, clinical PDFs/ECGs, raw UCI/Framingham/PTB-XL files, uploads, logs with identifying content, local virtual environments, `.venv`, `node_modules`, database dumps, model binaries with unclear provenance/license, or generated test outputs containing data. Add `datasets/`, `uploads/`, `*.pdf`, `*.hea`, `*.dat`, `*.csv` rules carefully; allow only named toy fixtures when reviewed.

---

## 9. Dataset Strategy

### Source comparison (checked 2026-09-28)

| Dataset | What it contains / useful for | Access and license notes | Not suitable for |
|---|---|---|---|
| [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) | UCI lists 303 instances, 13 features, missing values; Cleveland processed subset is common. Inputs include age, sex, chest pain, resting BP, cholesterol, fasting glucose indicator, resting ECG summary, exercise features; target `num` is angiographic disease (`0` absent, `1-4` present/severity) | UCI currently lists CC BY 4.0; cite dataset DOI `10.24432/C52P4X`. Import with `pip install ucimlrepo`, `fetch_ucirepo(id=45)` | Future-event cardiovascular risk, raw ECG waveform, broad labs, general clinical validation |
| Framingham/10-year CHD CSV | Common classroom copy has a `TenYearCHD` target and risk factors; potentially closer to a prospective-risk teaching task | “Framingham dataset” often means redistributed CSV copies with unclear upstream license, cohort/version, preprocessing and identifier provenance. Verify the exact file's source/license/data dictionary; if unclear, do not redistribute it or use it as a released artifact. Search the official [NHLBI BioLINCC study catalog](https://biolincc.nhlbi.nih.gov/studies/) for cohort resources; account registration is currently required to request resources, and this check did not verify that a particular classroom CSV is an approved download | Raw ECG and matched OCR blood reports; combining with PTB-XL rows |
| [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | ECG-only model development. 21,837 10-second, 12-lead ECG records from 18,885 patients; metadata points to 100 Hz and 500 Hz waveform paths and diagnostic statements. Official `strat_fold` supports patient-level folds; use the suggested split (fold 9 validation, fold 10 test; folds 1-8 train) and confirm the current paper/release protocol | PhysioNet release page provides download/access and license terms; check before redistribution, cite dataset paper/version and respect PhysioNet account/credential requirements shown at download. CC BY 4.0 terms are associated with this release; verify current record page and required attribution | A shared cardiovascular 10-year outcome or patients matched to UCI/Framingham/lab-report data |
| Blood report examples | OCR engineering fixtures only | Make 2-5 artificial reports with a visible `SYNTHETIC TEST FIXTURE` watermark; do not include those values in model training/evaluation | Evidence for model performance, population reference intervals, disease labels |

**Primary MVP tabular source:** UCI Cleveland processed data because it has clear documentation, a reproducible UCI ID, and a simple loader. Name the prediction target **UCI angiographic disease-presence proxy**. If the project must claim 10-year risk, use only a provenance- and license-verified Framingham source or another properly governed prospective cohort and change the target name/horizon accordingly.

### Alignment and valid claims

- Do **not** concatenate UCI and PTB-XL by row index or patient number. IDs are dataset-local and do not identify the same person.
- A multimodal supervised example is one person/encounter with the target and each modality collected in the defined time window. Matching only demographics is not patient linkage.
- UCI has a few lab-like fields (`chol`, `fbs`) and a categorical `restecg` reading, but not raw ECG waveforms or the full seven-item blood panel. These cannot substitute for full blood-report and waveform modalities.
- Until a lawful aligned cohort is available, evaluate the UCI tabular baseline, PTB-XL ECG task, and OCR pipeline separately. Demonstrate the 3-branch architecture using explicit synthetic fixtures only and mark every such prediction `demo_only=true`; exclude synthetic rows from performance metrics.
- Missing-modality robustness can be tested on a real paired dataset by hiding modalities at training/evaluation time, but only if those modalities and the same outcome are present for the original patient records. Modality dropout cannot create missing real labels or cross-dataset alignment.

### Leakage-resistant protocol

1. Freeze dataset version, source URL, checksum, license/terms, variable dictionary, target rule, exclusions, and split code in `docs/dataset_cards/`.
2. Deduplicate by patient/record ID before splitting. If repeated people/visits exist, split by patient group; never split records from one person across train/test.
3. Reserve test data once. Fit imputation, encoding, feature selection, scaling, class weights and tuning only within train folds. Use a separate validation/calibration partition.
4. For PTB-XL, preserve official patient-level `strat_fold`; compare with the exact benchmark setup and cite it. Don't randomly split individual records.
5. Report dataset sizes/class balance per split, confidence intervals, and limitations. With UCI's small sample, show stratified cross-validation/repeated estimates; do not overinterpret a single split.
6. Handle imbalance with class weights first. Do not oversample before the split; if SMOTE is evaluated, apply it inside each training fold only.
7. Missing value semantics: keep a missingness indicator when clinically/experimentally justified. Impute within each training fold; keep the modality-level mask distinct.

---

## 10. ML Development

### Strict Phase Gates (0-18)

Work in order. Each gate produces an artifact needed by the next phase. Commands below assume Windows PowerShell from the repository root unless a `Set-Location` is shown; use the equivalent `cd`/activation syntax on other operating systems. Every phase's test is a stop/go gate, not a suggestion.

| Phase | Objective and prerequisites | Exact tasks / important files / technology | Command(s) | Expected output, test, completion criterion, and common errors |
|---|---|---|---|---|
| 0. Setup | Establish clean, reproducible repo; no prerequisites | Create Git repo, `.gitignore`, `README.md`, Python `ml/` and `backend/` projects, `frontend/` scaffold, `.env.example`, docs tree. Git, Python 3.12+, Node compatible with current Vite | `git init --initial-branch=main`; `uv init ml`; `uv init backend`; `uv add --project ml pandas numpy scikit-learn xgboost joblib ucimlrepo torch wfdb scipy neurokit2 shap`; `uv add --project ml --dev pytest`; `uv add --project backend "fastapi[standard]" sqlalchemy alembic "psycopg[binary]" pydantic-settings python-multipart pyjwt cryptography`; `uv add --project backend --dev pytest httpx`; `npm create vite@latest frontend -- --template react-ts`; `npm --prefix frontend install`; `npm --prefix frontend install recharts react-hook-form zod @hookform/resolvers @tanstack/react-query react-router-dom tailwindcss @tailwindcss/vite` | Python envs and Vite skeleton run; `uv run --project ml python --version`, `npm --prefix frontend run build`. Done when clean clone can install. Common errors: Node version below current Vite requirement, PyTorch wheel/platform mismatch, committed `.env`, commands run from wrong directory. |
| 1. Dataset preparation | Freeze source, outcome, licensing and splits before modeling | Create `docs/dataset_cards/uci.md`, `ml/src/data/load_uci.py`, `scripts/audit_dataset.py`; fetch UCI ID 45; audit missingness, labels, duplicate IDs and class counts | `Set-Location ml`; `uv add ucimlrepo pandas`; `uv run python ../scripts/audit_dataset.py` | Dataset audit JSON/CSV with source/version/target/counts. Done when `num>0` endpoint and limitations are documented. Errors: internet fetch failure, `?` parsed as string, assuming Framingham/PTB-XL rows align. |
| 2. Baseline cardiovascular model | Establish comparator before neural fusion; Phase 1 complete | Implement preprocess/pipeline/training/evaluation in `ml/src/models/train_tabular.py`; save model metadata; scikit-learn + XGBoost | `Set-Location ml`; `uv run python src/models/train_tabular.py` | Actual metrics, model artifact and JSON metadata. Test target mapping, split repeatability, leakage and pipeline transforms. Done when another clean run reproduces results. Errors: metric on training rows, one-class test fold, target mislabeled as 10-year risk. |
| 3. Patient-data pipeline | Normalize form values and explicit field missingness; baseline schema fixed | Add `backend/app/schemas/patient.py`, `backend/app/services/patient_pipeline.py`, `ml/src/preprocessing/patient.py`; implement units, categorical mapping and bounds | `uv run --project backend pytest tests/unit/test_patient_pipeline.py` | Normalized typed feature object and field-presence flags. Done when null/invalid/extreme tests pass. Errors: treating missing as zero, form order differing from model order, train/inference schema drift. |
| 4. Blood-report OCR | Extract reviewable candidates, never silent truth; patient pipeline exists | Add `backend/app/services/ocr_pipeline.py`, `ml/src/preprocessing/blood.py`, synthetic watermarked fixtures; pypdf, pypdfium2, Tesseract, pytesseract, OpenCV | `uv add --project backend pypdf pypdfium2 pytesseract pillow`; `tesseract --version`; `uv run --project backend pytest tests/unit/test_ocr.py` | JSON candidates include value/unit/source/confidence/review status. Done when digital and scanned fixtures work and unreadable cases are rejected. Errors: Tesseract not on PATH, decimal/unit confusion, table layout drift, unconfirmed OCR sent to model. |
| 5. ECG pipeline | Validate and reproduce ECG input processing; PTB-XL version/split audited | Add `backend/app/services/ecg_pipeline.py`, `ml/src/preprocessing/ecg.py`, `scripts/audit_ptbxl.py`; WFDB, SciPy, NeuroKit2 | `uv add --project ml wfdb scipy neurokit2`; `uv run --project ml python scripts/audit_ptbxl.py`; `uv run --project ml pytest tests/unit/test_ecg.py` | Known 12-lead array shape, sampling rate, fold and QC record. Done when valid/invalid files are distinguished and preprocessing metadata saved. Errors: lead order mismatch, resampling with wrong rate, memory exhaustion, treating PTB-XL label as risk. |
| 6. Modality encoders | Produce stable vectors per supported modality; preprocessing contracts tested | Add `ml/src/models/encoders.py`; patient/blood small MLPs and ECG 1D CNN, each 32-d embedding; PyTorch | `uv add --project ml torch`; `uv run --project ml pytest tests/unit/test_encoders.py` | Forward-pass shapes `(batch,32)` for every encoder and saved architecture metadata. Done when shape/range/device tests pass. Errors: channel-last/channel-first mismatch, inconsistent sample rate, fitting scaler before split. |
| 7. Adaptive fusion | Implement source equation and mask; encoders pass | Add `ml/src/fusion/adaptive_fusion.py`; masked attention, normalized weighted embedding; unit tests for all non-empty masks | `uv run --project ml pytest tests/unit/test_fusion.py` | Weights sum to one over available modalities; unavailable embeddings have no effect; all-zero mask rejected. Done when every mask test passes. Errors: softmax before masking, denominator zero, null silently encoded as a modality. |
| 8. Risk prediction | Map fused representation to an explicitly named endpoint; valid masks defined | Add `ml/src/models/predictor.py`, `ml/src/inference.py`; PyTorch classifier or fitted baseline; use `BCEWithLogitsLoss` for binary endpoint | `uv run --project ml pytest tests/unit/test_predictor.py` | Actual logit/probability plus endpoint and model version. Done when inference matches a direct model call and rejects unsupported inputs. Errors: calling proxy probability “clinical risk,” arbitrary clinical thresholds, hardcoded result. |
| 9. Confidence / uncertainty (Phase 2) | Add only after held-out predictions and adequate calibration samples | Add `ml/src/calibration/`, held-out sigmoid/temperature scaling, Brier/ECE/reliability plot; sklearn | `uv run --project ml python -m ml.src.evaluation.calibration` | Calibration artifact and plot tied to model/endpoint/split. Done when calibrator is fitted only on calibration data and UI labels status. Errors: calibrating on training/test leakage, presenting probability as confidence, overfit isotonic on tiny data. |
| 10. Recommendation engine | Keep deterministic suggestions separate from ML; rule sources approved | Add `backend/app/services/recommendations.py`, `docs/recommendation_rules.md`; versioned rules and tests | `uv run --project backend pytest tests/unit/test_recommendations.py` | Rule IDs/version/evidence/trigger fields returned. Done when no rule prescribes medication and missing modalities are explicit. Errors: invented clinical cutoffs, unsupported guideline claim, OCR candidate treated as confirmed. |
| 11. Backend API | Expose validated services; Python pipeline functions already callable | Add FastAPI routes/schemas/security/repositories and `/health`, `/model/info`, assessments, uploads, prediction/history; TestClient | `Set-Location backend`; `uv run fastapi dev app/main.py`; from repository root run `uv run --project backend pytest tests/api` | OpenAPI and working routes with auth/errors. Done when ownership and malformed upload tests pass. Errors: blocking async route, CORS wildcard, raw exception/PHI logged, train model on request. |
| 12. Database | Persist owner-scoped histories/model versions; API schema frozen | Add `supabase/migrations/0001_initial_schema.sql`, DB models/repositories, private bucket and RLS tests; PostgreSQL/Supabase | `supabase start`; `supabase db reset`; `supabase test db` | Clean migration, tables, RLS pass. Done when user A cannot read/write user B records. Errors: missing grants/RLS policy, service key in browser, public upload bucket, non-idempotent schema drift. |
| 13. Frontend | Build only against stable API/schema; API docs available | Add login/dashboard/patient/form/upload/result/history feature components; React, TS, Tailwind, Recharts, RHF/Zod | `Set-Location frontend`; `npm install`; `npm run build`; `npm run dev` | Static build and required pages/states. Done when missing/error/review flows and disclaimer render. Errors: `VITE_` secret exposure, UI-only validation, charting incompatible endpoints. |
| 14. Integration | Connect browser, API, model, DB, private files | Add API client, auth token handling, assessment orchestrator and integration/e2e tests | `uv run --project backend pytest tests/integration`; `npm --prefix frontend run test:e2e` | Synthetic assessment lifecycle saved and reloaded. Done when prediction JSON agrees with persisted history. Errors: stale model artifact, mismatched schema version, CORS, upload race. |
| 15. Testing | Verify expected and adversarial paths before evaluation | Add unit/API/model/browser tests, malformed PDF/ECG, no-modality, duplicate patient, auth and RLS cases | `uv run --project ml pytest tests/unit`; `uv run --project backend pytest tests/api tests/integration`; `npm --prefix frontend test`; `npm --prefix frontend run build` | All tests pass with test summary. Done when failures are resolved or documented as blocker. Errors: tests use production DB, randomized flaky fixtures, testing only happy path. |
| 16. Evaluation | Freeze experiment protocol and report actual evidence | Add `ml/src/evaluation/`, mask matrix, baseline comparison, calibration/ablation plots, `docs/experiment_results.md` | `uv run --project ml python -m ml.src.evaluation.run_all` | Metrics and plots generated from locked splits with counts. Done when every unsupported modality row says not evaluable. Errors: test-tuning, unpaired fusion claims, accuracy-only report, fabricated expected scores. |
| 17. Deployment | Publish only demo-safe, reproducible services; integration tests pass | Add `backend/Dockerfile`, `.dockerignore`, provider config, production settings, CORS/health; Vercel, Render, Supabase | `docker build -f backend/Dockerfile .`; provider deploy from GitHub; `Invoke-RestMethod https://<api>/health` | HTTPS frontend/API, healthy model, DB/auth/storage connections. Done when authenticated synthetic end-to-end test passes and no raw data is deployed. Errors: model exceeds memory, free-tier sleep, wrong API URL/CORS, public bucket. |
| 18. Documentation / demo | Make work reproducible and scientifically honest; deployment stable | Update `README.md`, `docs/model_card.md`, dataset cards, API docs, screenshots and demo script | `git status --short`; `git diff --check`; rehearse both complete-input and missing-ECG cases | A reviewer can reproduce setup and distinguish real experiment from synthetic UI demo. Done when commands work on a clean clone and claims match evidence. Errors: stale screenshots, missing license attribution, unlabeled synthetic data, claiming diagnosis. |

The detailed implementation guidance and code for the baseline through fusion follows this roadmap.

### 10.1 Phase 1: establish the tabular baseline

**What:** data audit → patient-level/stratified split → preprocessing pipeline → XGBoost classifier → probability and honest endpoint name.  
**Why:** gives a working, interpretable comparator before neural fusion.  
**Files:** `ml/src/data/load_uci.py`, `ml/src/models/train_tabular.py`, `models/metadata/uci-baseline.json`, tests below.  
**Install:**

```powershell
uv init ml
Set-Location ml
uv add pandas numpy scikit-learn xgboost joblib ucimlrepo
uv add --dev pytest
```

Save as `ml/src/models/train_tabular.py` (create the parent folders). This is a complete small baseline script. It uses a stratified holdout for demonstration; final reporting should add repeated stratified CV and confidence intervals, and should not present the holdout score as stable clinical performance.

```python
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
from ucimlrepo import fetch_ucirepo


RANDOM_STATE = 42
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    dataset = fetch_ucirepo(id=45)
    features = dataset.data.features.copy()
    target = dataset.data.targets.iloc[:, 0]

    # UCI marks missing values in some source columns; coerce those to NaN.
    features = features.replace("?", np.nan)
    for column in features.columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    target = pd.to_numeric(target, errors="coerce")
    valid = target.notna()
    features = features.loc[valid].reset_index(drop=True)
    # UCI num=0 means <50% narrowing; num 1..4 means >50% narrowing.
    labels = (target.loc[valid].astype(int) > 0).astype(int).reset_index(drop=True)
    return features, labels


def build_pipeline(features: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    categorical = [column for column in CATEGORICAL if column in features.columns]
    numeric = [column for column in features.columns if column not in categorical]

    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    scale_pos_weight = negatives / max(positives, 1)
    classifier = XGBClassifier(
        n_estimators=250,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def main() -> None:
    features, labels = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    model = build_pipeline(x_train, y_train)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "endpoint": "uci_num_gt_0_angiographic_disease_presence_proxy",
        "not_a_clinical_risk_estimate": True,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "positive_rate_test": float(y_test.mean()),
        "accuracy_at_0_5": float(accuracy_score(y_test, predictions)),
        "f1_at_0_5": float(f1_score(y_test, predictions, zero_division=0)),
        "sensitivity_at_0_5": float(tp / max(tp + fn, 1)),
        "specificity_at_0_5": float(tn / max(tn + fp, 1)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities))
        if y_test.nunique() == 2
        else None,
        "split_seed": RANDOM_STATE,
    }

    artifact_dir = Path("../models/artifacts")
    metadata_dir = Path("../models/metadata")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / "uci_tabular_baseline.joblib")
    (metadata_dir / "uci-baseline.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
```

Run from `project-root/ml` after making `src` an importable package if later code imports it:

```powershell
uv run python src/models/train_tabular.py
```

Expected output: JSON metrics and a fitted sklearn/XGBoost pipeline plus metadata under `models/`. The actual scores are data/run dependent; do not paste expected invented numbers into the report. Add repeated stratified CV before choosing/tuning a final model. Use `CalibratedClassifierCV` or a held-out calibration set only after a train/validation/test design is frozen.

**Test:** run twice and check stable split/metrics; inspect target counts; verify every preprocessing transformer is inside the pipeline; unit-test the label conversion with target values 0, 1 and missing. Do not tune on `x_test`.

### Feature and preprocessing contract

- Keep UCI variables and units as documented; distinguish measured values from coded categories. Don't call `restecg` a waveform.
- Categorical tree inputs can be one-hot encoded for reproducible baseline behavior; the neural encoders use a matching documented representation.
- Scaling is unnecessary for boosted trees but useful for MLPs. Fit a `StandardScaler` only on train data inside a pipeline.
- A lab vector should carry value, unit-normalized value, observed flag, and optionally source/review metadata. Do not feed OCR confidence as a clinical feature by accident.
- Model input schema includes a version; reject unknown feature names or impossible ranges rather than silently reordering values.

### 10.2 Blood report OCR starter

The service should first extract digital PDF text with pypdf; if a page is scanned, render locally with pypdfium2 and OCR it. Below is a small candidate parser for a controlled English-language demo. It intentionally returns `review_required=True` for every extracted value. It is not a general medical-report parser, does not infer normality, and must not be used to make a prediction until the user confirms values/units. pypdf is BSD-3-Clause; pypdfium2 is Apache-2.0/BSD-3-Clause and bundles PDFium components with additional license notices. Retain the notices applicable to the exact installed build. Tesseract must be installed separately and available on `PATH`.

Install for this example:

```powershell
uv add --project backend pypdf pypdfium2 pytesseract pillow
```

Create `backend/app/services/ocr_pipeline.py`:

```python
from __future__ import annotations

import io
import re
from typing import Any

import pypdfium2 as pdfium
from pypdf import PdfReader
import pytesseract
from PIL import Image
from pytesseract import Output


MAX_PAGES = 5
ALIASES = {
  "total_cholesterol": r"total cholesterol|cholesterol total|total chol",
  "ldl": r"\bldl(?: cholesterol)?\b",
  "hdl": r"\bhdl(?: cholesterol)?\b",
  "triglycerides": r"triglycerides?|\btg\b",
  "glucose": r"fasting glucose|\bglucose\b|\bglu\b",
  "hba1c": r"\bhba1c\b|\ba1c\b|glycated hemoglobin",
  "crp": r"high[- ]sensitivity crp|c-reactive protein|\bcrp\b",
}
LINE_RE = re.compile(
  r"(?P<name>.+?)\s*[:|]?\s*(?P<value>\d{1,4}(?:[.,]\d{1,3})?)"
  r"\s*(?P<unit>mg/dl|mmol/l|mg/l|%|mmol/mol)(?![a-z])",
  re.IGNORECASE,
)


def _ocr_image(image: Image.Image) -> tuple[str, float | None]:
  data = pytesseract.image_to_data(
    image.convert("RGB"), lang="eng", config="--psm 6", output_type=Output.DICT
  )
  tokens: list[str] = []
  confidences: list[float] = []
  for token, raw_conf in zip(data["text"], data["conf"]):
    token = token.strip()
    try:
      confidence = float(raw_conf)
    except (TypeError, ValueError):
      continue
    if token and confidence >= 0:
      tokens.append(token)
      confidences.append(confidence / 100.0)
  if not tokens:
    return "", None
  return " ".join(tokens), sum(confidences) / len(confidences)


def extract_text(payload: bytes, filename: str) -> tuple[str, float | None]:
  if not payload or len(payload) > 10 * 1024 * 1024:
    raise ValueError("file is empty or exceeds the 10 MB demo limit")
  if payload.startswith(b"%PDF-"):
    reader = PdfReader(io.BytesIO(payload), strict=True)
    if reader.is_encrypted:
      raise ValueError("encrypted PDFs are not supported by the demo")
    if len(reader.pages) > MAX_PAGES:
      raise ValueError(f"PDF exceeds the {MAX_PAGES}-page demo limit")
    page_text: list[str] = []
    page_confidence: list[float] = []
    pdf_document = pdfium.PdfDocument(payload)
    for page_index, page in enumerate(reader.pages):
      text = (page.extract_text() or "").strip()
      if text:
        page_text.append(text)
        continue
      bitmap = pdf_document[page_index].render(scale=200 / 72)
      image = bitmap.to_pil()
      text, confidence = _ocr_image(image)
      if text:
        page_text.append(text)
      if confidence is not None:
        page_confidence.append(confidence)
    pdf_document.close()
    confidence = (
      sum(page_confidence) / len(page_confidence) if page_confidence else None
    )
    return "\n".join(page_text), confidence

  if filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
    image = Image.open(io.BytesIO(payload))
    return _ocr_image(image)
  raise ValueError("supported demo inputs are PDF, PNG, JPEG, or TIFF")


def _canonical_value(analyte: str, value: float, unit: str) -> tuple[float, str] | None:
  normalized_unit = unit.lower().replace(" ", "")
  lipid = {"total_cholesterol", "ldl", "hdl"}
  if analyte in lipid:
    if normalized_unit == "mg/dl":
      return value, "mg/dL"
    if normalized_unit == "mmol/l":
      return value / 0.02586, "mg/dL"
  if analyte == "triglycerides":
    if normalized_unit == "mg/dl":
      return value, "mg/dL"
    if normalized_unit == "mmol/l":
      return value / 0.01129, "mg/dL"
  if analyte == "glucose":
    if normalized_unit == "mg/dl":
      return value, "mg/dL"
    if normalized_unit == "mmol/l":
      return value / 0.0555, "mg/dL"
  if analyte == "hba1c" and normalized_unit == "%":
    return value, "%"
  if analyte == "crp" and normalized_unit == "mg/l":
    return value, "mg/L"
  return None


def parse_candidates(text: str, ocr_confidence: float | None) -> list[dict[str, Any]]:
  results: list[dict[str, Any]] = []
  for line in text.splitlines():
    line = line.strip()
    match = LINE_RE.search(line)
    if not match:
      continue
    analyte = next(
      (
        name
        for name, alias_pattern in ALIASES.items()
        if re.search(alias_pattern, match.group("name"), re.IGNORECASE)
      ),
      None,
    )
    if analyte is None:
      continue
    value = float(match.group("value").replace(",", "."))
    converted = _canonical_value(analyte, value, match.group("unit"))
    results.append(
      {
        "analyte": analyte,
        "value": converted[0] if converted else value,
        "unit": converted[1] if converted else match.group("unit"),
        "original_value": value,
        "original_unit": match.group("unit"),
        "source_text": line,
        "ocr_confidence": ocr_confidence,
        "normalization_supported": converted is not None,
        "review_required": True,
      }
    )
  return results
```

**Synthetic test fixture only; not real clinical evidence.** Sample text:

```text
SYNTHETIC TEST FIXTURE - NOT PATIENT DATA
Total Cholesterol: 200 mg/dL
LDL Cholesterol: 120 mg/dL
HDL: 45 mg/dL
Triglycerides: 150 mg/dL
Fasting Glucose: 100 mg/dL
HbA1c: 5.5 %
CRP: 2.0 mg/L
```

Illustrative parser output (actual confidence comes from Tesseract at runtime):

```json
{
  "state": "needs_review",
  "candidates": [
    {"analyte": "total_cholesterol", "value": 200.0, "unit": "mg/dL", "original_value": 200.0, "original_unit": "mg/dL", "source_text": "Total Cholesterol: 200 mg/dL", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "ldl", "value": 120.0, "unit": "mg/dL", "original_value": 120.0, "original_unit": "mg/dL", "source_text": "LDL Cholesterol: 120 mg/dL", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "hdl", "value": 45.0, "unit": "mg/dL", "original_value": 45.0, "original_unit": "mg/dL", "source_text": "HDL: 45 mg/dL", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "triglycerides", "value": 150.0, "unit": "mg/dL", "original_value": 150.0, "original_unit": "mg/dL", "source_text": "Triglycerides: 150 mg/dL", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "glucose", "value": 100.0, "unit": "mg/dL", "original_value": 100.0, "original_unit": "mg/dL", "source_text": "Fasting Glucose: 100 mg/dL", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "hba1c", "value": 5.5, "unit": "%", "original_value": 5.5, "original_unit": "%", "source_text": "HbA1c: 5.5 %", "ocr_confidence": null, "normalization_supported": true, "review_required": true},
    {"analyte": "crp", "value": 2.0, "unit": "mg/L", "original_value": 2.0, "original_unit": "mg/L", "source_text": "CRP: 2.0 mg/L", "ocr_confidence": null, "normalization_supported": true, "review_required": true}
  ]
}
```

Production-like error cases: close a corrupt PDF in a controlled exception boundary, reject encrypted/over-page documents, return `needs_review` for empty/unreadable pages, preserve source and original units, and never log the full text. If an OCR value is ambiguous or unsupported (e.g. HbA1c in mmol/mol in this starter), do not convert or use it until a reviewed conversion is added with an authoritative unit source and tests.

### 10.3 ECG preprocessing and encoder starter

PTB-XL supplies 10-second 12-lead WFDB records and low-resolution 100 Hz (`filename_lr`) and high-resolution 500 Hz (`filename_hr`) paths. For a student CPU experiment, choose the documented 100 Hz files and official `strat_fold` grouping. Do not filter or resample in the baseline loader; preserve the WFDB physical units and metadata. Add filtering/resampling only as a separately justified, versioned experiment. The following supports PTB-XL's low-resolution records, not arbitrary ECG files:

```python
# ml/src/preprocessing/ecg.py
from pathlib import Path

import numpy as np
import wfdb


EXPECTED_LEADS = 12
EXPECTED_RATE_HZ = 100
EXPECTED_SAMPLES = 10 * EXPECTED_RATE_HZ


def load_ptbxl_100hz(data_root: Path, relative_record_path: str) -> np.ndarray:
  """Load one metadata-listed PTB-XL low-rate WFDB record as (12, 1000)."""
  record_path = (data_root / relative_record_path).resolve()
  root = data_root.resolve()
  if root not in record_path.parents:
    raise ValueError("record path escapes the PTB-XL directory")

  record = wfdb.rdrecord(str(record_path))
  signal = np.asarray(record.p_signal, dtype=np.float32)
  if record.fs != EXPECTED_RATE_HZ:
    raise ValueError(f"expected {EXPECTED_RATE_HZ} Hz, got {record.fs}")
  if signal.ndim != 2 or signal.shape[1] != EXPECTED_LEADS:
    raise ValueError(f"expected time x {EXPECTED_LEADS} leads, got {signal.shape}")
  if signal.shape[0] != EXPECTED_SAMPLES:
    raise ValueError(f"expected {EXPECTED_SAMPLES} samples, got {signal.shape[0]}")
  if not np.isfinite(signal).all():
    raise ValueError("ECG contains NaN or infinite samples")

  # PyTorch Conv1d uses (channels, time); no filtering or normalization here.
  return np.ascontiguousarray(signal.T)
```

Train normalization statistics from training patients only if normalization is used; persist per-lead means/stds in the model metadata and apply unchanged at inference. Use `wfdb.rdrecord` with the CSV's official `filename_lr`; do not parse raw `.dat` bytes yourself. Unit-test wrong rate, non-12-lead data, short records, NaN, and path traversal. The native PTB-XL label task is diagnostic statements/superclasses, so ECG-only metrics do not establish the fusion endpoint.

```python
# ml/src/models/ecg_encoder.py
import torch
from torch import nn


class ECGEncoder(nn.Module):
  """Small 12-lead, 100-Hz, 10-second encoder. Input: (B, 12, 1000)."""

  def __init__(self, embedding_dim: int = 32) -> None:
    super().__init__()
    self.features = nn.Sequential(
      nn.Conv1d(12, 16, kernel_size=9, stride=2, padding=4),
      nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
      nn.Conv1d(16, 32, kernel_size=7, stride=1, padding=3),
      nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
      nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
      nn.BatchNorm1d(64), nn.ReLU(),
      nn.AdaptiveAvgPool1d(1),
    )
    self.projection = nn.Sequential(nn.Flatten(), nn.Linear(64, embedding_dim), nn.ReLU())

  def forward(self, signal: torch.Tensor) -> torch.Tensor:
    if signal.ndim != 3 or signal.shape[1:] != (12, 1000):
      raise ValueError("expected ECG tensor shape (batch, 12, 1000)")
    return self.projection(self.features(signal))
```

Train this encoder on the PTB-XL diagnostic task with the official patient-level folds, an appropriate multi-label target/loss for the chosen label set, and class imbalance handling inside training only. Keep the ECG-only model and fusion endpoint/version distinct. Check shapes with a synthetic zero/one tensor only; synthetic signals must never be reported as test-set evidence.

### 10.4 Separate modality training

**Patient encoder:** 2-layer MLP, `Linear(input_dim,64) -> ReLU -> Dropout(0.1) -> Linear(64,32) -> ReLU`; standardized continuous inputs, categorical one-hot/embedding inputs.  
**Blood encoder:** same modest MLP, 7 proposed lab measurements (TC, LDL, HDL, triglycerides, glucose, HbA1c, CRP), each with a validity/missingness indicator; normalized units and training-only scaling. The list comes from the request, not the architecture excerpt.  
**ECG encoder:** small 1D CNN on `(batch, 12 leads, 1000 samples)` for PTB-XL 100 Hz or `(batch,12,5000)` for 500 Hz. Decide one frequency for the experiment and use correctly resampled signals if you choose resampling; do not mix arrays with unknown rates. Three Conv1d/BatchNorm/ReLU/MaxPool blocks, adaptive average pooling, Linear to 32. Use a multi-label classification head for PTB-XL diagnostic statement targets; this is a separate task and cannot be copied as the final fusion endpoint.  
**Training:** cross entropy/BCE appropriate to the target; use a validation split, early stopping, seeds, class weights and saved preprocessing/model metadata. Test patient-only on the tabular cohort, ECG-only on PTB-XL. There is no valid blood-only supervised experiment without labeled patient-aligned blood data.

Save PyTorch state dicts (`.pt`) plus JSON metadata: input columns, channel/lead order, sampling rate, units, preprocessing version, dimensions, endpoint, training source/version/checksum, split/fold IDs, metrics, and Git commit. Never save a model without its data provenance.

---

## 11. Adaptive Fusion Implementation

For modalities $m \in \{p,b,e\}$, let $a_m \in \{0,1\}$ mark patient, blood, and ECG availability; $E_m \in \mathbb{R}^{d}$ be each encoder output; and $w_m \ge 0$ be its learned attention weight. The supplied equation is:

$$
F = \frac{\sum_m a_m w_m E_m}{\sum_m a_m w_m}
$$

This is a weighted average over modalities actually present. The mask removes an unavailable modality from both the numerator and denominator. If every availability bit is zero, the denominator is zero and the request must be rejected; do not return a default prediction. With softmax weights over only available modalities, the weights sum to one, so $F$ is directly a weighted sum.

**Important distinction:** imputation happens inside an available modality to handle a missing field; the modality availability mask says whether the whole modality exists/is usable. Missing cholesterol does not mean the blood report is missing if other confirmed analytes exist; specify field-level and modality-level missingness separately.

Create `ml/src/fusion/adaptive_fusion.py`:

```python
from __future__ import annotations

import torch
from torch import nn


class AdaptiveFusion(nn.Module):
    """Mask-aware attention fusion for patient, blood, and ECG embeddings."""

    def __init__(self, embedding_dim: int = 32, attention_dim: int = 16) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(embedding_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1, bias=False),
        )

    def forward(
        self,
        patient_embedding: torch.Tensor,
        blood_embedding: torch.Tensor,
        ecg_embedding: torch.Tensor,
        availability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = torch.stack(
            [patient_embedding, blood_embedding, ecg_embedding], dim=1
        )  # (batch, 3, dimension)
        mask = availability.to(device=embeddings.device, dtype=torch.bool)

        if mask.ndim != 2 or mask.shape != embeddings.shape[:2]:
            raise ValueError("availability must have shape (batch, 3)")
        if not torch.all(mask.any(dim=1)):
            raise ValueError("each row must contain at least one available modality")

        scores = self.score(embeddings).squeeze(-1)  # (batch, 3)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(embeddings * weights.unsqueeze(-1), dim=1)
        return fused, weights


class AdaptiveRiskModel(nn.Module):
    def __init__(self, embedding_dim: int = 32) -> None:
        super().__init__()
        self.fusion = AdaptiveFusion(embedding_dim)
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        patient_embedding: torch.Tensor,
        blood_embedding: torch.Tensor,
        ecg_embedding: torch.Tensor,
        availability: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused, weights = self.fusion(
            patient_embedding, blood_embedding, ecg_embedding, availability
        )
        logit = self.head(fused).squeeze(-1)
        return logit, fused, weights
```

For unavailable inputs, call the modality encoder only for present payloads and supply a shape-correct placeholder embedding; the mask guarantees its score is excluded. Prefer an implementation that encodes only available rows for efficiency. Never encode a missing value as a supposedly normal report or a flat “normal” ECG.

```python
# tests/unit/test_fusion.py
import pytest
import torch

from ml.src.fusion.adaptive_fusion import AdaptiveFusion


def test_patient_only_weight_is_one():
    batch = torch.randn(1, 32)
    absent = torch.randn(1, 32)
    fusion = AdaptiveFusion()
    fused, weights = fusion(batch, absent, absent, torch.tensor([[1, 0, 0]]))
    assert torch.allclose(weights, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6)
    assert torch.allclose(fused, batch, atol=1e-6)


def test_unavailable_embedding_has_no_effect():
    patient = torch.randn(1, 32)
    blood = torch.randn(1, 32)
    ecg_a = torch.randn(1, 32)
    ecg_b = torch.randn(1, 32) * 1000
    fusion = AdaptiveFusion()
    mask = torch.tensor([[1, 1, 0]])
    fused_a, _ = fusion(patient, blood, ecg_a, mask)
    fused_b, _ = fusion(patient, blood, ecg_b, mask)
    assert torch.allclose(fused_a, fused_b, atol=1e-6)


def test_all_unavailable_rejected():
    values = torch.zeros(2, 32)
    with pytest.raises(ValueError):
        AdaptiveFusion()(values, values, values, torch.zeros(2, 3))
```

For explanation/debug logging store `availability=[1,0,1]`, normalized attention weights (if permitted), quality flags, model version and preprocessing version. Attention weights are model internals, not automatically faithful feature explanations.

### Mask examples

| Case | Mask `[patient,blood,ECG]` | Expected behavior |
|---|---:|---|
| Patient only | `[1,0,0]` | Patient embedding receives weight 1 |
| Patient + blood | `[1,1,0]` | ECG score is masked; normalize attention across P/B |
| Patient + ECG | `[1,0,1]` | Blood score is masked; normalize across P/ECG |
| All modalities | `[1,1,1]` | Normalize across all three |
| Blood unavailable | `[1,0,1]` or `[1,0,0]` | Mask blood; missing is not normal |
| ECG unavailable | `[1,1,0]` or `[1,0,0]` | Mask ECG; missing is not a normal tracing |
| Patient absent | `[0,1,1]` | Mathematical implementation supports it; serve only if trained/evaluated for that mask |
| All absent | `[0,0,0]` | Reject with validation error |

---

## 12. Missing-Modality Training

**Prerequisite:** aligned labelled records containing the modalities being masked. Without that, train/evaluate only what data supports. For a student experiment, keep patient present in all training rows if that is the intended minimum data contract; also unit-test non-empty masks that omit patient, but do not claim those conditions are empirically supported unless trained/evaluated.

### Training recipe

1. Split by person first; preserve a locked test set.
2. For each training batch, sample one *valid non-empty* mask. For an MVP with patient required, sample among `[1,0,0]`, `[1,1,0]`, `[1,0,1]`, `[1,1,1]` with probabilities 0.25 each. Adjust to measured/expected deployment availability, document it, and keep the test distribution separate.
3. Apply the mask to available encodings before fusion. Do not erase labels or alter another person's modalities.
4. Compute the same endpoint loss for every sample: `BCEWithLogitsLoss` for binary labels, with a training-only class weight if needed.
5. Optimize all encoders, fusion scorer, and prediction head end-to-end on paired data. For pretrained/frozen encoders, document exactly which layers were updated.
6. At validation/test, evaluate each mask separately and report counts and confidence intervals. Never use test results to choose masks, thresholds, or hyperparameters.

```python
import torch

VALID_PATIENT_REQUIRED_MASKS = torch.tensor(
    [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]], dtype=torch.float32
)


def sample_masks(batch_size: int, device: torch.device) -> torch.Tensor:
    choices = torch.randint(0, len(VALID_PATIENT_REQUIRED_MASKS), (batch_size,))
    return VALID_PATIENT_REQUIRED_MASKS[choices].to(device)


# In a train step, only use this with paired modalities and a shared label:
# mask = sample_masks(patient.shape[0], patient.device)
# logits, _, weights = model(patient, blood, ecg, mask)
# loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
# optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
```

### Evaluation matrix

Produce a CSV with one row per model × available mask, not one combined score:

| Available modalities | N | AUROC (95% CI) | Sensitivity | Specificity | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Patient | | | | | | | |
| Patient + blood | | | | | | | |
| Patient + ECG | | | | | | | |
| Patient + blood + ECG | | | | | | | |

This matrix tests the actual contribution: whether the system remains useful as inputs are absent, and what performance/reliability trade-off is paid for each missing modality. If a dataset has no real paired blood/ECG inputs, mark these rows **not evaluable**, not blank-to-zero and not synthetic performance.

---

## 13. Confidence and Uncertainty

Phase 2 should show separate quantities:

- **Endpoint probability:** estimated probability of the explicitly named dataset endpoint (not general health risk).
- **Calibration:** whether predictions near 0.8 correspond to about 80% positives on held-out observations from the same target population.
- **Uncertainty/reliability:** model/data limitations, missing modalities, low OCR quality, out-of-distribution inputs, or model disagreement. Do not relabel `p=0.89` as “89% confidence.”

### Practical choice

Start with post-hoc probability calibration (binary Platt/sigmoid on a held-out calibration set; temperature scaling if logits and a multiclass neural head are used). Track Brier score and Expected Calibration Error with declared bins, plus a reliability diagram. Do not use training predictions to fit the calibrator. Isotonic calibration can overfit on small datasets; on UCI-sized data, favor sigmoid or report calibration as exploratory.

**ECE:** for bins $B_k$, `ECE = sum_k (|B_k|/N) * |accuracy(B_k) - confidence(B_k)|`. State binning and sample count; ECE is unstable with small test sets. Brier score is a proper probability score but combines calibration and discrimination, so it does not measure calibration alone.

**Confidence estimate for this project:** MVP: display a learned probability and a descriptive reliability badge derived from measured held-out calibration, sample support and input quality; no hand-written numeric “confidence percent.” Phase 2 may add a small deep ensemble or Monte Carlo dropout and report prediction spread as uncertainty, after calibration. Missing modalities should reduce evidence/support status; do not multiply the probability by a hand-picked “confidence factor.”

Example response/UI values such as `probability: 0.89` and `confidence: 0.72` are placeholders only. Never hardcode these values. If the model cannot substantiate a calibrated probability, label the output “uncalibrated model score.”

---

## 14. Explainable AI

### Tabular model

Use SHAP `TreeExplainer` on the fitted XGBoost pipeline's transformed features. Keep the background data from training only. Provide:

- Global summary (mean absolute contributions) for the training/validation cohort.
- Per-assessment top positive/negative feature contributions relative to the model baseline.
- Original feature names and units after mapping one-hot columns back to readable labels.
- A prominent note: contribution explains model behavior, not causation, medical importance, or a treatment recommendation.

API response shape:

```json
{
  "explanation": {
    "method": "shap_tree_explainer",
    "baseline_value": 0.42,
    "features": [
      {"feature": "age", "value": 58, "unit": "years", "contribution": 0.08},
      {"feature": "serum_cholesterol", "value": 220, "unit": "mg/dL", "contribution": 0.03}
    ],
    "caveat": "Associations in this model are not causal explanations."
  }
}
```

Those numbers are illustrative schema only. Calculate them from the actual fitted model and request.

### ECG

A waveform saliency plot or leave-one-lead/segment-out perturbation may show which parts of the input affect the network score. It is not a clinically validated interpretation of a waveform. Record the method, lead order, sampling rate, scale/color limits and baseline. Do not label regions as “ischemia” unless a validated model/task supports that output and the evaluation establishes it.

---

## 15. Recommendation Engine

Keep prediction separate from deterministic suggestions. Use versioned rules that can only consume a confirmed input flag, the explicit endpoint category, and modality availability. Do not generate drug/dose advice.

Example rule contracts:

| Condition | Safe prototype output |
|---|---|
| Model endpoint category is elevated under the project-defined demonstration display rule | “Review the model output and supporting inputs; this prototype is not a diagnosis.” |
| Blood report is missing | “Blood report unavailable; this assessment did not use blood measurements.” |
| OCR value has low confidence or was not confirmed | “Value needs review; it was excluded from prediction.” |
| Confirmed lab is outside the reference interval printed by that report | “Reported value is outside the source document’s stated reference interval; verify with a qualified clinician.” |
| ECG is absent or failed quality checks | “ECG unavailable/invalid; no ECG signal was used.” |

Reference intervals differ by assay, age, sex, lab and context. Store the source lab's range and provenance, and require clinical review. Do not put universal thresholds for blood pressure, lipid treatment, risk, or urgency into code unless the project report provides an authoritative guideline and scope. `recommendations.py` should return `{rule_id, rule_version, text, evidence_source, triggering_fields, disclaimer}` and have unit tests for each rule. Suggestions must not be autonomous diagnosis or treatment.

---

## 16. Backend

### API contract

Prefix all routes `/api/v1`. Authenticate with a Supabase access token in `Authorization: Bearer ...`; FastAPI verifies issuer/signature/expiry and enforces record ownership. Frontend never talks directly to protected assessment tables.

| Endpoint | Input/output | Validation and errors |
|---|---|---|
| `POST /patients` | demographic/minimal registration fields → patient id | Reject duplicate under owner-defined identifier; never use a name as public ID |
| `GET /patients/{id}` | id → patient summary | `401` unauthenticated, `404` absent/not owned |
| `POST /assessments` | patient id + fields + optional availability declaration → draft assessment id | Verify patient ownership; missing data remains null; `422` schema/range failure |
| `POST /assessments/{id}/blood-report` | multipart PDF/JPEG/PNG → OCR candidate state | MIME *and* magic-byte check, size/page limit, safe random name; `413` oversize, `415` unsupported, `422` corrupt |
| `POST /assessments/{id}/blood-report/confirm` | reviewed candidate values → structured report | Unit whitelist and value bounds; preserve raw OCR/source reference; don't predict before confirmation |
| `POST /assessments/{id}/ecg` | multipart WFDB/CSV supported-format upload + sample rate/lead order → quality status | Validate finite values, channels, sample count, units/rate; reject malformed or unsupported signals |
| `POST /assessments/{id}/predict` | assessment id → probability/category/mask/version/explanations/rules | Require at least one valid modality and trained endpoint/model compatibility; `409` no eligible model |
| `GET /assessments/{id}` | assessment, prediction and suggestions | Owner check |
| `GET /patients/{id}/history` | paginated assessment/prediction list | Owner check; avoid raw OCR/ECG in response |
| `GET /model/info` | endpoint, version, training-data summary, limitations | Public metadata only; no artifact paths/secrets |
| `GET /health` | process health and model readiness | No secret/config values returned |

### Request/response example

```json
POST /api/v1/assessments/{assessment_id}/predict
{
  "requested_endpoint": "uci_num_gt_0_angiographic_disease_presence_proxy"
}
```

```json
{
  "assessment_id": "9fb7...",
  "endpoint": "uci_num_gt_0_angiographic_disease_presence_proxy",
  "probability": 0.61,
  "probability_status": "uncalibrated_demo_score",
  "category": {"label": "Moderate", "basis": "project_demo_display_only"},
  "availability": {"patient": true, "blood": false, "ecg": false},
  "used_modalities": ["patient"],
  "missing_modalities": ["blood", "ecg"],
  "model": {"name": "adaptive-cdss", "version": "0.1.0", "preprocessing_version": "tabular-v1"},
  "explanation": null,
  "recommendations": [],
  "disclaimer": "Research prototype; not a diagnosis or clinically validated risk estimate."
}
```

All numeric values above are example placeholders, not expected model output. The API must return actual inference values or an error.

### Backend module layout and implementation order

1. `app/core/config.py`: `pydantic-settings`; load `DATABASE_URL`, CORS allowlist, private bucket name, max upload bytes, model path/version. Fail startup if required production settings are absent.
2. `app/core/security.py`: verify Supabase JWT against the current project's JWKS/issuer/audience and derive `user_id`; use a maintained JWT library, don't decode unsigned tokens.
3. `app/schemas/assessment.py`: Pydantic input/response models; `extra="forbid"`; numeric unit-bearing values.
4. `app/api/routes/`: thin endpoints only; use `Depends(current_user)` and a service layer.
5. `app/services/assessment.py`: validate completeness, detect modalities, run model, save one atomic prediction plus model version and audit data.
6. `app/services/ocr_pipeline.py`, `ecg_pipeline.py`, `recommendations.py`: separate, testable transformations.
7. `app/db/`: SQLAlchemy 2 session, models, repository functions; migrations own schema changes.
8. `app/main.py`: routers, startup model-load/readiness, CORS only for the exact frontend origin.

Training belongs under `ml/`, never in an API route. For small synchronous inference use normal `def` route handlers; if OCR or inference becomes long-running, return a job ID and run a queue/background worker rather than blocking a web request.

### Upload validation

Allow a small allowlist (PDF, PNG, JPEG; ECG CSV or WFDB only if explicitly supported); cap bytes/page count/sample count; verify magic bytes rather than trusting file extension; use random object names; never execute/parse uploads in a shell; use temporary files with cleanup; scan/parse in a restricted process; do not log extracted patient text. Render uploaded files privately, with expiring access if needed.

---

## 17. Database

### Tables and relationships

| Table | Purpose / key fields | Relationship/index |
|---|---|---|
| `profiles` (Supabase `auth.users` remains identity source) | `user_id`, role, created_at | PK/FK to auth user |
| `patients` | id, owner_user_id, pseudonymous external_ref, minimal demographics | owner → many assessments; unique `(owner_user_id, external_ref)` |
| `assessments` | id, patient_id, owner_user_id, created_by, status, created_at, modality mask, endpoint | patient → many assessments; index `(patient_id, created_at desc)` |
| `patient_vitals` | assessment_id, BP values, measurements/time/source | one-to-one assessment |
| `blood_reports` | assessment_id, private object key, OCR state, confirmed JSONB values/units/source, timestamps | one-to-one/attempts; index by assessment |
| `ecg_records` | assessment_id, private object key, sample rate, lead list, format, quality status | one-to-one/attempts |
| `risk_predictions` | assessment_id, endpoint, raw/calibrated probabilities, category basis, model version, mask, explanation JSONB | one-to-one per model run or many with `id`; index `(assessment_id, created_at)` |
| `recommendations` | prediction_id, rule ID/version, content/evidence reference | many-to-one prediction |
| `model_versions` | name/version, endpoint, training timestamp, dataset card/version/hash, preprocessing version, metrics JSONB, artifact checksum | referenced by prediction |

### Starter PostgreSQL schema

Save to `supabase/migrations/0001_initial_schema.sql`. It is a research-demo schema; test RLS policies before any deployment. Files themselves go in a private bucket, not in `bytea` columns.

```sql
create extension if not exists pgcrypto;

create table public.profiles (
  user_id uuid primary key references auth.users(id) on delete cascade,
  role text not null default 'doctor' check (role in ('doctor', 'admin')),
  created_at timestamptz not null default now()
);

create table public.patients (
  id uuid primary key default gen_random_uuid(),
  owner_user_id uuid not null references auth.users(id),
  external_ref text not null,
  display_label text,
  birth_year smallint check (birth_year between 1900 and 2100),
  sex_at_birth text,
  created_at timestamptz not null default now(),
  unique (owner_user_id, external_ref),
  unique (id, owner_user_id)
);

create table public.assessments (
  id uuid primary key default gen_random_uuid(),
  patient_id uuid not null,
  owner_user_id uuid not null references auth.users(id),
  created_by uuid not null references auth.users(id),
  status text not null default 'draft'
    check (status in ('draft', 'ready', 'predicted', 'failed')),
  endpoint text,
  availability jsonb not null default '{"patient": false, "blood": false, "ecg": false}'::jsonb,
  created_at timestamptz not null default now(),
  foreign key (patient_id, owner_user_id)
    references public.patients(id, owner_user_id) on delete cascade,
  unique (id, owner_user_id)
);
create index assessments_patient_created_idx
  on public.assessments(patient_id, created_at desc);

create table public.patient_vitals (
  assessment_id uuid primary key,
  owner_user_id uuid not null references auth.users(id),
  systolic_bp numeric check (systolic_bp between 40 and 300),
  diastolic_bp numeric check (diastolic_bp between 20 and 200),
  pulse_bpm numeric check (pulse_bpm between 20 and 300),
  measured_at timestamptz,
  source text,
  foreign key (assessment_id, owner_user_id)
    references public.assessments(id, owner_user_id) on delete cascade
);

create table public.blood_reports (
  id uuid primary key default gen_random_uuid(),
  assessment_id uuid not null,
  owner_user_id uuid not null references auth.users(id),
  object_key text not null,
  original_filename text,
  content_sha256 text,
  state text not null check (state in ('uploaded', 'needs_review', 'confirmed', 'rejected')),
  values_json jsonb not null default '{}'::jsonb,
  ocr_metadata jsonb not null default '{}'::jsonb,
  uploaded_at timestamptz not null default now(),
  confirmed_at timestamptz,
  foreign key (assessment_id, owner_user_id)
    references public.assessments(id, owner_user_id) on delete cascade
);
create index blood_reports_assessment_idx on public.blood_reports(assessment_id);

create table public.ecg_records (
  id uuid primary key default gen_random_uuid(),
  assessment_id uuid not null,
  owner_user_id uuid not null references auth.users(id),
  object_key text not null,
  format text not null,
  sample_rate_hz integer not null check (sample_rate_hz between 1 and 5000),
  lead_names text[] not null,
  quality_state text not null,
  metadata jsonb not null default '{}'::jsonb,
  uploaded_at timestamptz not null default now(),
  foreign key (assessment_id, owner_user_id)
    references public.assessments(id, owner_user_id) on delete cascade
);
create index ecg_records_assessment_idx on public.ecg_records(assessment_id);

create table public.model_versions (
  id uuid primary key default gen_random_uuid(),
  model_name text not null,
  version text not null,
  endpoint text not null,
  trained_at timestamptz,
  dataset_card text not null,
  dataset_version text not null,
  dataset_checksum text,
  preprocessing_version text not null,
  artifact_sha256 text,
  metrics jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  unique (model_name, version, endpoint)
);

create table public.risk_predictions (
  id uuid primary key default gen_random_uuid(),
  assessment_id uuid not null,
  owner_user_id uuid not null references auth.users(id),
  model_version_id uuid not null references public.model_versions(id),
  endpoint text not null,
  raw_probability double precision not null check (raw_probability between 0 and 1),
  calibrated_probability double precision check
    (calibrated_probability between 0 and 1),
  probability_status text not null,
  display_category text,
  category_basis text not null,
  availability jsonb not null,
  explanation jsonb,
  created_at timestamptz not null default now(),
  foreign key (assessment_id, owner_user_id)
    references public.assessments(id, owner_user_id) on delete cascade
);
create index risk_predictions_assessment_created_idx
  on public.risk_predictions(assessment_id, created_at desc);

create table public.recommendations (
  id uuid primary key default gen_random_uuid(),
  prediction_id uuid not null references public.risk_predictions(id) on delete cascade,
  owner_user_id uuid not null references auth.users(id),
  rule_id text not null,
  rule_version text not null,
  text text not null,
  evidence_source text,
  triggers jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);
create index recommendations_prediction_idx on public.recommendations(prediction_id);

-- Enable RLS and revoke broad client grants. Repeat an owner-scoped policy
-- set for every table that is exposed through the Supabase Data API.
alter table public.profiles enable row level security;
alter table public.patients enable row level security;
alter table public.assessments enable row level security;
alter table public.patient_vitals enable row level security;
alter table public.blood_reports enable row level security;
alter table public.ecg_records enable row level security;
alter table public.risk_predictions enable row level security;
alter table public.recommendations enable row level security;
alter table public.model_versions enable row level security;

revoke all on public.profiles, public.patients, public.assessments,
  public.patient_vitals, public.blood_reports, public.ecg_records,
  public.risk_predictions, public.recommendations, public.model_versions
  from anon, authenticated;
grant select, insert, update, delete on public.patients, public.assessments,
  public.patient_vitals, public.blood_reports, public.ecg_records,
  public.risk_predictions, public.recommendations to authenticated;
grant select on public.model_versions to authenticated;

drop policy if exists patients_owner_all on public.patients;
create policy patients_owner_all on public.patients for all to authenticated
  using ((select auth.uid()) = owner_user_id)
  with check ((select auth.uid()) = owner_user_id);

-- Apply the same owner_user_id policy to each child table, adjusting table name.
-- Example for assessments; duplicate for vitals, reports, ECG, predictions,
-- recommendations, and profiles with role-appropriate grants.
create policy assessments_owner_all on public.assessments for all to authenticated
  using ((select auth.uid()) = owner_user_id)
  with check ((select auth.uid()) = owner_user_id);
```

For the final version, make separate `SELECT`, `INSERT`, `UPDATE`, and `DELETE` policies per table, restrict `profiles` and model metadata appropriately, test allowed and denied users, and ensure Storage object policies use the same owner boundary. Supabase warns that policies do not remove grants; a `service_role`/secret key bypasses RLS and must remain server-side. The guide's policy example is a starting point, not proof that all tables are secure.

Patient history is append-oriented: each visit/assessment gets a new row; each prediction records model/version/mask. Correcting a value creates an auditable updated assessment or a new revision; do not overwrite a prior risk result without recording which model/data produced it.

---

## 18. Frontend

### Pages and component tree

```text
<App>
  <AuthGate>
    <DashboardLayout>
      <Navigation />
      <Routes>
        /login                   LoginPage
        /                        DashboardPage
        /patients/new            PatientRegistrationPage
        /patients/:id            PatientDetailsPage
        /patients/:id/history    PatientHistoryPage
        /assessments/new         AssessmentWizard
        /assessments/:id         AssessmentDetailsPage
        /assessments/:id/result  RiskResultPage
        /assessments/:id/explain ExplanationPanel
      </Routes>
    </DashboardLayout>
  </AuthGate>
</App>
```

Forms: React Hook Form + Zod for client validation; share field constraints where practical but treat FastAPI as authoritative. Upload widgets show accepted formats, limits, progress, parse status, review/confirm step, and delete/retry. Recharts history chart uses actual timestamped API JSON only; show endpoint/model version and do not connect unlike endpoints/models as one smooth comparable trend.

### Risk-result page must show

1. The exact modeled endpoint and whether probability is calibrated.
2. Project category, with basis label such as `demonstration only` if cutoffs are not clinically validated.
3. Probability value or “not available,” generated by the model.
4. Reliability/uncertainty only if computed by a documented method; never fixed mock percentage.
5. Modalities used and missing/invalid modalities, separately.
6. Top feature contributions with source values/units and method caveat.
7. Versioned recommendation rules, not generated treatment advice.
8. Input review/OCR confirmation status, date, model version, and a persistent research-prototype disclaimer.

### Build commands

```powershell
npm create vite@latest frontend -- --template react-ts
Set-Location frontend
npm install
npm install tailwindcss @tailwindcss/vite recharts react-hook-form zod @hookform/resolvers @tanstack/react-query react-router-dom
```

For Tailwind v4, add `tailwindcss()` plugin to `vite.config.ts` and `@import "tailwindcss";` in the CSS entry; follow the current [official Vite installation](https://tailwindcss.com/docs/installation/using-vite). Keep `VITE_API_BASE_URL` public (it is not a secret); never place private DB keys in any Vite variable. Test `npm run build` and `npm run dev`.

---

## 19. Integration

### End-to-end sequence

1. Doctor signs in through Supabase Auth; frontend obtains an access token.
2. Frontend calls `POST /api/v1/patients`; API verifies token and persists owner-scoped patient.
3. Form creates an assessment; backend normalizes it and stores missing fields as null plus field-level availability.
4. Optional report/ECG uploads go to FastAPI; files are validated then stored in a private bucket. The DB stores an opaque key and checksum, not a public URL.
5. OCR returns candidate values with source text/positions and confidence. A human confirms or rejects candidates. ECG pipeline verifies 12 leads/sampling rate/finite samples and returns quality flags.
6. `POST /predict` loads only model version matching endpoint/input schema; creates `[patient,blood,ecg]` mask from usable confirmed inputs.
7. Encoders run, masked fusion excludes absent modalities, head returns endpoint logit/probability; calibrator is applied only if matching and validated.
8. Explainability/rules run against the same confirmed values and model version; DB transaction saves prediction + recommendations.
9. API returns response contract; React renders it and refreshes patient history.

### Contract test

- Build an API fixture with a synthetic patient, synthetic report explicitly watermark-labeled, and synthetic ECG generated solely for UI/unit testing.
- Assert the JSON mask exactly matches the modalities used; omitted blood/ECG data must not appear among model inputs.
- Compare the API output with a direct call to the same loaded model/preprocessor in a test; reject mismatched model schema/version.
- Confirm file objects are private, ownership checks deny another user, and logs contain no uploaded text or token.

---

## 20. Testing

### Test layers

| Layer | Test cases / tool |
|---|---|
| Unit | `pytest`: tabular schema, missing value normalization, unit conversion, OCR analyte aliases, mask shapes/all-zero rejection, unavailable embedding invariance, ECG finite/rate/lead checks, recommendation rules |
| Model | `pytest`/evaluation script: AUROC where both classes present, sensitivity, specificity, F1, Brier, ECE, calibration plot, thresholds chosen only on validation |
| API integration | FastAPI `TestClient`/HTTPX with test DB: auth/ownership, create/confirm/upload/predict/history, upload error responses, DB transaction rollback |
| Frontend | Vitest + React Testing Library for forms/missing states, upload review, result disclaimer and failed API state |
| End-to-end | Playwright: login test user, register demo patient, create assessment, omit ECG, predict, inspect history; repeat with ECG upload fixture |
| Security | secret scan, dependency audit, RLS allow/deny tests, malformed-file and size limit, auth expiry, CORS, IDOR tests |

Install test tooling from the repository root and add matching scripts/config to `frontend/package.json` (`test`: `vitest run`; `test:e2e`: `playwright test`).

```powershell
uv add --project ml --dev pytest
uv add --project backend --dev pytest httpx
npm --prefix frontend install -D vitest jsdom @testing-library/react @testing-library/jest-dom @testing-library/user-event @playwright/test
npx --prefix frontend playwright install
```

Add `vitest.config.ts`, a test setup file importing `@testing-library/jest-dom/vitest`, and `playwright.config.ts`; keep browser tests against local synthetic data. If Supabase CLI is used, install it using the current [official CLI guide](https://supabase.com/docs/guides/cli) and never run RLS tests against the production project.

### Example focused tests

```python
# tests/unit/test_masking.py
import pytest
import torch
from ml.src.fusion.adaptive_fusion import AdaptiveFusion


def test_each_non_empty_mask_has_normalized_weights():
    embeddings = [torch.randn(7, 32) for _ in range(3)]
    masks = torch.tensor(
        [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1],
         [0, 1, 0], [0, 0, 1], [0, 1, 1]], dtype=torch.float32
    )
    _, weights = AdaptiveFusion()(*embeddings, masks)
    assert torch.allclose(weights.sum(dim=1), torch.ones(7), atol=1e-6)
    assert torch.all(weights[masks == 0] == 0)


def test_empty_mask_rejected():
    embeddings = [torch.zeros(1, 32) for _ in range(3)]
    with pytest.raises(ValueError):
        AdaptiveFusion()(*embeddings, torch.zeros(1, 3))
```

```python
# tests/integration/test_health_and_docs.py
from fastapi.testclient import TestClient
from backend.app.main import app


def test_health_and_openapi_are_available():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/assessments/{assessment_id}/predict" in schema["paths"]
```

Edge cases to implement explicitly: patient only, no blood, no ECG, OCR unreadable, uploaded PDF with no text, corrupted file, wrong ECG channel count, mismatched sample rate, NaN/Inf, out-of-schema field, extreme values, duplicate external reference, stale/unknown model version, auth denied, database unavailable, timeout, and all modalities absent. For a clinical prototype, avoid returning a prediction when input is out-of-contract; return a clear validation failure instead.

---

## 21. Evaluation

### Minimum research experiments

| Experiment | Model/data | Question it answers |
|---|---|---|
| 1. Patient-only baseline | UCI or properly licensed Framingham | How well does a reproducible tabular baseline predict its explicitly defined endpoint? |
| 2. Patient + blood | Only aligned cohort with same target | Does adding contemporaneous blood data change performance? UCI can only support limited overlapping blood-like fields, not a full panel |
| 3. Patient + ECG | Only aligned cohort/shared target | Does waveform data add information beyond form data? PTB-XL cannot be joined to UCI for this |
| 4. Patient + blood + ECG | True paired cohort | Does full fusion help when all are available? Mark unavailable if no aligned dataset |
| 5. Random missing modalities | Paired cohort; mask during train/eval | Does training mask dropout protect performance under absent modalities? |
| 6. Adaptive vs concatenation | Same patients, features, splits and tuning budget | Does learned masked weighting outperform simple zero/mask concatenation? |
| 7. Calibration | Held-out predictions; raw vs calibrated | Are probabilities reliable for the endpoint/population? Report Brier and calibration curve/ECE |
| 8. Ablation | Remove attention, encoders or dropout one at a time | Which model components account for measured differences? |

Use bootstrap intervals grouped by patient where appropriate. Report every mask's sample count and metrics; do not compare different datasets as if they were a controlled ablation. Compare baselines at the same split and endpoint. Threshold-dependent metrics must state which threshold and how it was selected. Include confusion matrices and calibration plots. Do not promise an expected AUROC.

### Dataset-specific experiment claim template

> On [dataset name, version] predicting [exact label and horizon], the [model/version] achieved [metric + confidence interval] on [held-out patient split]. The experiment does/does not include paired blood and ECG for the same participants. It is a retrospective benchmark, not clinical validation or evidence of patient benefit.

---

## 22. GitHub Workflow

### Repository start (from project root)

```powershell
git init --initial-branch=main
git add .
git status --short
git commit -m "chore: initialize project documentation"
git remote add origin https://github.com/<OWNER>/<REPO>.git
git push -u origin main
```

Create an empty GitHub repository first, with no README/license if you already created them locally. Enable secret scanning and Dependabot where available. Add branch protection for `main` after CI works.

### Feature branches / PRs

```powershell
git switch -c feat/tabular-baseline
git add ml tests docs
git commit -m "model: add UCI baseline pipeline"
git push -u origin feat/tabular-baseline
gh pr create --base main --head feat/tabular-baseline --title "Add tabular baseline" --body "Closes #<issue>"
```

Use one issue/branch per slice. Merge by PR only; CI should run Python tests, frontend build, and secret scanning. Branches: `main` is always deployable; short-lived `feat/*`, `fix/*`, `docs/*`, `model/*`, `test/*`. Tag reviewed releases:

```powershell
git switch main
git pull
git tag -a v0.1.0 -m "First reproducible prototype"
git push origin v0.1.0
gh release create v0.1.0 --title "v0.1.0" --notes "Prototype; non-clinical demo only."
```

Commit prefixes: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `model:`, `data:`, `chore:`. Never commit `.env` to “make deployment work.”

---

## 23. AI Coding Prompts

**Prefix for every prompt:** “Inspect the current repository, relevant files, tests and dependency versions first. Do not overwrite working code or restructure unrelated modules. Follow the existing architecture. Use exact paths. For any proposed API/library behavior, verify against its official current docs or say what needs verification; do not invent an API. Make the smallest change, provide complete code for touched files, explain the changes and assumptions, list dependencies and exact commands, add focused tests, run them, and report actual output. Never use real patient data or expose secrets.”

Paste the prefix plus the relevant task prompt below. Put only synthetic examples into AI tools.

1. **Structure:** “Create the agreed React/Vite + FastAPI + ML repository structure from `docs/BUILD_GUIDE.md`. Add only starter config/readme/gitignore/health route and one frontend shell. Show exact paths and commands. Do not add patient data, model claims, or unrequested frameworks.”
2. **Backend:** “Inspect `backend/app`. Implement [specific service/route] using Pydantic schemas and the current route conventions. Validate owner authorization and errors; don't access tables from the browser. Add route tests.”
3. **ML preprocessing:** “Inspect dataset card and feature dictionary. Implement deterministic preprocessing for [dataset/version], preserving target semantics, units and missingness. Fit transforms only within training folds. Add leakage-focused tests.”
4. **XGBoost baseline:** “Implement the UCI baseline for `num > 0`, label it angiographic disease-presence proxy, add held-out evaluation and repeated CV without touching test data. Do not call it future cardiovascular risk. Print only computed metrics.”
5. **OCR:** “Implement a local-only OCR pipeline for synthetic report fixtures. Return analyte, value, original unit, normalized unit/value, source text, OCR confidence, and review state. Reject ambiguity and don't fill uncertain values. Add corrupted/unreadable tests.”
6. **ECG pipeline:** “Use PTB-XL v1.0.3 metadata and official fold protocol. Implement the documented signal input contract for [100 or 500] Hz, 12 leads, 10 seconds. Do not invent resampling/filtering or treat diagnostic statements as cardiovascular risk.”
7. **Encoders:** “Implement patient, blood and ECG encoders from the architecture note with specified dimensions. Add shape checks and tests. Do not train across unpaired datasets.”
8. **Adaptive fusion:** “Implement the exact availability-mask formula in `ml/src/fusion`. Mask logits before softmax, reject all-missing rows, and test all non-empty masks and invariance to unavailable embeddings.”
9. **Training:** “Write a training loop for paired data only. Split by patient before augmentation, sample valid modality masks, compute one endpoint loss, save state dict plus full data/preprocessing metadata. If no paired dataset exists, stop and explain rather than fabricating alignment.”
10. **Evaluation:** “Create metrics by modality mask and endpoint, with N, AUROC, sensitivity, specificity, F1, Brier, ECE, and uncertainty intervals when supported. No invented scores and no test-set tuning.”
11. **FastAPI:** “Add [route] matching the OpenAPI contract. Verify JWT and record ownership, reject invalid upload bytes/size, call a service rather than model code inline, and test 401/404/413/415/422 cases.”
12. **PostgreSQL:** “Review the schema against the entity relationships and migration. Add constraints/indexes and owner-scoped RLS with grants. Add positive and negative RLS tests; do not put files or secrets in public tables.”
13. **React components:** “Build [page/component] using existing Tailwind conventions, React Hook Form/Zod, and API response types. Include loading/error/empty/review states and visible missing-modality status. Use synthetic JSON only.”
14. **Debug:** “Here is a minimal reproduction, exact traceback, dependency versions, and relevant source: [paste]. Identify the likely cause, propose the smallest fix, and give one focused test that would falsify your hypothesis before broad refactoring.”
15. **Refactor:** “Refactor only [file/function] to remove [specific duplication/complexity]. Preserve API and behavior. First add/identify regression tests; show before/after behavior and run focused tests.”
16. **Unit tests:** “Inspect function and neighboring tests. Add boundary tests for missing/null/extreme/invalid values and modality masks. Avoid snapshot-only tests and don't use fabricated expected model metrics.”
17. **Security review:** “Review only these files for auth bypass, IDOR, unsafe uploads, secret exposure, CORS, SQL injection, logging and RLS mistakes. Report findings first with file/line and exploit preconditions; do not make unrelated changes.”
18. **Leakage review:** “Audit target construction, patient duplication, split groups, preprocessing fit scope, oversampling, calibration, threshold selection and modality alignment in these files. Return concrete leakage paths and tests that detect each one.”
19. **Deployment:** “Inspect Dockerfile/Render/Vercel/Supabase configuration. Produce the smallest deploy change for this repo, list environment variable names only, ensure health check/CORS/storage/secret handling, and give rollback/verification commands. Do not deploy or print secrets.”
20. **Documentation:** “Compare `docs/BUILD_GUIDE.md` with the actual code, OpenAPI and package manifests. Identify stale commands/routes/versions and correct only proven mismatches. Do not invent metrics or claim clinical validation.”

---

## 24. Open-Source and GitHub Resources

Use repositories as reference, not as an unreviewed product. Check the current default branch, recent releases/issues, full license, data rights, supported Python/Node versions, and dependency pins before adapting.

| Resource | Use / inspect | License and integration guidance |
|---|---|---|
| [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) | Official variables, missing values, target definition, data download/citation | Dataset CC BY 4.0 per current UCI page; cite it. Do not copy someone else's notebook as the model specification. |
| [`uci-ml-repo/ucimlrepo`](https://github.com/uci-ml-repo/ucimlrepo) | `README.md`, `fetch_ucirepo`, dataset metadata | MIT. Install `pip install ucimlrepo`; use as a loader, pin/cache dataset version/checksum for reproducibility. |
| [PhysioNet PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) | Official CSV, waveform path and fold metadata, citation/license/access | Treat as data with its own attribution and use terms; follow PhysioNet access instructions. Do not combine patients with UCI. |
| [`MIT-LCP/wfdb-python`](https://github.com/MIT-LCP/wfdb-python) | `README.md`, `demo.ipynb`, WFDB I/O and annotation functions | MIT. `pip install wfdb`; use for reading waveform formats, not as an ECG risk model. |
| [`neuropsychology/NeuroKit`](https://github.com/neuropsychology/NeuroKit) | ECG process/peaks/quality examples and docs | MIT. `pip install neurokit2`; use only selected documented steps. Validate parameters for sampling rate and morphology; do not treat library labels as diagnosis. |
| [`berndporr/py-ecg-detectors`](https://github.com/berndporr/py-ecg-detectors) | `ecgdetectors.py`, comparison/use examples for R-peak algorithms | GPL-3.0. Useful to study QRS detectors; avoid integrating directly unless the project can comply with GPL terms. Not needed for fixed-window CNN MVP. |
| [`fastapi/full-stack-fastapi-template`](https://github.com/fastapi/full-stack-fastapi-template) | Auth, schema, Docker Compose, tests, frontend/API integration | MIT, actively maintained at check time. Learn patterns; do not adopt its complete product setup, auth, proxy and tooling wholesale. Its stack may be more than this project needs. |
| [`shap/shap`](https://github.com/shap/shap) | TreeExplainer examples, explanation plots and notebooks | MIT. `pip install shap`; adapt only the model-specific explanation example and cite methods. SHAP is not a causal explanation. |
| [`tesseract-ocr/tesseract`](https://github.com/tesseract-ocr/tesseract) | Install docs, TSV/hOCR output, quality guidance | Apache-2.0 engine; language trained-data files have their own terms. Install binary separately and test actual reports locally. |
| [`py-pdf/pypdf`](https://github.com/py-pdf/pypdf) | Extract text from digital PDFs using `PdfReader`; inspect `README.md` and text extraction docs | BSD-3-Clause. `pip install pypdf`; it does not rasterize scanned pages. |
| [`pypdfium2-team/pypdfium2`](https://github.com/pypdfium2-team/pypdfium2) | Render scanned PDF pages locally to PIL images; inspect README's render example and Python API | Apache-2.0/BSD-3-Clause plus bundled PDFium dependency licenses. `pip install pypdfium2`; retain notices for the installed wheel and verify OS wheel support. |

**Repositories not recommended for model reuse:** random “heart disease prediction” repos using UCI often repeat the same small-data experiment, omit split/target details, or report inflated accuracy. Do not reuse claimed performance. Rebuild the baseline from the dataset's official definition and your own reproducible pipeline. No GitHub repository supplies matched patient/blood/PTB-XL cohorts for this project.

---

## 25. Security and Privacy

### Educational prototype vs clinical system

**Educational prototype:** public non-sensitive code, public datasets used under terms, synthetic fixtures, no real patient data, no clinical decisions, no claims of regulatory compliance. Public demo should be an end-to-end software showcase only.

**Production clinical system:** requires institutional governance, lawful basis/consent, ethics review, clinical validation across populations/devices, threat modelling, privacy/security controls, audit/retention policies, regulatory assessment, clinical oversight, monitored operations, and provider contracts/compliance. A student deployment on free-tier services is not production clinical infrastructure.

### Minimum controls even for demo

- Supabase Auth; verified JWT; authorization on every patient/assessment/history lookup. Random UUIDs are not authorization.
- Passwords managed by the auth provider; never implement custom plaintext password storage.
- Secrets in `.env` locally and provider secret store in deployment. `.env.example` contains only placeholders. Rotate immediately if committed.
- Private Storage buckets and short-lived signed URLs; no public access to uploads. API enforces file size/type/count, magic bytes and ownership.
- Validate all JSON, numeric ranges, units, MIME and ECG dimensions on server. Store structured values separate from OCR raw text; avoid retaining raw upload longer than necessary.
- HTTPS only. Exact CORS origins, rate limits on auth/upload/predict, request IDs, no raw PHI or tokens in logs, no model/debug trace in public errors.
- RLS enabled and grants least privilege on all exposed tables. Never use Supabase service-role/secret key in browser; it bypasses RLS.
- Real patient data: don't collect, email, commit, put in notebooks, send to coding assistants, or upload to public demo. If encountered, stop and seek supervisor/institution approval and approved storage before processing.
- Keep access logs and model prediction audit metadata; define retention/delete behavior. Do not infer names or store unnecessary direct identifiers.

---

## 26. Deployment

### Recommended low-friction route

- Frontend: Vercel Hobby static frontend for a personal/student prototype, subject to current terms and quotas.
- API/model: Render Docker web service. Start with a CPU-only, small artifact. Free service may sleep/cold-start and memory can be inadequate for full PyTorch/SciPy imports; use a low paid tier or a smaller dependency image if it fails health checks.
- Database/Auth/Storage: Supabase Free for **synthetic/public demo data only**. Free databases pause after inactivity and have quotas; do not promise uptime.
- Models: package a small, licensed model with API image and verify SHA-256 at startup; keep heavy data/weights out of Git. If large, use private object storage with read permissions and pinned checksum, not a hard-coded public URL.

### Deploy steps

1. Push `main` to GitHub and confirm CI passes.
2. Create Supabase project, apply SQL migrations and RLS tests, create a private `assessment-files` bucket. Add allowed URLs/auth settings. Save DB URL and Auth JWKS/issuer information in the server secrets manager; never paste secret values into the repo.
3. Create Render Web Service from GitHub. Root directory `backend`; Runtime Docker; build from `backend/Dockerfile`; configure start command/port as in image; health path `/health`; set exact `DATABASE_URL`, `SUPABASE_URL`, `SUPABASE_JWKS_URL`, `MODEL_DIR`, `FRONTEND_ORIGIN`, and `ENVIRONMENT=production` in dashboard. The actual key names must match `core/config.py`.
4. Build frontend: deploy `frontend/` to Vercel. Set `VITE_API_BASE_URL=https://<render-api>/api/v1` and public Supabase URL/anon key only if using browser Auth. These `VITE_` variables are public. Configure SPA fallback rewrites for React Router.
5. Set exact API CORS origin to the production Vercel domain; redeploy API. Check HTTPS, authentication, uploads, storage privacy, DB RLS, `/health`, OpenAPI docs policy, and response shape.
6. Run synthetic end-to-end demo and deletion test. Inspect logs for zero report/ECG text and no secret values. Set provider spending alerts/limits; review current terms and regional limits.
7. Save deployed commit SHA/model version in docs. Roll back by restoring the previous frontend deployment/API image and database-compatible schema; use forward-only migrations unless a tested rollback exists.

### Local Docker Compose

Use Compose for PostgreSQL and backend integration, while running Vite separately during UI work. Add service health checks, bind DB port to localhost, persist a named development volume, and use only test credentials. In `docker-compose.yml`, refer to environment variables from an untracked local `.env`; commit only `.env.example`. Verify:

```powershell
docker compose up --build
Invoke-RestMethod http://localhost:8000/health
Set-Location frontend
npm run dev
```

Do not put UCI/PTB-XL raw downloads or uploads in the Docker build context. Add `.dockerignore` for `datasets/`, `uploads/`, `.venv/`, `node_modules/`, notebooks and caches.

### Model size and deployment

- Prefer small model artifacts, CPU-only dependencies and startup-loaded inference objects.
- Record library versions, artifact checksum, endpoint, preprocessing schema, training dataset/revision, split and metric file.
- Do not load arbitrary user-provided pickles/joblib files. Only load the artifact built and reviewed by the project pipeline.
- Keep raw PTB-XL files out of the API image. The API should process only the uploaded demo signal or permitted object key.
- If a neural artifact exceeds platform memory/size limits, don't silently remove the ECG branch; deploy a smaller researched model or limit the public demo to CPU-supported cases and label excluded experiments.

---

## 27. Demo Workflow

### Case A: patient form plus blood and ECG

1. Sign in with a demo account.
2. Register a synthetic patient (screen clearly marked `DEMO`); enter structured form values.
3. Upload a synthetic report watermarked `SYNTHETIC TEST FIXTURE`; review analytes, units, source snippets and confidence; confirm only the values intended for this test.
4. Upload a synthetic or permitted test ECG in the declared format; show sample rate, lead names, duration and quality result.
5. Show availability mask `[1,1,1]` and inspect preprocessing/encoder/fusion events without displaying secret logs.
6. Run prediction; show actual generated endpoint score, model version, available modalities, demo category basis, explanations if available, recommendations and disclaimer.
7. Save the assessment; open patient history and model/version details.

### Case B: ECG unavailable

Repeat with the same synthetic patient and confirmed blood data but do not upload ECG. Show mask `[1,1,0]`, explicitly state “ECG not provided and not used,” and compare only if the model was trained/evaluated on that mask. If the demo model isn't trained for this mask, show a validation message instead of a fabricated prediction.

**Review slide:** separate “software demonstration” from “measured ML experiment.” Show the real dataset split and metric table only for experiments actually run. Never claim a multi-modal metric if no matched cohort exists.

---

## 28. 30-Day Development Plan

Assume 2-4 focused hours/day, a solo student, and the priority of a working MVP before advanced experiments. If a day slips, defer Phase 2 polish rather than skipping baseline/data checks.

| Day | Task / time | Files / output | Completion criterion |
|---:|---|---|---|
| 1 | Freeze source scope, target language, ethics/data boundary (2h) | `docs/scope.md`, this guide | Supervisor confirms exact outcome and constraints; unknowns listed |
| 2 | Create GitHub repo, branch protection, repo tree (2h) | `.gitignore`, README, folders | Empty project initializes, secret/data ignores tested |
| 3 | Python env + frontend scaffold (3h) | `ml/pyproject.toml`, `frontend/` | Backend-independent health UI builds; Python imports |
| 4 | Dataset card/UCI download and metadata audit (3h) | `docs/dataset_cards/uci.md`, loader | Source/target/missingness/count checks recorded |
| 5 | Split and leakage audit (3h) | split script/tests | Labels, duplicates, stratification, class balance printed |
| 6 | Baseline preprocessing and logistic comparator (3h) | tabular pipeline | Reproducible result; no test leakage |
| 7 | XGBoost baseline + metrics (3h) | train/eval scripts, JSON metadata | Actual AUROC/sensitivity/specificity/Brier output saved |
| 8 | Cross-validation/repeated uncertainty (3h) | evaluation script/plots | Metrics have N/splits and limitations |
| 9 | Patient and lab input schemas (2h) | Pydantic/TS schema | Unit, null, range and missingness states defined |
| 10 | OCR digital-text extraction (3h) | OCR service + fixtures | One synthetic PDF extracts candidate fields |
| 11 | OCR image preprocessing/Tesseract (3h) | upload parser/tests | Low-confidence and corrupted cases rejected for review |
| 12 | Unit aliases/conversion/review screen (3h) | blood normalizer/UI | Confirmed values preserve original text/unit and normalized unit |
| 13 | ECG source/format audit, WFDB read (3h) | dataset script | PTB-XL record/fold/sampling info verified |
| 14 | ECG validation/preprocessing and visual QA (3h) | ECG service/tests | 12-lead shapes/rates and invalid files tested |
| 15 | ECG-only CNN baseline or documented scope fallback (4h) | training script/metrics | Separate target and patient-level split; otherwise report blocker honestly |
| 16 | Patient/blood/ECG encoder interfaces (3h) | model modules | Shapes and saved metadata tests pass |
| 17 | Adaptive masked fusion (3h) | fusion module/tests | All non-empty masks pass; all-zero rejected |
| 18 | Modality dropout on paired data or explicit demo status (3h) | training loop | Mask sampler and per-mask test; no unpaired training |
| 19 | Missing-modality evaluation table (2h) | `metrics_by_mask.csv` | Unsupported masks labeled not evaluable |
| 20 | Risk/result schema and category disclaimer (2h) | Pydantic + UI types | Endpoint probability distinct from demo category |
| 21 | Confidence/calibration Phase 2 prototype (3h) | calibration module | Held-out calibration curve/Brier/ECE or deferred with reason |
| 22 | SHAP patient explanation / ECG method note (3h) | explainability module | Explanation computed for real model only, with caveat |
| 23 | Recommendation rules (2h) | rules config/tests | Versioned rule outputs do not prescribe/treat |
| 24 | PostgreSQL schema/migrations/RLS (4h) | SQL migration/tests | Ownership positive/negative tests pass |
| 25 | FastAPI patient/assessment/model endpoints (4h) | route/service files | Swagger contract and auth/validation tests pass |
| 26 | Upload/predict/history integration (4h) | upload/predict routes | End-to-end API with synthetic fixture works |
| 27 | Dashboard pages/results/history (4h) | React feature components | Empty/loading/error/missing states visible |
| 28 | Browser integration/security checks (4h) | tests/e2e | Both modalities-present and missing-ECG flows pass |
| 29 | Deploy services and production config (4h) | Dockerfile/provider settings | Health, CORS, RLS, auth, no real data verified |
| 30 | Final demo rehearsal, README, report/results (3h) | docs/screenshots/model card | Demo script reproducible; limitations and real metrics reconciled |

---

## 29. Common Mistakes

- Building the dashboard first and discovering late that target labels or data access are unsuitable.
- Calling the UCI `num` output “10-year cardiovascular risk.”
- Combining unrelated datasets by row order, invented patient identity, age/sex matching, or synthetic labels.
- Splitting repeated records from the same patient across train and test.
- Fitting scaling/imputation/feature selection/SMOTE/calibration on all data before the split.
- Encoding unavailable blood/ECG as zero, a normal value, or a normal waveform.
- Treating OCR output as truth or letting an uncertain value enter prediction without confirmation.
- Claiming a 3-modality CNN experiment on a source with no matched patients.
- Hardcoding category, confidence, probability, explanations, recommendations, or metric values in the UI.
- Confusing predicted probability, model confidence, data quality, calibration, and clinical risk.
- Relying on accuracy alone with imbalanced/small datasets; omitting test N and uncertainty.
- Applying filters/resampling/R-peak segmentation without documenting signal units, sampling rate, leads, and task rationale.
- Copying a GitHub model without reading its license, dataset provenance, split, preprocessing, or target.
- Committing API keys, `.env`, patient information, ECGs, PDFs, model artifacts with unclear rights, or database dumps.
- Calling FastAPI endpoints `async` while running long CPU/GPU inference directly on the event loop.
- Using free-tier public hosting for real clinical data or implying uptime/compliance it does not provide.
- Adding an LLM that interprets, diagnoses, or recommends treatment when OCR plus deterministic review is enough.
- Saying “clinical accuracy,” “doctor-level,” “diagnosis,” or “safe for hospitals” without appropriate validation and approvals.
- Overengineering into microservices/Kubernetes before a baseline, API and missing-modality test pass.

---

## 30. Final Checklist

### ML and data

- [ ] Dataset source, version, license, checksum and citation recorded
- [ ] Endpoint, horizon, label construction and exclusions frozen
- [ ] Patient-level duplication/splitting audited
- [ ] Preprocessing fit only on training folds
- [ ] Tabular baseline and comparator evaluated
- [ ] Patient encoder tested
- [ ] Blood encoder tested on supported aligned data
- [ ] ECG encoder and PTB-XL experiment independently evaluated
- [ ] Adaptive fusion mask and all-zero rejection tested
- [ ] Missing-modality dropout trained only on paired records
- [ ] Per-mask evaluation has sample counts and confidence intervals
- [ ] Probability calibration, Brier, ECE and curve reported or explicitly deferred
- [ ] SHAP/ECG explanations computed, versioned and caveated
- [ ] No synthetic examples included in clinical/model performance metrics

### Backend and database

- [ ] API request/response schemas and OpenAPI checked
- [ ] Authentication and record ownership enforced
- [ ] Patient/assessment/history endpoints tested
- [ ] File upload limits, magic-byte checks, parser errors, private storage tested
- [ ] Prediction saves endpoint, modality mask, model and preprocessing versions
- [ ] PostgreSQL migration applied from a clean database
- [ ] RLS and grants verified for allowed and denied users
- [ ] Recommendations are deterministic, versioned and non-prescriptive
- [ ] Logs do not contain tokens, OCR text, patient identifiers or raw ECG

### Frontend

- [ ] Login, dashboard and patient registration
- [ ] Blood upload, OCR review/confirm/reject states
- [ ] ECG upload/validation status
- [ ] Missing modalities shown explicitly
- [ ] Risk result distinguishes endpoint probability, calibration and category basis
- [ ] Explanation and recommendation caveats visible
- [ ] Patient history displays endpoint/model/version
- [ ] Responsive empty/loading/error states tested

### Tests and deployment

- [ ] Unit tests for preprocess, OCR, ECG, masking, predictor, recommendations
- [ ] API/database integration tests
- [ ] Model metric and calibration scripts reproducible
- [ ] Missing-modality test matrix completed or unsupported rows marked
- [ ] Upload/auth/RLS/CORS/security checks pass
- [ ] GitHub CI passes and secrets scanning enabled
- [ ] Frontend, backend and DB deployed with environment variables configured
- [ ] Private storage verified; no raw dataset or real patient data deployed
- [ ] Production smoke test and rollback path documented

### Documentation and demo

- [ ] README quickstart
- [ ] Architecture and API docs
- [ ] Dataset cards and model card
- [ ] Setup/deployment guide
- [ ] Actual metrics and experiment limitations
- [ ] Synthetic fixture labels visible
- [ ] Screenshots from both full-input and missing-ECG case
- [ ] Final report aligned with actual built system

---

## Current-source references

- UCI Heart Disease metadata/license: https://archive.ics.uci.edu/dataset/45/heart+disease
- NHLBI BioLINCC study catalog and data-request information: https://biolincc.nhlbi.nih.gov/studies/ and https://biolincc.nhlbi.nih.gov/
- PTB-XL v1.0.3 and access/license details: https://physionet.org/content/ptb-xl/1.0.3/
- FastAPI documentation: https://fastapi.tiangolo.com/
- React: https://react.dev/ and Vite guide: https://vite.dev/guide/
- Tailwind CSS Vite setup: https://tailwindcss.com/docs/installation/using-vite
- XGBoost: https://xgboost.readthedocs.io/en/stable/
- sklearn probability calibration: https://scikit-learn.org/stable/modules/calibration.html
- SHAP: https://shap.readthedocs.io/en/latest/
- WFDB: https://wfdb.readthedocs.io/en/latest/
- NeuroKit2: https://neuropsychology.github.io/NeuroKit/
- Tesseract install/docs: https://tesseract-ocr.github.io/tessdoc/Installation.html
- Supabase database/RLS: https://supabase.com/docs/guides/database/overview and https://supabase.com/docs/guides/auth/row-level-security
- Hosting prices/limits: https://vercel.com/pricing, https://render.com/pricing, https://supabase.com/pricing
- Copilot and Cursor plans: https://github.com/features/copilot/plans and https://cursor.com/pricing
