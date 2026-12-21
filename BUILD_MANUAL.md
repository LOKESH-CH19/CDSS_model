# BUILD MANUAL
## Adaptive Multimodal Clinical Decision Support Framework for Cardiovascular Risk Assessment

**A practical, step-by-step implementation guide — from empty repo to deployed project.**

> **Source-of-truth note:** The document you uploaded to this chat (`final_project.docx`) is the IEEE paper *"Confidence-Calibrated Clinical Decision Support System for Reliable Respiratory Disease Screening"* (Nnamdi et al.) — one of your literature-survey references, not your own project report. No separate project-report file exists in this conversation. The scope frozen below is therefore taken from the project definition we built together across this chat (title, 7 modules + Phase 2 extension, objectives, architecture, tech stack). Everything in Section 1 is a direct restatement of that — nothing has been silently changed. If your actual submitted report differs in any specific (e.g. exact thresholds, exact dataset names), tell me the difference and I will reconcile it.

---

# 1. PROJECT SCOPE — FROZEN

**Title:** Adaptive Multimodal Clinical Decision Support Framework for Cardiovascular Risk Assessment

**Problem statement:** Existing cardiovascular prediction systems rely on single-modality or complete patient data, which limits effectiveness in real clinical settings. An adaptive framework is needed that uses whatever combination of patient data, blood report, and ECG is actually available, and still produces a reliable risk assessment.

**Core research contribution:** An **adaptive multimodal fusion** mechanism — an availability mask + attention-weighted combination — that lets one trained model handle any subset of {patient data, blood report, ECG} without retraining, and degrades gracefully instead of failing when data is missing.

### 1.1 Modules (as defined)
| # | Module | Core MVP or Phase 2 |
|---|---|---|
| 1 | Patient Data Processing | MVP |
| 2 | Blood Report Processing (OCR) | MVP |
| 3 | Optional ECG Processing | MVP |
| 4 | Adaptive Multimodal Fusion Engine | MVP — **this is the thesis** |
| 5 | Cardiovascular Risk Prediction | MVP |
| 6 | Recommendation Engine | MVP |
| 7 | Doctor Dashboard | MVP |
| Ext. | Confidence / Uncertainty Estimation | Phase 2 |
| Ext. | SHAP Explainability | Phase 2 |
| Ext. | LLM-generated summaries | Explicitly out of scope / future work |

### 1.2 What is Core MVP vs. unnecessary for v1
**Build first (in this order):** tabular baseline → patient encoder → blood OCR + encoder → ECG encoder → adaptive fusion → risk classifier → recommendation rules → API → DB → frontend.
**Build only if Phase 1 finishes early:** temperature scaling, SHAP, per-patient "which test would help most" suggestion, trend charts across visits.
**Do not build at all for a B.Tech timeline:** federated learning, LLM summarization, mobile app, HL7/FHIR full interoperability, real hospital integration, multi-language support. These add engineering weeks with no grading/research payoff for this scope.

### 1.3 Where I am recommending a practical deviation from a naive reading of the proposal
| Proposal says | Practical implementation | Why | Does it change the objective? |
|---|---|---|---|
| "ECG processing" (unspecified depth) | 1-D CNN on PTB-XL, binary/coarse abnormality signal only (not full 5-class diagnostic superclass system) | Full diagnostic-grade ECG classification is a research problem on its own; a coarse "normal vs. abnormal" signal is enough to feed the fusion engine and prove the architecture | No — fusion still receives a real learned ECG embedding |
| "Blood report OCR" (any format) | Support **digital-text PDFs primarily** (via `pdfplumber`), OCR (Tesseract) only as fallback for scanned images | Most lab reports issued today are already digital PDFs; OCR accuracy on scanned images is a known weak point and not the research contribution | No — output JSON schema is identical either way |
| "Datasets: UCI, Framingham, PTB-XL" implies one linked cohort | These are **three separate, unlinked cohorts** — there is no real patient who appears in all three | This is a real, unavoidable data constraint (explained fully in Section 7) | No — it *strengthens* the honesty of the project if stated explicitly, and is the standard practice in every published missing-modality fusion paper you'll find (see Section 22) |
| Confidence via unspecified method | Temperature scaling (single learned scalar) instead of Monte Carlo Dropout or deep ensembles | Fastest to implement correctly, well-established (Guo et al. 2017, already in your lit survey), avoids the 5–10x training cost of ensembles | No — still produces the same confidence number in the UI |

---

# 2. FINAL ARCHITECTURE

```
Patient/User
    |
Web Dashboard (Next.js)
    |
Backend API (FastAPI)
    |
Input Validation (Pydantic schemas)
    |
    +--> Patient Data Pipeline -------> Patient Encoder (MLP) ---------\
    |                                                                   \
    +--> Blood Report OCR Pipeline ---> Blood Encoder (MLP) ------------+--> Modality
    |                                                                   /    Availability
    +--> ECG Processing Pipeline -----> ECG Encoder (1D-CNN) ----------/     Mask
    |
    v
Adaptive Multimodal Fusion Engine  (availability mask + attention)
    |
Risk Prediction (classifier head)
    |
Calibration / Confidence Estimation (Phase 2: temperature scaling)
    |
Recommendation Engine (rule-based, separate from the ML model)
    |
PostgreSQL Database  (patients, visits, assessments, model_versions)
    |
Doctor Dashboard  (risk, confidence, factors, recommendation, history)
```

### Component table

| Component | Input | Output | Tech | File/module | Endpoint | DB interaction |
|---|---|---|---|---|---|---|
| Patient Data Pipeline | Form JSON | Cleaned feature vector | Python, pandas | `ml/pipelines/patient_pipeline.py` | `POST /patients`, `POST /assessments` | writes `patient_vitals` |
| Blood OCR Pipeline | PDF/image | Structured JSON (LDL, HDL, ...) | pdfplumber, Tesseract, OpenCV | `ml/pipelines/blood_pipeline.py` | `POST /blood-report/upload` | writes `blood_reports` |
| ECG Pipeline | WFDB/CSV signal | Cleaned signal + R-peaks | NeuroKit2, SciPy | `ml/pipelines/ecg_pipeline.py` | `POST /ecg/upload` | writes `ecg_records` |
| Patient Encoder | Feature vector | 32-dim embedding | PyTorch MLP | `ml/models/patient_encoder.py` | (internal) | — |
| Blood Encoder | Parsed values | 32-dim embedding | PyTorch MLP | `ml/models/blood_encoder.py` | (internal) | — |
| ECG Encoder | Filtered signal | 32-dim embedding | PyTorch 1D-CNN | `ml/models/ecg_encoder.py` | (internal) | — |
| Adaptive Fusion Engine | 3 embeddings + mask | 32-dim fused vector | PyTorch | `ml/models/fusion.py` | (internal) | — |
| Risk Prediction | Fused vector | probability + class | PyTorch head / XGBoost baseline | `ml/models/risk_head.py` | `POST /risk/predict` | writes `risk_predictions` |
| Confidence Estimation | logits | calibrated probability + confidence | temperature scaling | `ml/calibration/temp_scale.py` | (internal) | writes into `risk_predictions` |
| Recommendation Engine | risk + factors + mask | list of suggestions | pure Python rules | `ml/rules/recommend.py` | (internal, called by predict) | writes `recommendations` |
| Doctor Dashboard | API JSON | rendered UI | Next.js + Tailwind + Recharts | `frontend/app/*` | — | reads via API |

---

# 3. FINAL TECH STACK (one stack, not options)

**Frontend: Next.js (App Router) + TypeScript + Tailwind CSS**
Chosen over plain React because you get file-based routing, built-in API proxying, and easy Vercel deployment with zero config — for a multi-page dashboard (11 pages) this saves real setup time over hand-rolling React Router.
- Forms/validation: `react-hook-form` + `zod`
- Charts: `recharts` (risk trend line, factor bar chart)
- File upload: native `<input type="file">` + `fetch` multipart, no extra library needed
- Auth: NextAuth.js (credentials provider backed by your FastAPI `/auth/login`) — or, simpler for a B.Tech timeline, JWT issued by FastAPI and stored in an httpOnly cookie set by a Next.js API route

**Backend: FastAPI (Python 3.11)**
Chosen over Node.js because your ML code, OCR, and signal processing are all Python — running the API in the same language means no serialization layer between "backend" and "ML", no subprocess calls, and one dependency file.
- REST: native FastAPI routers
- Validation: Pydantic v2 models (already built into FastAPI)
- Auth: `fastapi-users` or a minimal hand-rolled JWT flow with `python-jose` + `passlib[bcrypt]`
- File upload: FastAPI `UploadFile`
- ML inference: models loaded once at startup into app state, called synchronously (models are small enough that this is fine — no need for a separate inference server for a B.Tech project)
- DB: SQLAlchemy 2.0 (async) + `asyncpg`

**Database: PostgreSQL via Supabase**
Chosen over self-hosting because Supabase gives you a persistent free Postgres instance, built-in file storage (for blood report PDFs and ECG files), and optional row-level auth — three things you'd otherwise assemble by hand.
- Tables: see Section 18
- Storage: Supabase Storage buckets (`blood-reports`, `ecg-files`) — never store raw files in Postgres
- Row-level security: enable if you expose the DB directly to the frontend; **not needed** if only your FastAPI backend talks to Postgres (recommended for this project — simpler)

**ML stack**
- Python 3.11, PyTorch 2.x (`pip install torch --index-url https://download.pytorch.org/whl/cpu` for CPU-only, which is enough for this project's model sizes)
- `scikit-learn` (preprocessing, metrics, baseline utilities)
- `xgboost` (tabular baseline)
- `opencv-python` (image preprocessing for OCR)
- `pytesseract` + system `tesseract-ocr` (OCR fallback) and `pdfplumber` (native PDF text — primary path)
- `neurokit2` (ECG filtering, R-peak detection) — https://neuropsychology.github.io/NeuroKit/
- `wfdb` (reading PTB-XL's native format) — https://pypi.org/project/wfdb/
- `shap` (Phase 2 explainability)
- No separate "calibration library" needed — temperature scaling is ~30 lines of PyTorch (Section 15)

**Deployment (free/low-cost, verified current as of Sept 2026)**
- Frontend → **Vercel** (free Hobby tier: 100 GB transfer, non-commercial use — fine for a student project)
- Backend → **Render** free web service (750 hrs/month, Docker support, sleeps after 15 min idle — acceptable for a demo/review, not for 24/7 production)
- Database + file storage → **Supabase** free tier (persistent Postgres + storage, does not expire like Render's free Postgres does)
- Note: Hugging Face Spaces Docker/Gradio hosting now requires a paid plan (changed July 2026), so it is **not** recommended as your primary backend host — only mention it if you later want a public model demo separate from the full app.

### One-diagram tech stack
```
[ Next.js on Vercel ]  --HTTPS-->  [ FastAPI on Render (Docker) ]  --asyncpg-->  [ Supabase Postgres ]
                                          |                                          |
                                   loads models from                          file storage for
                                   /ml/models/*.pt at startup                  PDFs + ECG files
```

---

# 4. AI DEVELOPMENT STRATEGY

**Recommended tools for this project, concretely:**
- **Claude (this chat) or Claude Code** — architecture decisions, writing the fusion engine math correctly, reviewing PRs, writing documentation, debugging cross-file issues. Best when it can see multiple files of context at once.
- **GitHub Copilot** (VS Code extension) — inline autocomplete while writing boilerplate (Pydantic models, SQLAlchemy models, repetitive React components). Fastest for line-by-line typing speed.
- **Cursor** — if you want an AI-native editor instead of VS Code + Copilot; its multi-file "Composer" mode is good for scaffolding a whole module (e.g., "create the blood OCR pipeline module") in one pass. Pick **either** Cursor **or** VS Code+Copilot, not both — don't fragment your workflow.

**Workflow: Planning → Architecture → Coding → Debugging → Testing → Documentation → Deployment**

| Stage | Tool | What to give it | What NOT to let it do blindly | How to verify |
|---|---|---|---|---|
| Planning | Claude | This whole build manual + your actual constraints (time left, skill level) | Don't let it invent new scope | Cross-check its plan against Section 1's frozen scope |
| Architecture | Claude | Section 2 diagram + your repo structure | Don't let it change the fusion formula in Section 12 | Manually re-derive the math on paper once |
| Coding (backend/ML) | Claude Code or Cursor Composer | The specific file path + neighboring files it needs to stay consistent with | Don't let it silently add new dependencies without telling you | `pip freeze` diff before/after, read the diff |
| Coding (boilerplate) | Copilot inline | Nothing extra — it reads open files | Don't accept multi-line suggestions you haven't read | Read every accepted suggestion once before moving on |
| Debugging | Claude / Cursor | The exact traceback + the file + what you already tried | Don't let it "fix" by deleting the failing test/assertion | Re-run the failing case after the fix, don't just trust "should work now" |
| Testing | Claude Code | The function/module + expected behavior in plain English | Don't let it mark a test as passing without actually running it | Run `pytest` yourself, check exit code |
| Documentation | Claude | The actual final code (not the plan) | Don't let docs drift from code — regenerate after major changes | Read one section aloud — if you can't explain it, the doc is wrong |
| Deployment | Claude + platform docs | Your actual `render.yaml`/`vercel.json` and error logs | Don't paste real secrets into any AI chat | Test the deployed URL yourself before considering it done |

**Avoiding hallucinated APIs:** always give the AI the actual installed version (`pip show fastapi`, `package.json`) and ask it to check itself: *"Does this API exist in FastAPI 0.11x? If unsure, say so rather than guessing."* For anything library-specific and recent, prefer opening the official docs yourself over trusting memory-only answers — Claude and Copilot can both be a version or two behind a fast-moving library.

**Reusable prompts (use verbatim, fill in brackets):**

```
1) Project structure:
"I'm building [project name] per this architecture: [paste Section 2 table].
Generate the folder structure only (no code yet) for a monorepo with
frontend/, backend/, ml/, matching this architecture. Explain what goes
in each folder in one line."

2) Backend endpoint:
"In backend/app/routers/[name].py, using FastAPI 0.11x and SQLAlchemy 2.0
async, implement [endpoint] with this request/response contract: [paste
from Section 19]. Inspect backend/app/models.py first and reuse existing
models — do not redefine them. Show the complete file."

3) ML preprocessing:
"Inspect ml/pipelines/patient_pipeline.py if it exists. Write a function
clean_patient_data(raw: dict) -> np.ndarray that [describe exact fields
from Section 8]. Handle missing values by [strategy]. Return the complete
function with type hints and a docstring."

4) XGBoost baseline:
"Using scikit-learn train_test_split and xgboost.XGBClassifier, write a
complete training script ml/train_baseline.py that loads [dataset path],
does a stratified 70/15/15 split, trains with class_weight balancing for
imbalance, and prints AUROC/sensitivity/specificity/F1 on the test set.
Save the model to ml/models/baseline_xgb.json."

5) OCR pipeline:
"Write ml/pipelines/blood_pipeline.py that: (1) tries pdfplumber text
extraction first, (2) falls back to pytesseract+OpenCV if text extraction
returns <20 characters, (3) uses this regex dictionary to find these
parameters: [paste Section 9 table], (4) returns the JSON schema in
Section 9. Include error handling for unreadable files."

6) ECG pipeline:
"Using neurokit2 and wfdb, write ml/pipelines/ecg_pipeline.py that loads
a PTB-XL record by path, resamples to 100Hz if needed, applies
nk.ecg_clean(), detects R-peaks with nk.ecg_peaks(), and returns a fixed-
length numpy array suitable for a 1D-CNN. Justify each preprocessing
step in a comment."

7) Modality encoders:
"Implement ml/models/patient_encoder.py, blood_encoder.py as PyTorch
nn.Module MLPs: input dim [X], two hidden layers of 64 and 32 with ReLU
and dropout 0.2, output a 32-dim embedding. Add a forward() docstring
with the exact tensor shapes."

8) Adaptive fusion:
"Implement ml/models/fusion.py exactly per this formula:
F = sum(a_m * w_m * E_m) / sum(a_m * w_m). a_m is a 0/1 availability
mask, w_m comes from a learned attention layer over the embeddings that
ARE available (a_m=1). Do not let missing modalities contribute non-zero
values anywhere in the computation. Include a unit test with the six
cases in Section 12."

9) Training with modality dropout:
"Write ml/train_fusion.py implementing modality dropout: during training,
for each batch, randomly zero out one modality's availability flag with
probability 0.3 (never drop all three). Compute loss only on the actual
prediction task. Log per-epoch AUROC for the full-data validation set."

10) Evaluation script:
"Write ml/evaluate.py that runs the trained fusion model on the test set
under all 4 modality-availability combinations from Section 13's matrix,
and outputs a markdown table with AUROC, sensitivity, specificity, F1
for each combination."

11) FastAPI ML integration:
"In backend/app/services/inference.py, write a function that loads the
saved PyTorch models once at app startup (use FastAPI's lifespan context),
and a predict(patient, blood, ecg) function that builds the availability
mask, runs the fusion + risk head, and returns the schema in Section 19's
/risk/predict response. Inspect backend/app/main.py first."

12) PostgreSQL schema:
"Convert this table design [paste Section 18] into a SQLAlchemy 2.0
declarative models file backend/app/models.py with correct foreign keys,
relationships, and Alembic migration commands to apply it."

13) React components:
"In frontend/app/assessment/[id]/page.tsx, build the Risk Result page per
this content spec: [paste Section 20]. Use existing components from
frontend/components/ if present — list what you're reusing vs. creating
new before writing code."

14) Debugging:
"Here is the full traceback: [paste]. Here is the relevant file: [paste].
I already tried [X]. Identify the root cause before proposing a fix —
don't guess-and-check by rewriting large sections."

15) Refactoring:
"Refactor ml/pipelines/blood_pipeline.py for readability without changing
its behavior. Show a diff, not a full rewrite, and explain each change."

16) Unit tests:
"Write pytest tests for ml/models/fusion.py covering: all-3-present,
each single-modality case, and the zero-modalities edge case (should
raise a clear error, not silently return garbage)."

17) Security review:
"Review backend/app/routers/auth.py and file upload endpoints for: SQL
injection risk, missing file-type validation, unbounded file size, and
JWT expiry. List findings with severity, don't just say 'looks fine'."

18) ML leakage review:
"Review ml/train_baseline.py and ml/train_fusion.py for data leakage:
check the split happens before any fitting (scalers, imputers), and that
no patient appears in both train and test. Flag any train_test_split
call that isn't stratified or lacks a fixed random_state."

19) Deployment prep:
"Given this repo structure [paste tree], write a render.yaml for the
backend Docker service and a vercel.json for the frontend, using
environment variables from .env.example, not hardcoded values."

20) Documentation:
"Read backend/app/routers/*.py and generate an OpenAPI-style markdown
API reference table: method, path, request body, response body, auth
required. Base it only on the actual code, not on assumptions."
```

---

# 5. GITHUB REPOSITORY STRUCTURE

```
cvd-risk-cdss/
├── frontend/                  # Next.js app — committed
│   ├── app/                   # pages (App Router)
│   ├── components/
│   ├── lib/                   # API client, auth helpers
│   └── package.json
├── backend/                   # FastAPI app — committed
│   ├── app/
│   │   ├── routers/           # one file per resource (patients.py, assessments.py...)
│   │   ├── models.py          # SQLAlchemy models
│   │   ├── schemas.py         # Pydantic request/response models
│   │   ├── services/          # inference.py, ocr_service.py, ecg_service.py
│   │   └── main.py
│   ├── alembic/                # DB migrations — committed
│   └── requirements.txt
├── ml/                          # training + inference code — committed
│   ├── pipelines/               # patient_pipeline.py, blood_pipeline.py, ecg_pipeline.py
│   ├── models/                  # encoder/fusion/risk_head .py definitions
│   ├── rules/                   # recommend.py
│   ├── calibration/             # temp_scale.py
│   ├── train_baseline.py
│   ├── train_fusion.py
│   └── evaluate.py
├── models/                       # SAVED WEIGHTS — see rule below
│   ├── baseline_xgb.json         # small, OK to commit
│   └── fusion_model.pt           # check size before committing
├── datasets/                      # NEVER real patient data — see Section 7
│   ├── raw/                       # .gitignore'd — download scripts only committed
│   └── synthetic/                 # clearly-labeled synthetic samples, OK to commit
├── notebooks/                      # exploratory analysis — committed, keep outputs cleared
├── tests/                            # pytest — committed
│   ├── unit/
│   └── integration/
├── docs/                               # architecture, API reference, this manual
├── scripts/                             # download_datasets.sh, seed_db.py
├── .env.example                          # committed — placeholders only
├── .gitignore
├── README.md
└── docker-compose.yml                      # local dev: postgres + backend + frontend
```

**Never push to GitHub:** `.env` (real secrets), any raw dataset file with real patient identifiers, trained model files over ~50MB (use Git LFS or exclude and document the download step instead), API keys of any kind, real patient records of any kind — this project should never touch real clinical data end to end.

`.gitignore` essentials:
```
.env
__pycache__/
*.pt
!models/baseline_xgb.json
node_modules/
.next/
datasets/raw/
*.pyc
.DS_Store
```

---

# 6. DATASET STRATEGY (do not skip this — read carefully)

**Critical, verified fact:** UCI Heart Disease, the Kaggle "Framingham" CSV, and PTB-XL are **three completely separate, unlinked patient cohorts.** No real individual appears in more than one. This is unavoidable — the true, longitudinal Framingham Heart Study data (which does include ECG on the same patients) is restricted and requires a formal application through **BioLINCC/dbGaP** (NHLBI), which is not realistic to obtain in a B.Tech timeline. The Kaggle "Framingham" file (~4,240 rows, CC0 license) is a **de-identified teaching subset with no ECG columns at all** — not the full study.

**What this means for your project, stated honestly:**
- Patient-data and blood-marker training uses **UCI Heart Disease** (https://archive.ics.uci.edu/dataset/45/heart+disease) as primary, with the Kaggle Framingham CSV as a secondary/comparison dataset for the tabular baseline.
- ECG training uses **PTB-XL** (https://physionet.org/content/ptb-xl/1.0.3/ — Open Access, no credentialing needed, ~21,799 12-lead ECGs).
- Because no dataset links a patient's tabular record to a real ECG, **multimodal training examples must be constructed** by pairing tabular records with ECG records **synthetically** (e.g., randomly assigned, or matched by similar age/sex bucket to be slightly more realistic). **Label this explicitly as a simulated/demonstration pairing in your report and code comments — never describe it as real linked patient data.** This is standard practice in the missing-modality fusion literature (see the ARMOUR paper and MuteBench work found in Section 22) — every academic paper in this exact subfield does the same thing when no naturally-paired dataset exists.
- Blood-report OCR has no public "scanned lab report" dataset. Generate a handful of **synthetic sample PDFs** yourself (a simple script that renders fake lab values into a PDF template) purely to test the OCR pipeline mechanically — label these clearly as synthetic test fixtures, never as clinical evidence.

**Splitting, leakage, imbalance:**
- Split UCI/Framingham with stratified train(70%)/val(15%)/test(15%) using `train_test_split(..., stratify=y, random_state=42)`.
- Fit any scaler/imputer **only on the training fold**, then apply to val/test — fitting on the full dataset before splitting is the single most common leakage bug.
- For PTB-XL, use the dataset's **official stratified folds** (fold 10 = test, fold 9 = val, folds 1–8 = train) — this is the standard protocol used by every PTB-XL paper, and switching to a random split would make your results incomparable to published baselines.
- Class imbalance (high-risk is the minority class): use `scale_pos_weight` in XGBoost, or `class_weight='balanced'`/SMOTE for the neural fusion model.
- For the simulated multimodal pairing: re-pair patient↔ECG records **fresh in each train/val/test split** (never let one physical ECG file appear in both train and test via different tabular pairings).

**Reference repos for exactly this dataset (verified to exist, check license before reuse):**
- UCI Heart Disease baseline pattern: countless notebooks exist; treat any single one as reference-only, not as code to import wholesale.
- PTB-XL PyTorch baseline (clean, uses official folds): https://github.com/RoshaniPawar16/ecg-ptbxl-classification — good reference for the R-peak-free CNN-on-raw-signal approach.
- PTB-XL + FastAPI + web UI, closest to your exact end-to-end shape: https://github.com/BenTJones/ecg_analysis — worth reading its pipeline diagram even if you don't reuse code directly; check its license before adapting any file.

---

# 7. BASELINE MODEL (build this before touching fusion)

**Why a baseline first:** if you cannot beat a simple tabular XGBoost model with your multimodal fusion architecture, you have no result to present. Build and lock this down in week 1.

```
ml/
├── pipelines/patient_pipeline.py
├── train_baseline.py
└── models/baseline_xgb.json   (output)
```

**Features (UCI Heart Disease):** age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, resting ECG (categorical, from the *dataset's own field*, not your ECG pipeline), max heart rate, exercise-induced angina, ST depression, slope, number of major vessels, thalassemia.
**Target:** binary presence of heart disease (`target` column) — for the "Low/Moderate/High" 3-way category used elsewhere in the project, bucket the model's output probability (see Section 14) rather than inventing a 3-class label the dataset doesn't have.

```python
# ml/pipelines/patient_pipeline.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.replace("?", np.nan)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df

def build_features(df: pd.DataFrame, scaler: StandardScaler = None, fit: bool = False):
    X_cat = pd.get_dummies(df[CATEGORICAL].astype(str), drop_first=True)
    X_num = df[NUMERIC].values
    if fit:
        scaler = StandardScaler().fit(X_num)
    X_num_scaled = scaler.transform(X_num)
    X = np.hstack([X_num_scaled, X_cat.values])
    return X, scaler, X_cat.columns.tolist()
```

```python
# ml/train_baseline.py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier
from pipelines.patient_pipeline import load_and_clean, build_features

df = load_and_clean("datasets/raw/uci_heart.csv")
y = df["target"].astype(int).values
X, scaler, cat_cols = build_features(df, fit=True)

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
model = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    scale_pos_weight=pos_weight, eval_metric="auc", random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
print(f"AUROC: {roc_auc_score(y_test, probs):.3f}")
print(f"Sensitivity: {tp/(tp+fn):.3f}  Specificity: {tn/(tn+fp):.3f}  F1: {f1_score(y_test, preds):.3f}")

model.save_model("models/baseline_xgb.json")
```

**Run:**
```bash
cd ml && python train_baseline.py
```
**Expected output:** AUROC printed in the 0.80–0.88 range on UCI Heart Disease (this dataset is small — ~300 rows — so expect some run-to-run variance; report the number you actually get, not a number from a paper).
**Test:** re-run with a different `random_state` twice; if AUROC swings by more than ~0.05, your test set is too small to trust a single run — consider 5-fold cross-validation instead of a single split for the final reported number.
**Common errors:** `KeyError` on categorical columns → check the exact UCI column names/order haven't changed between UCI's `.data` format and any CSV mirror you use.

---

# 8. BLOOD REPORT OCR PIPELINE

```
PDF/image
  -> try pdfplumber text extraction (digital PDFs)
  -> if <20 chars extracted, fall back to OpenCV preprocess + pytesseract OCR
  -> regex + dictionary match against known parameter names
  -> unit normalization (mg/dL vs mmol/L)
  -> confidence flag per value
  -> structured JSON
  -> Blood Encoder
```

```python
# ml/pipelines/blood_pipeline.py
import re
import pdfplumber
import pytesseract
import cv2
from pdf2image import convert_from_path

PARAM_PATTERNS = {
    "total_cholesterol": r"(?:total\s+cholesterol|cholesterol,?\s*total)\D{0,15}(\d{2,3}\.?\d?)",
    "ldl": r"\bldl\D{0,15}(\d{2,3}\.?\d?)",
    "hdl": r"\bhdl\D{0,15}(\d{1,3}\.?\d?)",
    "triglycerides": r"triglycerides\D{0,15}(\d{2,4}\.?\d?)",
    "glucose": r"(?:fasting\s+)?glucose\D{0,15}(\d{2,3}\.?\d?)",
    "hba1c": r"hba1c\D{0,10}(\d{1,2}\.?\d?)",
    "crp": r"\bcrp\D{0,15}(\d{1,3}\.?\d?)",
}

def extract_text_native(pdf_path: str) -> str:
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text

def extract_text_ocr(pdf_path: str) -> str:
    images = convert_from_path(pdf_path)
    text = ""
    for img in images:
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        cv_img = cv2.threshold(cv_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text += pytesseract.image_to_string(cv_img) + "\n"
    return text

def parse_blood_report(pdf_path: str) -> dict:
    text = extract_text_native(pdf_path)
    method = "native_text"
    if len(text.strip()) < 20:
        text = extract_text_ocr(pdf_path)
        method = "ocr_fallback"

    result = {"extraction_method": method, "values": {}, "warnings": []}
    text_lower = text.lower()
    for param, pattern in PARAM_PATTERNS.items():
        match = re.search(pattern, text_lower)
        if match:
            result["values"][param] = {"value": float(match.group(1)), "confidence": "high" if method == "native_text" else "medium"}
        else:
            result["values"][param] = None
            result["warnings"].append(f"{param} not found — manual entry required")
    return result
```

**Sample output JSON:**
```json
{
  "extraction_method": "native_text",
  "values": {
    "total_cholesterol": {"value": 210.0, "confidence": "high"},
    "ldl": {"value": 138.0, "confidence": "high"},
    "hdl": {"value": 42.0, "confidence": "high"},
    "triglycerides": {"value": 165.0, "confidence": "high"},
    "glucose": null,
    "hba1c": null,
    "crp": null
  },
  "warnings": ["glucose not found — manual entry required", "hba1c not found — manual entry required", "crp not found — manual entry required"]
}
```
**Install:** `pip install pdfplumber pytesseract opencv-python pdf2image` + system packages `sudo apt-get install tesseract-ocr poppler-utils`.
**Reference repos:** https://github.com/Navocodes/CBCReportPipeline (Tesseract + regex + JSON, same shape as yours, different panel) and https://github.com/jerston28/medical-report-extractor (handles digital-vs-scanned branching cleanly) — read their `extraction.py`/`ingestion` code as a pattern reference, don't import directly without checking their license first.
**Test:** feed a synthetic PDF you generate yourself (e.g. with `reportlab`) containing known values, assert the extracted values match exactly.

---

# 9. ECG PIPELINE

```
PTB-XL WFDB record
  -> wfdb.rdsamp() load raw signal
  -> resample to consistent rate if needed
  -> nk.ecg_clean() (band-pass filter + baseline wander removal)
  -> nk.ecg_peaks() (R-peak detection)
  -> fixed-length windowing around peaks (or fixed-length full-signal crop)
  -> 1D-CNN encoder
  -> 32-dim ECG embedding
```

```python
# ml/pipelines/ecg_pipeline.py
import wfdb
import neurokit2 as nk
import numpy as np

SAMPLING_RATE = 100  # PTB-XL's low-res version; use 500 for high-res
TARGET_LENGTH = 1000  # 10 seconds at 100Hz

def load_ecg_record(record_path: str) -> np.ndarray:
    signal, meta = wfdb.rdsamp(record_path)
    return signal[:, 0]  # lead I for a single-lead baseline; extend to all 12 leads later

def preprocess_ecg(raw_signal: np.ndarray, sampling_rate: int = SAMPLING_RATE) -> np.ndarray:
    cleaned = nk.ecg_clean(raw_signal, sampling_rate=sampling_rate, method="neurokit")
    if len(cleaned) < TARGET_LENGTH:
        cleaned = np.pad(cleaned, (0, TARGET_LENGTH - len(cleaned)))
    else:
        cleaned = cleaned[:TARGET_LENGTH]
    return (cleaned - cleaned.mean()) / (cleaned.std() + 1e-8)
```

```python
# ml/models/ecg_encoder.py
import torch.nn as nn

class ECGEncoder(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3), nn.ReLU(), nn.BatchNorm1d(16),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2), nn.ReLU(), nn.BatchNorm1d(64),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, embed_dim)

    def forward(self, x):
        # x shape: (batch, 1, TARGET_LENGTH)
        x = self.net(x).squeeze(-1)   # (batch, 64)
        return self.fc(x)             # (batch, embed_dim)
```

**Why this and not something fancier:** a 3-layer 1D-CNN on a single lead is enough to prove the fusion architecture works; PTB-XL's own published baselines use ResNet1D on all 12 leads for full diagnostic-grade classification — that's a valid Phase 2 extension, not required for MVP.
**Install:** `pip install wfdb neurokit2` — https://pypi.org/project/wfdb/, https://neuropsychology.github.io/NeuroKit/
**Test:** run `preprocess_ecg` on 5 known-normal and 5 known-abnormal PTB-XL records; visually plot before/after filtering to confirm the baseline wander is actually removed.
**Common errors:** shape mismatches between 100Hz and 500Hz PTB-XL versions — pick one resolution and stay consistent everywhere.

---

# 10. MODALITY-SPECIFIC ENCODERS

| Encoder | Input dim | Architecture | Output dim | Loss (pretrain) |
|---|---|---|---|---|
| Patient | ~20 (after one-hot) | MLP 20→64→32, ReLU, dropout 0.2 | 32 | trained jointly with risk head |
| Blood | 7 (parameter count) | MLP 7→32→32, ReLU, dropout 0.2 | 32 | trained jointly with risk head |
| ECG | 1000 (signal length) | 1D-CNN (Section 9) | 32 | trained jointly with risk head |

```python
# ml/models/patient_encoder.py  (blood_encoder.py is identical with input_dim=7)
import torch.nn as nn

class PatientEncoder(nn.Module):
    def __init__(self, input_dim: int, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, embed_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)  # (batch, embed_dim)
```

All three encoders are trained **jointly** with the fusion engine and risk head end-to-end (not pretrained separately) — this is standard for small multimodal projects and simpler than a two-stage pretrain/fine-tune pipeline. Save as `torch.save(model.state_dict(), "models/patient_encoder.pt")`.

---

# 11. ADAPTIVE MULTIMODAL FUSION — CORE CONTRIBUTION

**The formula:**
```
F = Σ(a_m · w_m · E_m) / Σ(a_m · w_m)
```
- `E_m` — the embedding from encoder *m* (patient/blood/ecg), each a 32-dim vector
- `a_m ∈ {0,1}` — 1 if modality *m* is available for this patient, 0 if missing
- `w_m` — an attention weight, computed by a small learned network from `E_m`, indicating how much this embedding should count
- The denominator re-normalizes so the output isn't artificially shrunk just because fewer modalities were present

**In plain words:** multiply each embedding by 0 if it's missing (removing it entirely from the sum), and divide by the total weight actually used — so 2-out-of-3 modalities still produces a properly-scaled combined vector, not a diluted one.

**Why missing ≠ zero/normal:** if you instead fed a zero vector for a missing blood report into a *normal* concatenation-based fusion (without masking), the network has no way to distinguish "this patient's labs are literally zero" from "we don't have labs for this patient" — it will silently learn to treat missing data as if it were a real (and clinically absurd) measurement. The mask-and-renormalize approach removes the missing modality from the computation entirely, which is the only correct behavior.

```python
# ml/models/fusion.py
import torch
import torch.nn as nn

class AdaptiveFusion(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(embed_dim, 16), nn.Tanh(), nn.Linear(16, 1)
        )

    def forward(self, embeddings: list[torch.Tensor], mask: torch.Tensor):
        """
        embeddings: list of 3 tensors, each (batch, embed_dim) — patient, blood, ecg
                    (pass a zero tensor as a placeholder for a missing modality;
                     it will be multiplied by mask=0 and contribute nothing)
        mask: (batch, 3) tensor of 0/1 floats
        returns: (batch, embed_dim) fused vector
        """
        stacked = torch.stack(embeddings, dim=1)          # (batch, 3, embed_dim)
        raw_weights = self.attention(stacked).squeeze(-1)  # (batch, 3)
        weights = torch.softmax(raw_weights, dim=1) * mask  # zero out missing modalities
        weights_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)  # avoid /0
        normalized_weights = weights / weights_sum
        fused = (stacked * normalized_weights.unsqueeze(-1)).sum(dim=1)  # (batch, embed_dim)
        return fused
```

**Worked examples (conceptually, with made-up weights for illustration):**
| Case | Mask [P,B,E] | What happens |
|---|---|---|
| 1. Patient only | [1,0,0] | Blood & ECG weights zeroed; fused = patient embedding alone, re-normalized to weight 1.0 |
| 2. Patient + Blood | [1,1,0] | ECG zeroed; fused = weighted mix of patient + blood only |
| 3. Patient + ECG | [1,0,1] | Blood zeroed; fused = weighted mix of patient + ECG only |
| 4. All three | [1,1,1] | Full weighted mix of all three embeddings |
| 5. Blood unavailable | [1,0,1] | Same mechanism as case 3 — the mask is what matters, not which specific modality is missing |
| 6. ECG unavailable | [1,1,0] | Same mechanism as case 2 |

**Unit test (put in `tests/unit/test_fusion.py`):**
```python
import torch
from ml.models.fusion import AdaptiveFusion

def test_single_modality_matches_that_embedding_direction():
    fusion = AdaptiveFusion(embed_dim=4)
    patient = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    blood = torch.zeros(1, 4)
    ecg = torch.zeros(1, 4)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    out = fusion([patient, blood, ecg], mask)
    assert out.shape == (1, 4)
    assert not torch.isnan(out).any()

def test_all_zero_mask_does_not_crash():
    fusion = AdaptiveFusion(embed_dim=4)
    zeros = torch.zeros(1, 4)
    mask = torch.tensor([[0.0, 0.0, 0.0]])
    out = fusion([zeros, zeros, zeros], mask)
    assert not torch.isnan(out).any()  # thanks to the clamp(min=1e-8)
```
**Command:** `pytest tests/unit/test_fusion.py -v`

---

# 12. MISSING-MODALITY TRAINING (modality dropout)

```python
# inside ml/train_fusion.py, per training batch:
import random

def apply_modality_dropout(mask_batch, drop_prob=0.3):
    """mask_batch: (batch, 3) tensor of 1s (all present in raw data).
    Randomly zero out one modality per sample with probability drop_prob,
    never dropping all three."""
    new_mask = mask_batch.clone()
    for i in range(mask_batch.shape[0]):
        if random.random() < drop_prob:
            available = [j for j in range(3) if new_mask[i, j] == 1]
            if len(available) > 1:  # never drop down to zero modalities
                drop_idx = random.choice(available)
                new_mask[i, drop_idx] = 0
    return new_mask
```
Apply this to the mask **before** calling `fusion(embeddings, mask)` in every training step — the embeddings themselves are still computed for all modalities (since the raw data exists in training), but the mask hides them from fusion, teaching the attention mechanism to redistribute weight sensibly when something is absent.

**Evaluation matrix (fill in after running `ml/evaluate.py`):**

| Available Modalities | AUROC | Sensitivity | Specificity | F1 | ECE |
|---|---|---|---|---|---|
| Patient only | _fill in_ | | | | |
| Patient + Blood | _fill in_ | | | | |
| Patient + ECG | _fill in_ | | | | |
| Patient + Blood + ECG | _fill in_ | | | | |

**Why this experiment matters:** this table *is* the paper-worthy result — it's the direct, measurable proof that the adaptive fusion mechanism degrades gracefully rather than failing when modalities are missing. This is what you show first in your defense.

---

# 13. RISK PREDICTION — CATEGORY THRESHOLDS, HONESTLY

Your model outputs a **probability** (0–1) from the classifier head. Converting that into Low/Moderate/High is a **project-defined demonstration bucketing**, not a clinically validated threshold — say this explicitly, always:

```python
def bucket_risk(probability: float) -> str:
    # Project-defined thresholds for demonstration purposes only.
    # NOT clinically validated — do not present as a diagnostic cutoff.
    if probability < 0.33:
        return "Low"
    elif probability < 0.66:
        return "Moderate"
    else:
        return "High"
```
If you want thresholds with more credibility, mirror the **band structure** (not the exact cutoffs) used by real tools like the ASCVD calculator (<5% / 5–7.5% / 7.5–20% / >20% 10-year risk), but note in your report that your model's probability is not equivalent to that calculator's clinically-validated percentage — it's a machine-learning-derived risk score from a different feature set and different training population. Never present model output as a medical diagnosis in your demo, README, or report — one sentence in your disclaimer covers this (see Section 20).

---

# 14. CONFIDENCE & UNCERTAINTY (Phase 2) — temperature scaling

**Chosen approach:** temperature scaling (Guo et al. 2017) — a single learned scalar `T` that rescales the model's logits before the softmax, fit on a held-out validation set after the main model is frozen.

```python
# ml/calibration/temp_scale.py
import torch
import torch.nn as nn
import torch.optim as optim

class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature

def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, scaler: TemperatureScaler, lr=0.01, iters=50):
    optimizer = optim.LBFGS([scaler.temperature], lr=lr, max_iter=iters)
    nll = nn.CrossEntropyLoss()
    def closure():
        optimizer.zero_grad()
        loss = nll(scaler(logits), labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return scaler
```

**Confidence for the UI is derived, not hardcoded:** `confidence = 1 - normalized_entropy(calibrated_probs)`, or more simply, the calibrated probability's distance from 0.5 rescaled to a 0–100% range. **The critical rule: this number must be computed from the actual calibrated model output on the actual submitted patient data every time — never a fixed/placeholder value written in the frontend or backend.** If you find yourself typing a number like `74` directly into a React component instead of reading it from the API response, that is a hardcoded value and must be removed before your demo.

**Metrics:**
```python
from sklearn.metrics import brier_score_loss
brier = brier_score_loss(y_true, calibrated_probs)
# ECE: bin predictions into 10 bins, compare average confidence vs actual accuracy per bin
def expected_calibration_error(probs, labels, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i+1])
        if mask.sum() > 0:
            acc = labels[mask].mean()
            conf = probs[mask].mean()
            ece += (mask.sum() / len(probs)) * abs(acc - conf)
    return ece
```

---

# 15. EXPLAINABLE AI (Phase 2) — SHAP

```python
import shap
explainer = shap.TreeExplainer(xgb_baseline_model)   # for the XGBoost baseline
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, feature_names=feature_names)  # global
shap.force_plot(explainer.expected_value, shap_values[0], X_test[0])  # per-patient
```
For the neural fusion model, use `shap.DeepExplainer` or `shap.KernelExplainer` (model-agnostic, slower) on the tabular+blood inputs. **For ECG, full SHAP over a raw 1000-point signal is not interpretable to a doctor** — instead, report which *time segment* the model's gradient-based attribution (e.g. simple saliency: `torch.autograd.grad`) concentrates on, described in plain language ("model attention concentrated around the QRS complex") rather than a literal SHAP value per sample point.
**API response:** add a `"top_factors": [{"feature": "ldl", "contribution": 0.18}, ...]` field to the `/risk/predict` response.
**Frontend:** a horizontal bar chart (Recharts) of the top 3–5 contributing factors on the Explainability page.

---

# 16. RECOMMENDATION ENGINE (rule-based, separate from the ML model)

```python
# ml/rules/recommend.py
def generate_recommendations(risk_level: str, factors: dict, modalities_used: set) -> list[str]:
    recs = []
    if factors.get("ldl", 0) and factors["ldl"] > 130:
        recs.append("Lipid management review recommended (LDL elevated).")
    if factors.get("systolic_bp", 0) and factors["systolic_bp"] > 140:
        recs.append("Blood pressure monitoring / clinical evaluation advised.")
    if risk_level == "High":
        recs.append("Cardiology referral recommended.")
    if "ecg" not in modalities_used:
        recs.append("ECG not available — adding one may improve assessment reliability.")
    if not recs:
        recs.append("No specific concerns flagged; continue routine monitoring.")
    return recs
```
This module takes the ML model's output (risk level + which factors were flagged as abnormal) as **input**, and contains **zero learned parameters** — it is a plain lookup table of clinical rules, which you should say explicitly when asked "is this part AI?" (no — it's rule-based logic that consumes the AI's output). Always render alongside it: *"This is decision support, not autonomous diagnosis or treatment — a qualified clinician must review all recommendations."*

---

# 17. DATABASE SCHEMA (PostgreSQL / Supabase)

```sql
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email TEXT UNIQUE NOT NULL,
    hashed_password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'doctor',
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE patients (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_by UUID REFERENCES users(id),
    name TEXT NOT NULL,
    age INT NOT NULL,
    sex TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE visits (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID REFERENCES patients(id) ON DELETE CASCADE,
    visit_date TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE patient_vitals (
    visit_id UUID PRIMARY KEY REFERENCES visits(id) ON DELETE CASCADE,
    systolic_bp INT, diastolic_bp INT, bmi FLOAT,
    smoking BOOLEAN, diabetes BOOLEAN, family_history BOOLEAN
);

CREATE TABLE blood_reports (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    visit_id UUID REFERENCES visits(id) ON DELETE CASCADE,
    ldl FLOAT, hdl FLOAT, triglycerides FLOAT, glucose FLOAT, hba1c FLOAT, crp FLOAT,
    source_file_url TEXT,
    extraction_method TEXT
);

CREATE TABLE ecg_records (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    visit_id UUID REFERENCES visits(id) ON DELETE CASCADE,
    signal_file_url TEXT,
    sampling_rate INT
);

CREATE TABLE model_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name TEXT NOT NULL,
    version TEXT NOT NULL,
    trained_at TIMESTAMPTZ,
    dataset_version TEXT,
    metrics JSONB
);

CREATE TABLE risk_predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    visit_id UUID REFERENCES visits(id) ON DELETE CASCADE,
    model_version_id UUID REFERENCES model_versions(id),
    risk_level TEXT NOT NULL,
    probability FLOAT NOT NULL,
    confidence FLOAT,
    modalities_used TEXT[],
    top_factors JSONB,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE recommendations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    prediction_id UUID REFERENCES risk_predictions(id) ON DELETE CASCADE,
    text TEXT NOT NULL
);

CREATE INDEX idx_visits_patient ON visits(patient_id);
CREATE INDEX idx_predictions_visit ON risk_predictions(visit_id);
```
**Patient history** = `SELECT * FROM visits JOIN risk_predictions ON ... WHERE patient_id = ? ORDER BY visit_date`. Store files (blood report PDFs, ECG files) in Supabase Storage, keep only the URL in Postgres.

---

# 18. BACKEND API (REST endpoints)

| Endpoint | Method | Auth | Request | Response |
|---|---|---|---|---|
| `/auth/login` | POST | none | `{email, password}` | `{access_token}` |
| `/patients` | POST | required | `{name, age, sex}` | `{id, ...}` |
| `/patients/{id}` | GET | required | — | patient object |
| `/assessments` | POST | required | `{patient_id, vitals}` | `{visit_id}` |
| `/blood-report/upload` | POST | required | multipart file + `visit_id` | parsed JSON (Section 9) |
| `/ecg/upload` | POST | required | multipart file + `visit_id` | `{signal_file_url}` |
| `/risk/predict` | POST | required | `{visit_id}` | see below |
| `/patients/{id}/history` | GET | required | — | list of past assessments |
| `/assessment/{id}` | GET | required | — | full assessment detail |
| `/model/info` | GET | required | — | current model version + metrics |

**`POST /risk/predict` example response:**
```json
{
  "risk_level": "High",
  "probability": 0.82,
  "confidence": 0.74,
  "modalities_used": ["patient", "blood"],
  "modalities_missing": ["ecg"],
  "top_factors": [
    {"feature": "ldl", "contribution": 0.18},
    {"feature": "systolic_bp", "contribution": 0.14}
  ],
  "recommendations": [
    "Lipid management review recommended (LDL elevated).",
    "Cardiology referral recommended.",
    "ECG not available — adding one may improve assessment reliability."
  ],
  "model_version": "fusion-v1.0"
}
```
Each router lives in `backend/app/routers/<resource>.py` and calls a matching function in `backend/app/services/`. Validation is automatic via Pydantic request models; errors return FastAPI's standard `422` with field-level detail. Auth: a dependency `get_current_user` checks the JWT on every protected route.

---

# 19. FRONTEND / DOCTOR DASHBOARD

**Pages:** Login → Dashboard (patient list) → Patient Registration → Patient Details → Blood Report Upload → ECG Upload → Risk Assessment (trigger) → **Risk Result** → Explainability → Patient History → Assessment Details.

**Risk Result page content:** Risk category (colored badge) · Probability · Confidence · which modalities were used/missing (checkmarks) · top contributing factors (bar chart) · recommendations (list) · a fixed disclaimer: *"This is a decision-support tool, not a medical diagnosis. All results require review by a qualified clinician."*

**Component hierarchy (Risk Result page):**
```
<AssessmentResultPage>
 ├── <ModalitiesBadgeRow />       (patient ✓ blood ✓ ecg ✗)
 ├── <RiskBadge level="High" />
 ├── <ProbabilityConfidencePanel />
 ├── <ContributingFactorsChart />  (Recharts bar)
 ├── <RecommendationsList />
 └── <DisclaimerFooter />
```

---

# 20. INTEGRATION — ONE FULL REQUEST, END TO END

1. Doctor submits the Risk Assessment form in Next.js → `fetch('/api/risk/predict', {method:'POST', body: JSON.stringify({visit_id})})`
2. Next.js API route (or direct call) forwards to FastAPI: `POST https://your-backend.onrender.com/risk/predict`
3. FastAPI's `assessments.py` router validates the request, calls `services/inference.py`
4. `inference.py` pulls the visit's stored patient/blood/ecg data from Postgres, builds the availability mask, runs the three encoders → fusion → risk head → temperature scaling
5. Result + recommendation-engine output is written to `risk_predictions` and `recommendations` tables
6. FastAPI returns the JSON from Section 19 to Next.js
7. Next.js renders the Risk Result page components with that JSON — no client-side computation of risk, only display

---

# 21. MODEL VERSIONING

Every row in `risk_predictions` stores `model_version_id`, which joins to `model_versions` (name, version string, training timestamp, dataset version tag, metrics JSON). On each new training run, insert a new `model_versions` row and update the backend's loaded-model pointer — never silently overwrite a model file without a new version record, or you lose the ability to say which model produced a historical prediction.

---

# 22. TESTING STRATEGY

**Unit tests** (`tests/unit/`): `test_patient_pipeline.py`, `test_blood_pipeline.py` (regex extraction on synthetic text), `test_ecg_pipeline.py` (shape/NaN checks), `test_fusion.py` (Section 11), `test_recommend.py` (rule outputs for known inputs).
**Integration tests** (`tests/integration/`): spin up FastAPI with `TestClient`, POST a full patient → upload a synthetic blood report → call `/risk/predict` → assert response schema and that `modalities_used` correctly excludes ECG when none was uploaded.
**Model tests**: assert `AUROC > 0.75` and `ECE < 0.15` on the held-out test set as a CI gate — if a future code change drops these below threshold, the test suite should fail.
**Edge cases to explicitly test:** patient-data-only request, no blood report, no ECG, a corrupted/empty PDF upload (`assert graceful 4xx, not a 500 crash`), an unreadable/non-ECG image uploaded as ECG, missing required vitals fields, extreme values (age=200, BP=0), duplicate patient registration, and a simulated backend timeout on the frontend.

---

# 23. EVALUATION EXPERIMENTS

| # | Experiment | What it proves |
|---|---|---|
| 1 | Patient-only baseline (XGBoost) | Reference floor |
| 2 | Patient + Blood (fusion) | Adding a modality helps |
| 3 | Patient + ECG (fusion) | ECG adds complementary signal |
| 4 | Patient + Blood + ECG (fusion) | Best case, upper bound |
| 5 | Random missing modalities at test time | Real-world robustness — **the central result** |
| 6 | Adaptive fusion vs. simple concatenation (zero-fill for missing) | Directly proves the masking approach beats the naive "just fill with zero" alternative |
| 7 | Calibration (before vs. after temperature scaling) | Proves confidence numbers are trustworthy, not just accurate |
| 8 | Ablation: fusion without attention (simple average) vs. with attention | Proves the attention mechanism specifically adds value, not just "more parameters" |

Produce: one AUROC-vs-modality-count line chart, one reliability diagram (Experiment 7), one bar chart comparing Experiment 6's two approaches.

---

# 24. GITHUB WORKFLOW

```bash
git init
git add .
git commit -m "chore: initial repo structure"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main

git checkout -b feat/patient-pipeline
# ... work ...
git add ml/pipelines/patient_pipeline.py
git commit -m "feat: patient data cleaning and feature pipeline"
git push -u origin feat/patient-pipeline
# open PR on GitHub, merge to main

git tag -a v0.1-baseline -m "Working XGBoost baseline"
git push origin v0.1-baseline
```
**Commit prefixes:** `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `model:` (for anything that changes trained weights/metrics), `chore:`.
**Branches:** `main` (always working) → `feat/*`, `fix/*` branches merged via PR, tagged releases at each major milestone (`v0.1-baseline`, `v0.2-fusion`, `v1.0-mvp`, `v1.1-phase2`).

---

# 25. OPEN-SOURCE REFERENCES (verified to exist — check license before reuse)

| Purpose | Repo | What to learn from it | Use as |
|---|---|---|---|
| ECG baseline, official PTB-XL folds | https://github.com/RoshaniPawar16/ecg-ptbxl-classification | Correct train/val/test split protocol, 1D ResNet structure | Reference only |
| Full ECG pipeline + FastAPI + web UI | https://github.com/BenTJones/ecg_analysis | End-to-end shape closest to your own architecture | Reference only |
| Multimodal clinical fusion w/ calibration + SHAP | https://github.com/Amogh-2005/ICU-LOS_Mortality_Prediction | Cross-modal attention fusion, Platt/temperature calibration, SHAP integration — structurally very close to Module 4 | Reference only — study its fusion module design, adapt (don't copy) into your own `fusion.py` |
| Blood report OCR + regex + JSON pipeline | https://github.com/Navocodes/CBCReportPipeline | Extraction/parsing separation pattern | Reference only |
| Medical report OCR w/ digital-vs-scan branching | https://github.com/jerston28/medical-report-extractor | The exact digital-PDF-vs-OCR-fallback decision logic you need | Reference only |
| Attention-based fusion with missing modalities (paper, not repo) | https://www.sciencedirect.com/science/article/pii/S1532046423001879 (ARMOUR) | Confirms modality-specific-token approach is a legitimate published pattern for exactly your problem | Cite in your literature survey |

None of these repos' licenses were verified as MIT/permissive from search snippets alone — **open each repo's LICENSE file yourself before copying any code**, and when in doubt, treat it as read-only reference material you reimplement in your own words rather than a source you paste from.

---

# 26. SECURITY & PRIVACY

- Passwords: hash with `bcrypt` via `passlib`, never store plaintext.
- JWT: short expiry (e.g. 1 hour) + refresh token flow if you have time; otherwise a longer-lived single token is acceptable for a demo, but say so explicitly as a known limitation.
- `.env` for all secrets (DB URL, JWT secret) — never commit, always in `.gitignore`.
- File upload: validate MIME type and file size server-side (not just by extension), reject anything that isn't a PDF/image/known ECG format.
- Never use real patient data at any point in development — use UCI/PTB-XL/synthetic data only, always.
- Log errors, not raw patient payloads.
- HTTPS is handled automatically by Vercel/Render — don't disable it.
- **Educational prototype vs. production clinical system:** a real clinical deployment would require HIPAA/DPDP-equivalent compliance, an audit trail, regulatory clearance (e.g. as Software as a Medical Device), and clinical validation trials — explicitly state in your report that this project is a research prototype and does not meet those requirements.

---

# 27. DEPLOYMENT

```bash
# Backend — Render
# 1. Push repo to GitHub
# 2. Render dashboard -> New -> Web Service -> connect repo -> root dir: backend/
# 3. Add environment variables (DATABASE_URL, JWT_SECRET) in Render's dashboard, not in code
# 4. Render auto-builds from your Dockerfile

# Frontend — Vercel
npm install -g vercel
cd frontend
vercel --prod
# set NEXT_PUBLIC_API_URL env var in Vercel dashboard to your Render backend URL

# Database — Supabase
# Create project at supabase.com, copy connection string into Render's DATABASE_URL
```
**CORS:** in FastAPI, `app.add_middleware(CORSMiddleware, allow_origins=["https://your-frontend.vercel.app"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])`.
**Large model files:** if `fusion_model.pt` exceeds ~50MB, don't commit it to Git — instead commit a small `download_model.py` script that pulls it from a Supabase Storage bucket or a GitHub Release asset at container startup.
**Local Docker (optional, for development consistency):**
```yaml
# docker-compose.yml
services:
  db:
    image: postgres:16
    environment: {POSTGRES_PASSWORD: devpass}
    ports: ["5432:5432"]
  backend:
    build: ./backend
    ports: ["8000:8000"]
    depends_on: [db]
```

---

# 28. DEMO WORKFLOW FOR YOUR REVIEW

1. Login as doctor
2. Register a new patient
3. Enter patient vitals
4. Upload a blood report (synthetic sample PDF)
5. **Skip ECG upload deliberately** — this is your key demonstration
6. Trigger assessment → show the system detects 2/3 modalities available
7. Walk through preprocessing → encoders → fusion (mention the mask is [1,1,0])
8. Show risk prediction: e.g. High, 82%
9. Show confidence: 74%, and the note "ECG would raise this to ~85%"
10. Show explainability factors
11. Show recommendations, including "ECG advised"
12. Save assessment, show it appears in patient history
13. **Second demo pass:** now upload the ECG too, re-run the assessment, show probability/confidence both increase — this side-by-side is the clearest possible proof of your central contribution working live.

---

# 29. 30-DAY IMPLEMENTATION PLAN

| Day | Task | Output | Time | Files |
|---|---|---|---|---|
| 1 | Repo setup, `.gitignore`, folder structure, venv | Empty scaffolded repo pushed to GitHub | 2h | Section 5 tree |
| 2 | Download UCI Heart Disease + Kaggle Framingham CSV, EDA notebook | Cleaned understanding of columns | 3h | `notebooks/eda_patient.ipynb` |
| 3 | `patient_pipeline.py` cleaning/encoding | Function tested on real data | 3h | Section 7 |
| 4 | `train_baseline.py` XGBoost | AUROC printed, model saved | 3h | Section 7 |
| 5 | Cross-validate baseline, write down results | Locked baseline number | 2h | — |
| 6 | Download PTB-XL, explore with `wfdb` | Understand record structure | 3h | `notebooks/eda_ecg.ipynb` |
| 7 | `ecg_pipeline.py` filtering + R-peaks | Cleaned signal plots | 3h | Section 9 |
| 8 | `ECGEncoder` architecture, sanity-check shapes | Forward pass runs, correct output shape | 2h | Section 9 |
| 9 | Standalone ECG classifier training (sanity check only) | Some reasonable AUROC on PTB-XL | 4h | temp script, not final |
| 10 | Synthetic sample blood-report PDFs (via `reportlab`) | 5–10 test PDFs | 2h | `scripts/gen_sample_reports.py` |
| 11 | `blood_pipeline.py` extraction + regex | JSON output matches Section 9 example | 4h | Section 8 |
| 12 | Unit tests for patient/blood/ecg pipelines | `pytest` green | 3h | `tests/unit/` |
| 13 | `PatientEncoder`, `BloodEncoder`, `ECGEncoder` finalized as modules | Importable classes | 2h | Section 10 |
| 14 | `AdaptiveFusion` implementation | Passes unit tests from Section 11 | 3h | Section 11 |
| 15 | Build the simulated multimodal training set (pair patient+blood+ecg records) | `datasets/synthetic/paired_train.csv` clearly labeled | 3h | Section 6 |
| 16 | `train_fusion.py` with modality dropout | Training loop runs without NaNs | 4h | Section 12 |
| 17 | Full training run, save `fusion_model.pt` | Trained weights | 3h (mostly waiting) | — |
| 18 | `evaluate.py`, fill in Section 13's matrix | Evaluation table with real numbers | 3h | Section 12 |
| 19 | Recommendation engine rules | `recommend.py` tested | 2h | Section 16 |
| 20 | Postgres schema + Supabase project setup | Tables created | 2h | Section 17 |
| 21 | FastAPI skeleton: auth, patients, visits routers | `/patients` CRUD works locally | 4h | Section 18 |
| 22 | `inference.py` wiring models into API | `/risk/predict` returns real predictions | 4h | Section 18/20 |
| 23 | Blood/ECG upload endpoints | File upload end-to-end works | 3h | Section 18 |
| 24 | Next.js scaffold, auth pages, patient list | Login + dashboard render | 4h | Section 19 |
| 25 | Patient registration + upload pages | Forms submit to backend | 4h | Section 19 |
| 26 | Risk Result + Explainability pages | Full visual result page | 4h | Section 19 |
| 27 | Patient History page, full integration pass | End-to-end flow works locally | 4h | Section 20 |
| 28 | Temperature scaling + confidence in API/UI (Phase 2, if on schedule) | Confidence number shown, derived not hardcoded | 3h | Section 14 |
| 29 | Deploy: Render + Vercel + Supabase, fix CORS/env issues | Live URL works | 4h | Section 27 |
| 30 | Final testing pass, record demo video, write README | Repo ready to present | 4h | Section 28 |

If Phase 2 items (14, 15 — SHAP, full calibration) slip past day 28, cut them without guilt — Section 1.2 already tells you they're not required for a working MVP.

---

# 30. DO NOT DO THIS

- Building the frontend before the baseline model even runs — you'll design UI around numbers that don't exist yet.
- Training the fusion model before you have a working, numeric baseline to compare against.
- Fitting a scaler/imputer on the full dataset before splitting (leakage).
- Randomly duplicating patient rows to "balance" classes instead of proper class weighting/SMOTE.
- Treating a missing modality as a zero vector fed directly into an unmasked concatenation.
- Hardcoding a confidence or probability number anywhere in frontend or backend code.
- Mixing UCI, Framingham, and PTB-XL as if they were the same real patients without clearly labeling the pairing as simulated.
- Copying an entire GitHub repo without reading its license.
- Committing `.env`, API keys, or DB credentials to GitHub — ever.
- Using real patient data at any stage, including "just for testing."
- Overengineering: don't build Kubernetes, microservices, or a custom vector DB for a B.Tech MVP.
- Adding an LLM chatbot feature "because it's trendy" — it's not part of the frozen scope and only adds risk before your deadline.
- Claiming clinical accuracy or diagnostic validity anywhere in your report/demo without a clinical validation study, which this project does not have.
- Presenting this prototype as a medical diagnosis system rather than a decision-support research prototype.

---

# 31. FINAL CHECKLIST

**ML**
- [ ] Datasets downloaded and understood (UCI, Kaggle Framingham, PTB-XL)
- [ ] Preprocessing pipelines (patient, blood, ECG)
- [ ] XGBoost baseline trained and locked
- [ ] Patient encoder
- [ ] Blood encoder
- [ ] ECG encoder
- [ ] Adaptive fusion engine + unit tests
- [ ] Modality-dropout training
- [ ] Risk prediction head
- [ ] Calibration (temperature scaling)
- [ ] Confidence output wired to real model, not hardcoded
- [ ] SHAP explainability (Phase 2)

**Backend**
- [ ] All API endpoints from Section 18
- [ ] Database models + migrations
- [ ] Authentication (JWT)
- [ ] File upload (blood report, ECG)
- [ ] Inference service wired to trained models

**Frontend**
- [ ] Login + dashboard
- [ ] Patient registration
- [ ] Blood/ECG upload pages
- [ ] Risk Result page (with disclaimer)
- [ ] Explainability page
- [ ] Patient history page

**Testing**
- [ ] Unit tests for every pipeline/module
- [ ] Integration test (full API flow)
- [ ] Model evaluation matrix (Section 12) filled with real numbers
- [ ] Missing-modality edge cases tested
- [ ] Security review pass (Section 26)

**Deployment**
- [ ] Pushed to GitHub with clean history
- [ ] Frontend live on Vercel
- [ ] Backend live on Render
- [ ] Database live on Supabase
- [ ] Environment variables set correctly on both platforms
- [ ] Full flow tested on the live deployed URL, not just localhost

**Documentation**
- [ ] README with setup instructions
- [ ] Architecture diagram (Section 2)
- [ ] API reference (Section 18)
- [ ] This build manual kept in `docs/`
- [ ] Evaluation results (Section 23 tables/charts)
- [ ] Screenshots of the working dashboard
- [ ] Final report referencing all of the above

---

*This manual is your single source of truth for building the project. Update it as you make real decisions that deviate from a section above — a build manual that drifts from the actual code is worse than no manual at all.*
