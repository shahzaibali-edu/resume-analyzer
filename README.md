# 📄 Resume Analyzer

An AI-powered resume analysis tool built with **Streamlit**, **spaCy**, **Sentence Transformers**, and a fine-tuned **DistilBERT** classifier. It gives job seekers an explainable resume strength score and helps hiring companies rank candidates against a job description — all running locally, with no API keys required.

---

## ✨ Features

### 👤 End User Tab — Resume Strength Analyzer
- Upload any PDF resume and get an instant **0–100 strength score** broken down into:
  - Contact completeness
  - Section presence (Experience, Education, Skills, etc.)
  - Skill density
  - Quantification score (via fine-tuned DistilBERT classifier)
  - Action verb usage
  - Experience depth (via spaCy NER)
- **Optional JD comparison:** paste a Job Description to get:
  - Semantic similarity score (MiniLM embeddings + cosine similarity)
  - Section-level similarity breakdown
  - Colour-coded skill gap analysis (✅ present / ❌ missing)
  - Experience requirement extraction and gap check
  - Degree requirement detection

### 🏢 Bulk Ranker Tab — Hiring Company Tool
- Upload multiple PDF resumes + one Job Description
- Automatically ranks all candidates by overall match score
- Displays a sortable summary table (Overall %, Semantic %, Skill Match %, Strength /100)
- CSV download of full rankings
- Per-candidate collapsible detail view with full breakdown, skill gaps, and contact info

---

## 🏗️ Architecture

| File | Role |
|---|---|
| `app.py` | Streamlit UI — two-tab layout (End User + Bulk Ranker) |
| `analyzer.py` | Core analysis engine — extraction, scoring, JD comparison |
| `parser.py` | PDF text extraction with two-column layout detection |
| `run.py` | Startup wrapper — eagerly loads ML models on the main thread to prevent Windows crashes |
| `skills.csv` | Curated skill dictionary for regex-based skill matching |
| `train/` | Training scripts and dataset for the quantification classifier |
| `.streamlit/config.toml` | Streamlit config (disables file watcher for stability) |

---

## 🧠 ML Models

| Model | Purpose |
|---|---|
| [`shahzaibali-24/resume-quantization-model`](https://huggingface.co/shahzaibali-24/resume-quantization-model) | Fine-tuned DistilBERT binary classifier: detects quantified resume bullets. F1=0.97, Precision=1.0. **Auto-downloaded from HuggingFace Hub on first run.** |
| `all-MiniLM-L6-v2` (Sentence Transformers) | Semantic similarity between resume and JD via cosine similarity on 384-dim embeddings |
| `en_core_web_lg` (spaCy) | Named entity recognition — extracts organizations and dates from Experience/Education sections |

---

## 🚀 Setup & Running

### 1. Clone the repository
```bash
git clone https://github.com/shahzaibali-edu/resume-analyzer.git
cd resume-analyzer
```

### 2. Create and activate a virtual environment
```bash
# Create
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (macOS/Linux)
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model
```bash
python -m spacy download en_core_web_lg
```

### 5. Run the app
```bash
# Recommended — loads ML models safely on the main thread (avoids Windows crashes)
python run.py

# Alternative (may cause issues on Windows with GPU/C-extension libraries)
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

> **First run note:** The DistilBERT quantification model (~255 MB) will be downloaded automatically from HuggingFace Hub and cached locally. This only happens once.

---

## 📦 Model Weights

The fine-tuned DistilBERT classifier is hosted on HuggingFace Hub and **downloaded automatically on first run** — no manual setup required:

> 🤗 **[shahzaibali-24/resume-quantization-model](https://huggingface.co/shahzaibali-24/resume-quantization-model)**

The model (~255 MB) is cached locally by HuggingFace after the first download. If the download fails for any reason (no internet, private network, etc.), the app automatically falls back to a regex heuristic for quantification scoring with no extra steps needed.

---

## 🗂️ Training the Quantification Classifier

> This section is only needed if you want to **retrain the model** (e.g. on new data or to experiment). The app downloads the pre-trained weights from HuggingFace automatically — no training required to use the app.

The training scripts live in `train/`:

```bash
pip install -r train/requirements_train.txt
python train/train_classifier.py
```

The script will:
- Fine-tune `distilbert-base-uncased` for binary resume bullet classification
- Save weights to `quantification_model/` in the project root
- Output training curve plots for inspection

**Dataset:** `train/bullets_clean.csv` — 609 labeled resume bullet points (manual + AI-assisted labeling, corrected for class imbalance).

**Results:** Accuracy 99% · F1=0.97 · Precision=1.0 · Recall=0.94 on the held-out validation set.

---

## 🛣️ Roadmap

- [ ] OCR support for scanned PDFs (`pytesseract` + `pdf2image` fallback)
- [ ] JobBERT NER-based skill extraction (replacing `skills.csv` dictionary matching)
- [ ] Bulk ranker: score threshold filter slider
- [ ] Streamlit session state caching (avoid re-running analysis on JD change)
- [ ] Resume section classifier (ML-based, replacing regex header detection)

---

## 🧰 Tech Stack

- **[Streamlit](https://streamlit.io/)** — Web UI framework
- **[pdfplumber](https://github.com/jsvine/pdfplumber)** — PDF text extraction
- **[spaCy](https://spacy.io/)** — Named entity recognition
- **[Sentence Transformers](https://www.sbert.net/)** — Semantic embeddings
- **[HuggingFace Transformers](https://huggingface.co/docs/transformers)** — DistilBERT fine-tuning
- **[PyTorch](https://pytorch.org/)** — ML training backend
- **[scikit-learn](https://scikit-learn.org/)** — Utility metrics

---

## 👥 Authors

Built as a group semester project by:

- **Shahzaib Ali** — [@shahzaibali-24](https://github.com/shahzaibali-24)
- **Ahtisham Ul Afzal**

---

## 📝 License

MIT License. See `LICENSE` for details.
