# Resume Analyzer — Architecture & Progress Log

---

## 1. Document Parsing & Preprocessing

- **File:** `parser.py`
- **Library:** `pdfplumber`
- **Details:** Extracts raw text from uploaded PDF resumes. Uses `x_tolerance=1` to correctly identify spaces in modern resume fonts. Resets file pointer via `seek(0)` before reading to support Streamlit's `UploadedFile` object. Returns `None` if extracted text is under 100 characters, signalling a scanned/image-based PDF.
- **Known gap:** No OCR support yet. Scanned PDFs silently fail.

### 1.1 Two-Column Layout Detection & Parsing *(NEW)*

- **Problem:** `pdfplumber`'s default `extract_text()` reads left-to-right across the full page width, merging sidebar content (contact info, skills) with main content (work experience) into garbled text. Section headers like `WORK EXPERIENCE` at `x0=232` were landing in the wrong column when using the naive `page.width / 2` midpoint, making section detection fail entirely.
- **Fix:** Replaced the default extraction path with an auto-detected column split for two-column PDFs.
- **Algorithm:**
  1. Extract all words with bounding boxes via `extract_words()`
  2. Build a sorted histogram of unique `x0` positions
  3. Scan left-to-right for the first horizontal gap ≥ 15pts in the range 10%–55% of page width — this is the column gutter
  4. Assign every word to left or right column using `x0 < split_x` only (no margin, no `x1` check — prevents words from being silently dropped at the boundary)
  5. Group words into lines by `round(top / 3)` tolerance and concatenate
  6. Output: right column first (main content), then left column (sidebar)
- **Why right column first:** Most modern resume templates place Experience/Education in the right column and contact/skills in the left sidebar. Putting the main content first ensures the section splitter finds headers like `WORK EXPERIENCE` before encountering contact noise.
- **Fallback:** Single-column resumes still use `extract_text(x_tolerance=1)` — the two-column path only activates when both columns have substantial word counts.
- **Bugs fixed along the way:**
  - Bug 1: `page.width / 2` midpoint cut through main content for resumes with narrow sidebars (e.g., sidebar at x0=30–170, main content at x0=232 — midpoint 306 threw `WORK EXPERIENCE` into the left pile)
  - Bug 2: Taking the *largest* gap instead of *first* gap picked the wrong boundary (found a 26pt gap inside the main content column rather than the 22pt gutter)
  - Bug 3: Using `x1 <= split_x - 10` silently dropped words straddling the boundary, truncating section headers like `CAREER OBJECTIVE` to just `CAREER`

---

## 2. Information Extraction (`analyzer.py`)

### 2.1 Section Splitting
- **Technique:** Regex with multiline anchors (`(?im)^`)
- **Headers detected:** Experience, Education, Skills, Projects, Certifications, Summary — plus variants: `Work Experience`, `Work History`, `Professional Experience`, `Career Objective`, `Technical Skills`, `Core Competencies`
- **Fallback:** If no headers found, returns `{'full_text': text}` and the rest of the pipeline degrades gracefully.

### 2.2 Skill Extraction
- **Technique:** Curated dictionary matching via regex lookaround assertions
- **Source:** `skills.csv` loaded once and cached via `@st.cache_data`
- **Why lookaround not `\b`:** Standard word boundaries fail on skills with special characters (`C++`, `.NET`, `TCP/IP`). Pattern: `(?<![a-z0-9])skill(?![a-z0-9])`
- **Known gap:** Still rule-based. No contextual understanding. Planned upgrade to JobBERT NER (see TODO).

### 2.3 Named Entity Recognition — Organizations & Dates
- **Model:** `spaCy en_core_web_lg`
- **Scoping:** NER is run only on the Experience + Education sections (when available) to reduce hallucinations on the rest of the resume.
- **Filters:** `_ORG_BLACKLIST` removes common false positives (`GPA`, `AI`, `BS`, `API`, etc.). Entities over 50 chars or containing bullet characters are dropped.
- **Sanitization:** `\ufffd` (unicode replacement char from garbled PDFs) and `\x00` (null bytes) are stripped before passing text to spaCy's C extension to prevent Windows segfaults.

### 2.4 Contact Extraction
- **Technique:** Regex
- **Extracts:** Email, phone (international formats), LinkedIn URL
- **Note:** LinkedIn is only extracted when a full `linkedin.com/in/...` URL is present. The word "LinkedIn" alone does not count — this is intentional and correct.

---

## 3. Resume Strength Scoring — No JD Required *(NEW)*

- **Entry point:** `analyze_resume_standalone(resume_text)` → returns a single structured dict
- **Score range:** 0–100, fully explainable (no black box)
- **Breakdown per dimension:**

| Dimension | Max pts | Method |
|---|---|---|
| Contact completeness | 10 | Email (3) + Phone (3) + LinkedIn (4) |
| Section presence | 20 | 4 pts per key section found (Experience, Education, Skills, Summary, Projects) |
| Skill density | 20 | Skills per 1000 words, capped to prevent skill-dump gaming |
| Quantification | 25 | Fine-tuned DistilBERT classifier (see Section 5) |
| Action verbs | 15 | % of lines starting with strong action verbs from curated set |
| Experience depth | 10 | 3 pts per organization detected by spaCy NER, capped at 10 |

- **Tips system:** `quantification` and `action_verbs` breakdown entries include a `tip` key with a human-readable suggestion when the score is weak. The UI renders these directly.
- **Action verb set expanded:** Added `Guided`, `Refactored`, `Collaborated`, `Documented`, `Investigated`, `Streamlined`, `Coordinated`, `Resolved`, `Mentored`, `Facilitated` to cover verbs common in non-engineering resumes.
- **Scoring scope fix:** Quantification and action verb scoring now correctly operate on the detected Experience section only. Previously they ran on full resume text, inflating the denominator with header lines, company names, and date strings — causing artificially low scores.

---

## 4. Job Description Comparison & Scoring *(UPGRADED)*

- **Entry point:** `analyze_resume_vs_jd(resume_text, jd_text, standalone_result=None)`
- **Accepts pre-computed `standalone_result`** so extraction is never run twice when both scores are needed.

### 4.1 Semantic Similarity
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings)
- **Method:** Cosine similarity between full resume and JD embeddings

### 4.2 Section-Level Similarity *(NEW)*
- **Method:** JD is embedded once, then each resume section (Experience, Education, Skills, Projects, Summary) is embedded and compared individually against the JD vector.
- **Why:** Document-level similarity is noisy. Section-level scores tell you *where* the match or mismatch lives.

### 4.3 Skill Gap Analysis
- **Method:** Set intersection/difference between skills extracted from resume and skills extracted from JD using the same `skills.csv` dictionary matcher.
- **Returns:** `present_skills`, `missing_skills`, `keyword_match` percentage.

### 4.4 Structured JD Requirement Extraction *(NEW)*
- **Function:** `extract_jd_requirements(jd_text)`
- **Extracts:**
  - **Experience requirements:** Regex pattern finds `"N+ years of/in [skill]"` → returns `{skill, years_required}`
  - **Degree requirements:** Regex pattern finds Bachelor's / Master's / PhD mentions with optional field
- **Requirement gap check:** For each experience requirement in the JD, checks whether the skill is present in the resume AND attempts to find a matching year count near the skill in the resume text. Returns `meets_requirement: bool` per requirement.

#### Regex Bugs Fixed in Requirement Extraction *(NEW)*
- **Bug 1 — Pattern not stopping at newlines:** `$` without `re.MULTILINE` matched end of the entire string, causing all requirements on separate lines to be consumed as one giant match starting from the first number. Fixed by adding `re.MULTILINE`.
- **Bug 2 — Connector words bleeding into skill names:** JD phrasing like `"experience in backend development using Python"` caused `using` and everything before the skill name to be captured as part of the skill. Fixed by stripping connector words (`using`, `such as`, `including`, `like`, `preferably`, `particularly`) from extracted skill phrases. Also added a 6-word length cap — phrases longer than 6 words are almost certainly sentence fragments, not skill names.

### 4.5 Overall Score
- Weighted average: `(semantic_score × 0.5) + (skill_match × 0.5)`

---

## 5. Quantification Binary Classifier *(NEW — Primary ML Contribution)*

The regex heuristic for quantification scoring has been replaced with a fine-tuned DistilBERT binary classifier. This is the primary "we trained our own model" contribution for the semester project.

### 5.1 Dataset Construction
- **Source:** Kaggle Resume Dataset — resume text extracted from the `Resume` column
- **Extraction method:** AI-assisted labeling using a structured prompt. The prompt instructed the model to extract individual bullet points and achievement sentences, then label each `1` (quantified) or `0` (not quantified) using strict rules:
  - Label 1: contains a number, percentage, dollar amount, or multiplier describing an achievement
  - Label 0: vague/generic, OR number present is not an achievement metric (e.g., years like 2019–2022, version numbers like Python 3.9)
- **Dataset problems found and fixed:**
  - Original AI output: 602 rows, only 39 label-1 (6.5%) — severe class imbalance
  - 8 rows mislabeled: summary statements and education credit lines incorrectly marked as quantified
  - 1 row missed: a bullet with "35%" was labeled 0
  - Root cause: source resumes were hospitality/HR domain — these genuinely have fewer quantified bullets than tech resumes
- **Fix applied:**
  - Corrected all mislabeled rows
  - Removed noise rows: education credit lines, lines under 6 words, pure summary openers
  - Added 53 synthetic label-1 bullets across tech, HR, sales, and finance domains to address imbalance
  - Final dataset: 609 rows, 85 label-1 (14%)
- **Important:** Synthetic rows were used only for training. Validation was performed exclusively on real labeled examples from the held-out split.

### 5.2 Training
- **Base model:** `distilbert-base-uncased`
- **Task:** Sequence classification (2 labels: `not_quantified`, `quantified`)
- **Environment issue:** HuggingFace `Trainer` + `datasets` library was incompatible with the local NumPy 2.0 installation (no C compiler available to downgrade NumPy). Resolved by removing the `datasets` dependency entirely and replacing with a plain PyTorch `Dataset` subclass + manual training loop.
- **Class imbalance handling:** `WeightedTrainer` — a `Trainer` subclass that applies class weights to the cross-entropy loss. With ~6:1 imbalance, label-1 was penalized ~3–4x harder on misses.
- **`tokenizer` → `processing_class` fix:** Newer `transformers` versions (4.46+) renamed the `tokenizer` parameter in `Trainer.__init__()`. Updated to `processing_class=tokenizer`.
- **Hyperparameters:** 4 epochs, batch size 16, learning rate 2e-5, weight decay 0.01, max sequence length 128.

### 5.3 Results
| Metric | Value |
|---|---|
| Accuracy | 99% (121/122 validation examples correct) |
| F1 (quantified class) | 0.9697 |
| Precision | 1.00 |
| Recall | 0.94 |
| False positives | 0 |
| False negatives | 1 |

Precision of 1.0 is the key result for this use case — the model never incorrectly labels a vague bullet as quantified, meaning users are never told their resume is more quantified than it actually is.

### 5.4 Integration into `analyzer.py`
- **Model location:** `quantification_model/` in the project root
- **Loader:** `load_quantification_classifier()` decorated with `@st.cache_resource`, called eagerly on startup alongside `load_spacy_model()` and `load_sentence_model()`
- **Fallback:** If `quantification_model/` folder does not exist, `_score_quantification()` falls back to the original regex heuristic. This allows the app to run before training is complete.
- **Confidence threshold:** `0.65` — predictions below this confidence are treated as `not_quantified`. Tunable up/down based on observed behavior.
- **Batching:** All lines from the experience section are passed to the classifier in a single batched call (`batch_size=32`) rather than one call per line.

### 5.5 Training Curves
- A `plot_training.py` script generates `training_curves.png` from the epoch-level metrics logged during training. Output saved for inclusion in the semester report.

---

## 6. Bulk Ranking — Hiring Company Use Case *(NEW)*

- **Entry point:** `bulk_rank_resumes(resume_texts: list[dict], jd_text: str)`
- **Input:** List of `{filename, text}` dicts + one JD string
- **Key optimization:** JD is embedded **once** before the loop. Each resume is encoded individually against the cached JD vector. Without this, a 100-resume batch would encode the JD 100 times.
- **Error isolation:** Each resume is wrapped in `try/except`. One bad resume does not crash the entire batch. Failed resumes appear in results with `error` field and `overall_score: 0`.
- **Output:** List of result dicts sorted by `overall_score` descending. Each contains all fields from `analyze_resume_vs_jd()` plus `filename`.

---

## 7. App Architecture (`app.py`) *(REBUILT)*

Previous version was a developer debugging sandbox with toggleable checkboxes. Replaced with a proper two-tab product UI.

### Tab 1 — End User
- Sidebar PDF upload
- Optional JD text area
- Single **Analyze Resume** button
- Displays: strength score + breakdown bars + tips, contact info, skills badges, organizations/dates, sections found
- If JD provided: overall/semantic/skill match scores, section-level similarity metrics, colour-coded skill gap badges (green = present, red = missing), experience requirement check, degree requirements

### Tab 2 — Hiring Company Bulk Ranker
- JD text area (required)
- Multi-file PDF uploader
- Progress bar during PDF parsing
- **Rank All Resumes** button
- Ranked summary table with columns: Rank, File, Overall %, Semantic %, Skill Match %, Strength /100, Skills Found, Missing Skills
- CSV download of full ranked table
- Collapsible per-candidate detail expanders showing full breakdown, skill gaps, requirement check, contact info

### Critical Bug Fixed *(NEW)*
- `st.stop()` inside a tab halts the **entire Streamlit script**, not just the current tab. When the End User tab called `st.stop()` (e.g., because no file was uploaded), the Bulk Ranker tab never rendered at all — causing it to visually disappear. All `st.stop()` calls inside both tabs were replaced with `if/elif/else` branching.

### Shared Infrastructure
- `load_sentence_model()`, `load_spacy_model()`, and `load_quantification_classifier()` are called eagerly on the main Python thread at startup via module-level calls in `app.py`. This prevents the Windows `0xC0000005` access violation that occurs when importing C-extension libraries inside Streamlit's background worker threads.
- All render helpers (`render_score_display`, `render_strength_breakdown`, `render_skill_badges`, `render_requirement_gaps`, `render_section_scores`) are module-level functions shared by both tabs.

---

## 8. Data Contract

All analysis functions return a single structured dict. Both UI tabs consume the same shape of data.

**`analyze_resume_standalone()` returns:**
```
{
  contact:  {email, phone, linkedin}
  sections: {experience, education, skills, ...}
  skills:   [list of strings]
  entities: {organizations: [...], dates: [...]}
  strength: {
    total: float,
    breakdown: {
      contact:          {score, max, detail}
      sections:         {score, max, found, missing}
      skills:           {score, max, count, per_1000_words}
      quantification:   {score, max, percent_of_lines_quantified, tip}
      action_verbs:     {score, max, percent_of_lines_with_verbs, tip}
      experience_depth: {score, max, organizations_found}
    }
  }
}
```

**`analyze_resume_vs_jd()` returns everything above PLUS:**
```
{
  semantic_score:    float
  section_scores:    {experience: float, education: float, ...}
  keyword_match:     float
  overall_score:     float
  present_skills:    [list]
  missing_skills:    [list]
  jd_requirements:   {experience_requirements: [...], degree_requirements: [...], required_skills: [...]}
  requirement_gaps:  [{skill, years_required, years_found_in_resume, skill_present, meets_requirement}]
}
```

---

## TODO

### High Priority — Core ML Improvements

- [ ] **JobBERT skill extraction** — Replace `skills.csv` dictionary matching with `jjzha/jobbert-base-cased` NER model. This is the single biggest remaining "real ML" upgrade. Steps:
  1. Install `transformers`, load `jjzha/jobbert-base-cased` with a token-classification head
  2. Run it on resume/JD text, filter entities labeled as skills
  3. Replace the `extract_skills()` function in `analyzer.py` with the new model call
  4. Evaluate precision/recall on 20–30 resumes manually before deciding if fine-tuning is needed
  5. If fine-tuning needed: label 200–300 sentences in BIO format, use HuggingFace `Trainer`

- [ ] **Structured requirement extraction improvement** — Current year-of-experience detection is proximity-based regex. Once JobBERT is in, use it to extract experience spans more reliably from JD text instead of the current regex pattern.

- [x] **Quantification binary classifier** — Completed. Fine-tuned DistilBERT classifier trained on 609 labeled resume bullets. F1=0.97, Precision=1.0 on validation set. Deployed into `_score_quantification()` with regex fallback.

### Medium Priority — Features

- [ ] **OCR support for scanned PDFs** — `parser.py` currently returns `None` for image-based PDFs. Add `pytesseract` + `pdf2image` as a fallback when `pdfplumber` returns under 100 characters. Show a warning in the UI that OCR results may be less accurate.

- [ ] **Resume section classifier (ML)** — Current `split_sections()` is regex on header keywords. Train a text classifier on labeled resume sections to replace this. Dataset: Resume Dataset on Kaggle. This replaces a rule-based component with a trained model and is a strong project contribution.

- [ ] **Candidate shortlisting threshold** — In the Bulk Ranker, add a score threshold slider so the hiring company can say "show me only candidates above 60% overall match." Filter the table and expanders accordingly.

- [ ] **Bulk ranker: sort by column** — The current `st.dataframe` is static. Add column-click sorting or a dropdown to re-sort by Semantic %, Skill Match %, or Strength independently.

- [ ] **Per-candidate resume download link** — In the Bulk Ranker expanders, add a button to download the original PDF for that candidate so the recruiter doesn't have to go find it manually.

- [ ] **Keyword highlighting in raw text** — In the End User tab, show the raw resume text with missing JD skills highlighted in red so the user knows exactly where to add them.

### Low Priority — Polish & Robustness

- [x] **Two-column resume layout handling** — Completed. Auto-detects column boundary using first-significant-gap algorithm, assigns words by `x0` only (no words dropped), outputs right column first.

- [ ] **ORG blacklist expansion** — The spaCy NER blacklist currently covers common acronyms. Expand it based on observed false positives from real resume testing.

- [ ] **Section header variants** — Current regex catches some variants (`Work Experience`, `Career Objective`) but many resumes still use unseen patterns. Expand `SECTION_HEADERS` or move to the ML section classifier above.

- [ ] **Streamlit session state caching** — Currently every button press re-runs the full analysis. Store the last `standalone_result` in `st.session_state` keyed by file hash so re-running with a different JD doesn't re-extract the resume.

- [ ] **`requirements.txt`** — Document all dependencies with pinned versions: `pdfplumber`, `spacy`, `en_core_web_lg`, `sentence-transformers`, `transformers`, `torch`, `streamlit`, `pandas`, `scikit-learn`, `matplotlib`.

- [ ] **Error messaging improvements** — Current parse errors in the Bulk Ranker show raw exception strings. Map common exceptions to user-friendly messages (e.g., encrypted PDF → "This PDF is password protected").

- [ ] **Training artifacts for report** — `plot_training.py` generates `training_curves.png` from epoch metrics. Ensure loss curves and F1-per-epoch are saved to disk for inclusion in the semester report alongside the confusion matrix and classification report.