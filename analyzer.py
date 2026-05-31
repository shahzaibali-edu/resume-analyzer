import os
# Windows ML crash prevention — must be set before any heavy imports
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import spacy
import re
import math
import streamlit as st
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Model & Data Loaders (cached for entire server session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_sentence_model():
    """Load SentenceTransformer once and cache for the entire server session."""
    return SentenceTransformer('all-MiniLM-L6-v2')


@st.cache_resource
def load_spacy_model():
    """Load spaCy model once and cache for the entire server session."""
    return spacy.load('en_core_web_lg')


@st.cache_data
def load_skills():
    """Load the curated skills list from skills.csv."""
    try:
        df = pd.read_csv("skills.csv")
        return [s.strip().lower() for s in df["Skill"].dropna().tolist() if s.strip()]
    except Exception as e:
        print(f"Error loading skills: {e}")
        return []


# HuggingFace Hub model ID for the quantification classifier.
# Override with a local path by setting the QUANTIFICATION_MODEL env var,
# e.g. QUANTIFICATION_MODEL=quantification_model python run.py
_HF_QUANT_MODEL_ID = "shahzaibali-24/resume-quantization-model"
_LOCAL_QUANT_MODEL  = os.environ.get("QUANTIFICATION_MODEL", "quantification_model")


@st.cache_resource
def load_quantification_classifier():
    """
    Load the fine-tuned DistilBERT quantification classifier.

    Priority:
      1. HuggingFace Hub  — "shahzaibali-24/resume-quantization-model"
         Downloaded automatically on first run and cached by HF locally.
      2. Local folder     — quantification_model/ (for offline / custom weights).
         Set the QUANTIFICATION_MODEL env var to point to a different path.
      3. Regex fallback   — if both above fail, _score_quantification() uses
         a regex heuristic so the app still works without the model.
    """
    from transformers import pipeline

    # ── 1. Try HuggingFace Hub ────────────────────────────────────────────────
    try:
        classifier = pipeline(
            "text-classification",
            model=_HF_QUANT_MODEL_ID,
            device=-1,       # CPU; set to 0 for GPU
            truncation=True,
            max_length=128,
        )
        print(f"Quantification classifier loaded from HuggingFace Hub ({_HF_QUANT_MODEL_ID})")
        return classifier
    except Exception as hf_err:
        print(f"HuggingFace Hub load failed ({hf_err}) — trying local path.")

    # ── 2. Try local folder ───────────────────────────────────────────────────
    if os.path.exists(_LOCAL_QUANT_MODEL):
        try:
            classifier = pipeline(
                "text-classification",
                model=_LOCAL_QUANT_MODEL,
                tokenizer=_LOCAL_QUANT_MODEL,
                device=-1,
                truncation=True,
                max_length=128,
            )
            print(f"Quantification classifier loaded from local path ({_LOCAL_QUANT_MODEL})")
            return classifier
        except Exception as local_err:
            print(f"Local model load failed ({local_err}) — using regex fallback.")

    # ── 3. Regex fallback ─────────────────────────────────────────────────────
    print("No quantification model available — using regex fallback for quantification scoring.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Canonical section names mapped to all common header variants found in real resumes.
# split_sections() uses this to normalise non-standard headers like "WORK EXPERIENCE"
# into the canonical key "experience" that the rest of the pipeline expects.
SECTION_HEADER_VARIANTS = {
    'experience':     [
        'experience', 'work experience', 'professional experience',
        'work history', 'employment history', 'career history',
        'professional background',
    ],
    'education':      [
        'education', 'academic background', 'academic history',
        'educational background', 'qualifications',
    ],
    'skills':         [
        'skills', 'technical skills', 'computer skills', 'core competencies',
        'key skills', 'technologies', 'technical expertise', 'tools',
    ],
    'projects':       [
        'projects', 'personal projects', 'key projects', 'notable projects',
        'academic projects', 'selected projects',
    ],
    'certifications': [
        'certifications', 'certificates', 'licenses', 'credentials',
        'professional certifications',
    ],
    'summary':        [
        'summary', 'objective', 'profile', 'professional summary',
        'career objective', 'about me', 'summary of qualifications',
        'professional profile',
    ],
}
# Flat list kept for any code that still needs it
SECTION_HEADERS = list(SECTION_HEADER_VARIANTS.keys())

# spaCy NER false-positive filter
_ORG_BLACKLIST = {
    'cgpa', 'gpa', 'api', 'oop', 'ai', 'ml', 'nlp', 'ui', 'ux',
    'computer science', 'information technology', 'data science',
    'personal project', 'f.sc', 'bs', 'ms', 'phd', 'bsc', 'msc',
}

_SPACY_MAX_CHARS = 50_000

# Strong action verbs for resume quality scoring
ACTION_VERBS = {
    # Building & engineering
    'architected', 'built', 'constructed', 'created', 'designed', 'developed',
    'engineered', 'established', 'implemented', 'integrated', 'launched',
    'migrated', 'prototyped', 'refactored', 'rebuilt', 'shipped',
    # Leading & managing
    'chaired', 'coached', 'collaborated', 'coordinated', 'guided', 'led',
    'managed', 'mentored', 'oversaw', 'supervised',
    # Improving & optimizing
    'accelerated', 'automated', 'consolidated', 'decreased', 'enhanced',
    'improved', 'increased', 'optimized', 'reduced', 'resolved', 'simplified',
    'streamlined', 'transformed', 'upgraded',
    # Delivering & executing
    'accomplished', 'achieved', 'completed', 'delivered', 'deployed',
    'documented', 'drove', 'executed', 'generated', 'investigated', 'maintained',
    'operated', 'orchestrated', 'performed', 'produced', 'published',
    'spearheaded', 'trained', 'utilized',
    # Analysing & researching
    'analysed', 'analyzed', 'diagnosed', 'evaluated', 'identified', 'measured',
    'monitored', 'researched', 'tested', 'validated',
}

# JD requirement patterns — used for structured requirement extraction
# Terminates skill phrase on: punctuation, newline, next year number, or and/or conjunctions.
# re.MULTILINE makes $ match end of each line so requirements on separate lines don't merge.
_EXPERIENCE_PATTERN = re.compile(
    r'(\d+)\+?\s*(?:to\s*\d+)?\s*years?\s+(?:of\s+)?(?:experience\s+(?:in|with)\s+)?'
    r'([\w\s\+\#\.\/]+?)'
    r'(?=\s*[,;.\n]|\s+and\b|\s+or\b|\d+\+?\s*years?|$)',
    re.IGNORECASE | re.MULTILINE
)
_DEGREE_PATTERN = re.compile(
    r"\b(bachelor'?s?|master'?s?|phd|doctorate|b\.?s\.?|m\.?s\.?|b\.?e\.?|m\.?e\.?)\b"
    r"(?:\s+(?:degree\s+)?(?:in\s+)?([\w\s]+?))?(?=\s*[,;\.]|\s+or\b|\s+and\b|$)",
    re.IGNORECASE
)


# ─────────────────────────────────────────────────────────────────────────────
# Internal Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_for_spacy(s: str) -> str:
    """Remove chars that can cause C-level crashes in spaCy on Windows."""
    s = s.replace('\ufffd', ' ').replace('\x00', ' ')
    return s[:_SPACY_MAX_CHARS]


def _clean_str(s: str) -> str:
    """Strip unicode replacement chars and extra whitespace."""
    return s.replace('\ufffd', '').replace('\n', ' ').strip()


# ─────────────────────────────────────────────────────────────────────────────
# Core Extraction Functions
# ─────────────────────────────────────────────────────────────────────────────

def split_sections(text: str) -> dict:
    """
    Split resume text into a dict keyed by CANONICAL section name.

    Handles common header variants so that 'WORK EXPERIENCE', 'Professional Experience',
    'Work History' etc. all map to the canonical key 'experience' that the rest of the
    pipeline expects. Without this, scoring functions fall back to full_text and their
    denominators include header lines, dates, and contact info — tanking scores unfairly.
    """
    # Build a flat list of (variant_pattern, canonical_name) pairs sorted longest-first
    # so multi-word variants like 'work experience' match before single-word 'experience'.
    all_variants = []
    for canonical, variants in SECTION_HEADER_VARIANTS.items():
        for v in sorted(variants, key=len, reverse=True):
            all_variants.append((re.escape(v), canonical))

    # Build one big alternation regex.  Each alternative is wrapped in a named group
    # so we can recover which canonical name matched after the split.
    # Pattern: line that contains ONLY the header text (allow leading/trailing whitespace).
    alt_pattern = '|'.join(f'({pat})' for pat, _ in all_variants)
    full_pattern = r'(?im)^(?:' + alt_pattern + r'):?\s*$'

    parts = re.split(full_pattern, text)

    # re.split with N capturing groups returns (N+1)-length tuples between delimiters.
    # We need to find which group matched and map it back to the canonical name.
    num_groups = len(all_variants)

    sections = {}
    if len(parts) <= 1:
        sections['full_text'] = text
        return sections

    # parts[0] is pre-header text; then groups of (group_1, group_2, ..., group_N, content)
    i = 1
    while i < len(parts):
        # The next num_groups elements are the captured groups (only one will be non-None)
        groups = parts[i:i + num_groups]
        content = parts[i + num_groups] if (i + num_groups) < len(parts) else ''

        matched_variant = None
        for g in groups:
            if g is not None:
                matched_variant = g.strip().lower()
                break

        if matched_variant:
            # Map variant back to canonical name
            canonical = matched_variant  # fallback
            for pat, canon in all_variants:
                if re.fullmatch(pat, matched_variant, re.IGNORECASE):
                    canonical = canon
                    break
            # First match wins; don't overwrite a section already found
            if canonical not in sections:
                sections[canonical] = content.strip()

        i += num_groups + 1

    if not sections:
        sections['full_text'] = text

    return sections


def extract_contact(text: str) -> dict:
    """Extract email, phone, and LinkedIn URL from raw text."""
    email = re.findall(r'[\w.-]+@[\w.-]+\.\w+', text)
    phone = [p.strip() for p in re.findall(r'[\+]?[1-9][0-9 .\-()]{8,}', text)]
    linkedin = re.findall(r'linkedin\.com/in/[\w-]+', text)
    return {
        'email': email[0] if email else None,
        'phone': phone[0] if phone else None,
        'linkedin': linkedin[0] if linkedin else None,
    }


def extract_skills(text: str) -> list:
    """
    Match skills against the curated skills.csv dictionary.
    Uses lookaround assertions instead of \\b to correctly handle
    skills with special characters (C++, .NET, TCP/IP).
    """
    text_lower = text.lower()
    found = []
    skills_db = load_skills()
    for skill in skills_db:
        escaped = re.escape(skill.lower())
        pattern = r'(?<![a-z0-9])' + escaped + r'(?![a-z0-9])'
        if re.search(pattern, text_lower):
            found.append(skill)
    return list(set(found))


def extract_entities(text: str) -> dict:
    """
    Run spaCy NER on the provided text to extract organizations and dates.
    Expects pre-filtered text (Experience + Education sections only) to reduce
    hallucinations. Apply _ORG_BLACKLIST to drop common false positives.
    """
    nlp = load_spacy_model()
    safe_text = _sanitize_for_spacy(text)
    doc = nlp(safe_text)

    organizations = []
    for ent in doc.ents:
        if ent.label_ == "ORG":
            org_name = _clean_str(ent.text)
            if not org_name:
                continue
            if len(org_name) > 50 or '•' in org_name:
                continue
            if org_name.lower() in _ORG_BLACKLIST:
                continue
            organizations.append(org_name)

    dates = [_clean_str(ent.text) for ent in doc.ents if ent.label_ == "DATE"]
    dates = [d for d in dates if d]

    return {
        'organizations': list(set(organizations)),
        'dates': list(set(dates)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# JD Structured Requirement Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_jd_requirements(jd_text: str) -> dict:
    """
    Extract structured requirements from a Job Description beyond just keywords.

    Returns:
        experience_requirements: list of {skill, years} dicts
            e.g. "5+ years of Python" → {skill: 'python', years: 5}
        degree_requirements: list of degree level strings found
        required_skills: skills extracted from JD via skills.csv
        raw_text: original jd_text (passed through for downstream use)

    This is what makes the JD comparison understand *thresholds*, not just topics.
    A resume mentioning Python and a JD requiring "5+ years of Python" should
    not get a perfect match if the resume shows 1 year.
    """
    experience_requirements = []
    seen_skills = set()

    for match in _EXPERIENCE_PATTERN.finditer(jd_text):
        years = int(match.group(1))
        skill_phrase = match.group(2).strip().lower()

        # Strip connector words that bleed in from sentence structure:
        # "experience in backend development using Python" → "python"
        # "experience with machine learning frameworks such as TensorFlow" → "tensorflow"
        skill_phrase = re.sub(
            r'\b(experience|background|knowledge|proficiency|using|such as|including|like|preferably|particularly)\b',
            ' ', skill_phrase
        ).strip()
        # Collapse multiple spaces left by removals
        skill_phrase = re.sub(r'\s{2,}', ' ', skill_phrase).strip()
        # Drop overly long phrases — real skill names are short
        # (long phrases usually mean the pattern consumed a whole sentence fragment)
        if skill_phrase and len(skill_phrase.split()) <= 6 and skill_phrase not in seen_skills:
            experience_requirements.append({'skill': skill_phrase, 'years_required': years})
            seen_skills.add(skill_phrase)

    degree_requirements = []
    for match in _DEGREE_PATTERN.finditer(jd_text):
        degree = match.group(1).strip().lower()
        field = match.group(2).strip().lower() if match.group(2) else None
        entry = {'level': degree, 'field': field}
        if entry not in degree_requirements:
            degree_requirements.append(entry)

    return {
        'experience_requirements': experience_requirements,
        'degree_requirements': degree_requirements,
        'required_skills': extract_skills(jd_text),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Strength Scoring (No JD Required)
# ─────────────────────────────────────────────────────────────────────────────

def _score_quantification(text: str) -> float:
    """
    Score what percentage of experience lines are quantified achievements.

    ML path:   Uses the fine-tuned DistilBERT classifier from quantification_model/.
               Understands context — correctly handles years (2019→0), version numbers
               (Python 3.9→0), and achievement language without explicit numbers.
    Fallback:  Regex heuristic used if the model folder doesn't exist yet.

    Confidence threshold of 0.65 rejects uncertain predictions — if the model
    is less than 65% confident a line is quantified, it's treated as not quantified.
    """
    lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 15]
    # Strip bullet markers so the model sees clean sentence text
    lines = [re.sub(r'^[•\-\*·]+\s*', '', l).strip() for l in lines]
    lines = [l for l in lines if l]
    if not lines:
        return 0.0

    classifier = load_quantification_classifier()

    if classifier is not None:
        # ── ML path ──────────────────────────────────────────────────────────
        results    = classifier(lines, batch_size=32, truncation=True)
        quantified = sum(
            1 for r in results
            if r['label'] == 'quantified' and r['score'] >= 0.65
        )
    else:
        # ── Regex fallback ────────────────────────────────────────────────────
        quantified = sum(
            1 for l in lines
            if re.search(r'\d+\s*%|\$[\d,]+|\d+\s*(x|times|million|k\b|users?|clients?|hours?|days?|months?|years?)', l, re.I)
            or re.search(r'\b\d{2,}\b', l)
        )

    return round((quantified / len(lines)) * 100, 1)


def _score_action_verbs(text: str) -> float:
    """Score percentage of content lines beginning with strong action verbs."""
    raw_lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 15]
    if not raw_lines:
        return 0.0
    # Strip leading bullet markers (•, -, *, ·) and whitespace before checking
    # so "• Developed…" correctly registers as starting with an action verb.
    cleaned = [re.sub(r'^[•\-\*·]+\s*', '', l).strip().lower() for l in raw_lines]
    hits = sum(1 for l in cleaned if any(l.startswith(v) for v in ACTION_VERBS))
    return round((hits / len(cleaned)) * 100, 1)


def compute_strength_score(
    resume_text: str,
    sections: dict,
    skills: list,
    contact: dict,
    entities: dict
) -> dict:
    """
    Score a resume 0–100 across 6 weighted dimensions with no JD needed.
    Returns total score plus a per-dimension breakdown so the UI can explain
    exactly why a score is what it is.

    Weights:
        Contact completeness   10 pts
        Section presence       20 pts
        Skill density          20 pts
        Quantification         25 pts  ← highest weight, hardest to fake
        Action verbs           15 pts
        Experience depth       10 pts
    """
    score = 0.0
    breakdown = {}

    # 1. Contact completeness (10 pts)
    contact_pts = (
        (3 if contact.get('email') else 0) +
        (3 if contact.get('phone') else 0) +
        (4 if contact.get('linkedin') else 0)
    )
    score += contact_pts
    breakdown['contact'] = {
        'score': contact_pts,
        'max': 10,
        'detail': {
            'email': bool(contact.get('email')),
            'phone': bool(contact.get('phone')),
            'linkedin': bool(contact.get('linkedin')),
        }
    }

    # 2. Section presence (20 pts — 4 pts per key section found)
    important_sections = ['experience', 'education', 'skills', 'summary', 'projects']
    found_sections = [s for s in important_sections if s in sections and s != 'full_text']
    section_pts = min(20, len(found_sections) * 4)
    score += section_pts
    breakdown['sections'] = {
        'score': section_pts,
        'max': 20,
        'found': found_sections,
        'missing': [s for s in important_sections if s not in found_sections],
    }

    # 3. Skill density (20 pts)
    # Skills per 1000 words — rewards depth without penalising concise resumes unfairly.
    # Cap at 20 so a skills dump alone can't max this out.
    word_count = max(len(resume_text.split()), 1)
    skill_ratio = (len(skills) / word_count) * 1000
    skill_pts = min(20, math.floor(skill_ratio * 4))
    score += skill_pts
    breakdown['skills'] = {
        'score': skill_pts,
        'max': 20,
        'count': len(skills),
        'per_1000_words': round(skill_ratio, 2),
    }

    # 4. Quantification (25 pts)
    # Run on Experience section if found, full text otherwise
    exp_text = sections.get('experience', resume_text)
    quant_pct = _score_quantification(exp_text)
    quant_pts = round((quant_pct / 100) * 25, 1)
    score += quant_pts
    breakdown['quantification'] = {
        'score': quant_pts,
        'max': 25,
        'percent_of_lines_quantified': quant_pct,
        'tip': None if quant_pct >= 40 else 'Add numbers and metrics to your bullet points (e.g. "reduced load time by 40%")',
    }

    # 5. Action verbs (15 pts)
    verb_pct = _score_action_verbs(exp_text)
    verb_pts = round((verb_pct / 100) * 15, 1)
    score += verb_pts
    breakdown['action_verbs'] = {
        'score': verb_pts,
        'max': 15,
        'percent_of_lines_with_verbs': verb_pct,
        'tip': None if verb_pct >= 30 else 'Start bullet points with strong action verbs (e.g. "Built", "Led", "Optimized")',
    }

    # 6. Experience depth (10 pts — 3 pts per organisation found, capped)
    org_count = len(entities.get('organizations', []))
    depth_pts = min(10, org_count * 3)
    score += depth_pts
    breakdown['experience_depth'] = {
        'score': depth_pts,
        'max': 10,
        'organizations_found': entities.get('organizations', []),
    }

    return {
        'total': min(round(score, 1), 100),
        'breakdown': breakdown,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Similarity Scoring
# ─────────────────────────────────────────────────────────────────────────────

def get_similarity_score(resume_text: str, jd_text: str) -> float:
    """Compute cosine similarity between resume and JD sentence embeddings."""
    model = load_sentence_model()
    embeddings = model.encode([resume_text, jd_text])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(score) * 100, 1)


def get_section_similarity_scores(sections: dict, jd_text: str) -> dict:
    """
    Compute targeted cosine similarity between individual resume sections
    and the full JD, rather than one noisy document-level score.

    Why: "5+ years of Python" in a JD should match the Experience section
    much more meaningfully than the whole document.
    """
    model = load_sentence_model()
    jd_vector = model.encode([jd_text])[0]

    scores = {}
    target_sections = ['experience', 'education', 'skills', 'projects', 'summary']
    for section in target_sections:
        content = sections.get(section, '').strip()
        if content:
            section_vector = model.encode([content])[0]
            sim = cosine_similarity([section_vector], [jd_vector])[0][0]
            scores[section] = round(float(sim) * 100, 1)

    return scores



def analyze_resume_standalone(resume_text: str) -> dict:
    """
    Full resume analysis with NO job description.
    Use case: end user wants to know how strong their resume is before applying.

    Returns a single structured dict containing everything downstream
    (UI, bulk ranker) needs. All extraction happens exactly once here.
    """
    sections = split_sections(resume_text)
    contact = extract_contact(resume_text)
    skills = extract_skills(resume_text)

    # Scope NER to Experience + Education only to reduce hallucinations
    ner_text = sections.get('experience', '') + '\n' + sections.get('education', '')
    if not ner_text.strip():
        ner_text = resume_text
    entities = extract_entities(ner_text)

    strength = compute_strength_score(resume_text, sections, skills, contact, entities)

    return {
        'contact': contact,
        'sections': sections,
        'skills': skills,
        'entities': entities,
        'strength': strength,
    }


def analyze_resume_vs_jd(resume_text: str, jd_text: str, standalone_result: dict = None) -> dict:
    """
    Full resume vs. Job Description comparison.
    Use case A: single end user comparing their resume to a target JD.
    Use case B: bulk ranker — pass pre-computed standalone_result so the
                resume is not re-parsed N times when ranking many candidates.

    Args:
        resume_text:       Raw resume text from parser.py
        jd_text:           Raw JD text from user input
        standalone_result: Pre-computed result from analyze_resume_standalone().
                           If None, it is computed here automatically.

    Returns:
        Everything from standalone_result PLUS JD comparison fields:
            semantic_score, section_scores, keyword_match, overall_score,
            present_skills, missing_skills, jd_requirements, requirement_gaps
    """
    # Reuse existing extraction if already done (critical for bulk ranking)
    if standalone_result is None:
        standalone_result = analyze_resume_standalone(resume_text)

    # Document-level semantic similarity
    semantic_score = get_similarity_score(resume_text, jd_text)

    # Section-level targeted similarity scores
    section_scores = get_section_similarity_scores(standalone_result['sections'], jd_text)

    # Hard skill gap analysis
    resume_skills = set(standalone_result['skills'])
    jd_skills = set(extract_skills(jd_text))
    present_skills = sorted(jd_skills & resume_skills)
    missing_skills = sorted(jd_skills - resume_skills)
    skill_match_pct = round((len(present_skills) / len(jd_skills) * 100), 1) if jd_skills else 0.0

    # Structured JD requirement extraction (years of experience, degree requirements)
    jd_requirements = extract_jd_requirements(jd_text)

    # Check which experience requirements the resume likely satisfies
    # Strategy: look for the skill name near a year count in the resume text.
    # This is heuristic — it will be upgraded when JobBERT is integrated.
    requirement_gaps = []
    for req in jd_requirements['experience_requirements']:
        skill_present = req['skill'] in resume_skills or any(
            req['skill'] in s for s in resume_skills
        )
        # Try to find how many years appear near this skill in the resume
        years_found = None
        skill_escaped = re.escape(req['skill'])
        year_near_skill = re.search(
            r'(\d+)\+?\s*years?.*?' + skill_escaped + r'|' + skill_escaped + r'.*?(\d+)\+?\s*years?',
            resume_text, re.IGNORECASE
        )
        if year_near_skill:
            raw = year_near_skill.group(1) or year_near_skill.group(2)
            years_found = int(raw) if raw else None

        meets_requirement = (
            skill_present and
            (years_found is None or years_found >= req['years_required'])
        )
        requirement_gaps.append({
            'skill': req['skill'],
            'years_required': req['years_required'],
            'years_found_in_resume': years_found,
            'skill_present': skill_present,
            'meets_requirement': meets_requirement,
        })

    # Overall score: weighted average of semantic + skill match
    # Semantic score captures theme/context; skill match captures hard requirements.
    overall_score = round((semantic_score * 0.5) + (skill_match_pct * 0.5), 1)

    return {
        # Carried over from standalone (extraction done only once)
        **standalone_result,

        # JD comparison fields
        'semantic_score': semantic_score,
        'section_scores': section_scores,
        'keyword_match': skill_match_pct,
        'overall_score': overall_score,
        'present_skills': present_skills,
        'missing_skills': missing_skills,
        'jd_requirements': jd_requirements,
        'requirement_gaps': requirement_gaps,
    }


def bulk_rank_resumes(resume_texts: list[dict], jd_text: str) -> list[dict]:
    """
    Rank multiple resumes against a single JD efficiently.
    The JD is embedded ONCE and reused for all candidates.

    Args:
        resume_texts: list of dicts with keys:
                        'filename' (str) — display name
                        'text'     (str) — raw extracted text from parser.py
        jd_text:      Raw JD text

    Returns:
        List of result dicts sorted by overall_score descending.
        Each dict contains filename + all fields from analyze_resume_vs_jd().

    Usage in app.py:
        results = bulk_rank_resumes(resume_list, jd_text)
        df = pd.DataFrame([{
            'File': r['filename'],
            'Overall': r['overall_score'],
            'Semantic': r['semantic_score'],
            'Skills Match': r['keyword_match'],
            'Strength': r['strength']['total'],
        } for r in results])
    """
    model = load_sentence_model()

    # Embed JD once — this is the whole point of bulk ranking
    jd_vector = model.encode([jd_text])[0]

    results = []
    for item in resume_texts:
        filename = item.get('filename', 'Unknown')
        text = item.get('text', '')

        if not text:
            continue

        try:
            # Extract once per resume
            standalone = analyze_resume_standalone(text)

            # Reuse pre-computed jd_vector instead of re-encoding JD
            resume_vector = model.encode([text])[0]
            semantic_score = round(
                float(cosine_similarity([resume_vector], [jd_vector])[0][0]) * 100, 1
            )

            # Compute remaining JD-specific fields without re-running sentence model
            resume_skills = set(standalone['skills'])
            jd_skills = set(extract_skills(jd_text))
            present_skills = sorted(jd_skills & resume_skills)
            missing_skills = sorted(jd_skills - resume_skills)
            skill_match_pct = round((len(present_skills) / len(jd_skills) * 100), 1) if jd_skills else 0.0

            jd_requirements = extract_jd_requirements(jd_text)

            requirement_gaps = []
            for req in jd_requirements['experience_requirements']:
                skill_present = req['skill'] in resume_skills
                skill_escaped = re.escape(req['skill'])
                year_near_skill = re.search(
                    r'(\d+)\+?\s*years?.*?' + skill_escaped + r'|' + skill_escaped + r'.*?(\d+)\+?\s*years?',
                    text, re.IGNORECASE
                )
                years_found = None
                if year_near_skill:
                    raw = year_near_skill.group(1) or year_near_skill.group(2)
                    years_found = int(raw) if raw else None
                meets = skill_present and (years_found is None or years_found >= req['years_required'])
                requirement_gaps.append({
                    'skill': req['skill'],
                    'years_required': req['years_required'],
                    'years_found_in_resume': years_found,
                    'skill_present': skill_present,
                    'meets_requirement': meets,
                })

            overall_score = round((semantic_score * 0.5) + (skill_match_pct * 0.5), 1)

            results.append({
                'filename': filename,
                **standalone,
                'semantic_score': semantic_score,
                'keyword_match': skill_match_pct,
                'overall_score': overall_score,
                'present_skills': present_skills,
                'missing_skills': missing_skills,
                'jd_requirements': jd_requirements,
                'requirement_gaps': requirement_gaps,
            })

        except Exception as e:
            # Don't let one bad resume crash the entire batch
            results.append({
                'filename': filename,
                'error': str(e),
                'overall_score': 0,
            })

    return sorted(results, key=lambda x: x.get('overall_score', 0), reverse=True)