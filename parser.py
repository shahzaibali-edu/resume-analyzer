import pdfplumber


def _find_column_split(words, page_width):
    """
    Auto-detect the x-coordinate that divides a two-column layout.

    Strategy: collect all unique x0 positions, then find the largest
    horizontal gap between consecutive positions in the middle 15%-65%
    of the page width. That gap is where the column gutter is.

    Falls back to page_width * 0.4 if no clear gap is found.

    Why not page_width / 2:
        Many resumes have a narrow sidebar (30-35% of width) and a wide
        main content area (65-70%). The midpoint cuts through the main
        content, misclassifying content headers as sidebar items.
    """
    # Round x0 to nearest 2pts to merge near-identical positions
    x0_vals = sorted(set(round(w['x0'] / 2) * 2 for w in words))

    # Search the LEFT half of the page only (10%–55%).
    # We want the FIRST gap >= threshold, not the largest gap.
    # Reason: the column gutter is always the first clear break scanning
    # left-to-right. Taking the largest gap instead picks up internal
    # spacing within the main content column.
    search_min = page_width * 0.10
    search_max = page_width * 0.55
    GAP_THRESHOLD = 15  # pts — gaps smaller than this are word spacing, not gutters

    for i in range(len(x0_vals) - 1):
        x      = x0_vals[i]
        x_next = x0_vals[i + 1]
        if search_min <= x <= search_max and (x_next - x) >= GAP_THRESHOLD:
            return (x + x_next) / 2  # first significant gap wins

    return page_width * 0.40  # fallback if nothing found


def _words_to_lines(word_list):
    """
    Reconstruct lines of text from a list of pdfplumber word dicts.
    Groups words whose vertical centres are within 4pts of each other.
    Returns a plain string with newlines between lines.
    """
    if not word_list:
        return ""

    # Sort by vertical position then horizontal position
    word_list = sorted(word_list, key=lambda w: (w['top'], w['x0']))

    lines      = []
    cur_line   = []
    cur_top    = None
    TOLERANCE  = 4  # pts — words within 4pts vertically are on the same line

    for w in word_list:
        if cur_top is None or abs(w['top'] - cur_top) <= TOLERANCE:
            cur_line.append(w)
            # Track the average top of this line
            cur_top = w['top'] if cur_top is None else (cur_top + w['top']) / 2
        else:
            # Sort words on this line left-to-right before joining
            cur_line.sort(key=lambda x: x['x0'])
            lines.append(' '.join(wd['text'] for wd in cur_line))
            cur_line  = [w]
            cur_top   = w['top']

    if cur_line:
        cur_line.sort(key=lambda x: x['x0'])
        lines.append(' '.join(wd['text'] for wd in cur_line))

    return '\n'.join(lines)


def extract_text(pdf_file):
    if hasattr(pdf_file, 'seek'):
        pdf_file.seek(0)

    full_text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=3, y_tolerance=3)
            if not words:
                continue

            # ── Detect two-column layout ──────────────────────────────────
            split_x     = _find_column_split(words, page.width)
            # Assign every word to exactly one column using x0 (word start position).
            # Do NOT use x1 or a margin — words that straddle the boundary would
            # be dropped from both columns, silently deleting content.
            left_words  = [w for w in words if w['x0'] <  split_x]
            right_words = [w for w in words if w['x0'] >= split_x]

            left_heavy  = len(left_words)  > 20
            right_heavy = len(right_words) > 20
            ratio       = len(right_words) / max(len(left_words), 1)
            is_two_col  = left_heavy and right_heavy and ratio > 0.25

            if is_two_col:
                # Right column first — it contains the main content
                # (Work Experience, Education body) that the section
                # splitter needs to find before sidebar noise.
                right_text = _words_to_lines(right_words)
                left_text  = _words_to_lines(left_words)
                extracted  = right_text + "\n\n" + left_text
            else:
                # Single-column — use pdfplumber's native extractor
                extracted = page.extract_text(x_tolerance=1) or ""

            if extracted.strip():
                full_text += extracted + "\n"

    cleaned = full_text.strip()
    return cleaned if len(cleaned) >= 100 else None