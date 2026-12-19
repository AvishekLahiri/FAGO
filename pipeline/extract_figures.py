"""Extract figures from arXiv LaTeX sources: number, label, caption, panels (sub-figures with sub-captions),
graphics files, citing sentences with their section, and image files.
Figure image: crop of the compiled arXiv PDF (DATA_DIR/pdf) above the located caption; fallback: the graphic
file itself (single graphic) or a montage of the graphics. Panel images: their own graphic file.
Usage: extract_figures.py WORK_DIR DATA_DIR sample_NAME.csv   -> WORK_DIR/figures_NAME.jsonl, WORK_DIR/figures/<id>/
WORK_DIR holds the csv and src/ (fetch_sources.py); DATA_DIR holds pdf/ (corpus/arxiv_download.py)."""
import csv, json, os, re, subprocess, sys
import pymupdf
from PIL import Image, ImageDraw
from pylatexenc.latex2text import LatexNodes2Text

Image.MAX_IMAGE_PIXELS = 300_000_000
SD, CORPUS = sys.argv[1], sys.argv[2]
L2T = LatexNodes2Text(math_mode="verbatim", strict_latex_spaces=True)
MAXPX = 1400

# ---------------------------------------------------------------- tex helpers

def strip_comments(s):
    s = re.sub(r"(?<!\\)%[^\n]*", "", s)
    s = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", s, flags=re.S)
    s = re.sub(r"\\iffalse\b.*?\\fi\b", "", s, flags=re.S)
    return s


def read(path):
    try:
        return open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None


def find_main(d):
    texs = []
    for root, _, fs in os.walk(d):
        for f in fs:
            if f.lower().endswith(".tex"):
                p = os.path.join(root, f); s = read(p) or ""
                if re.search(r"^[^%\n]*\\documentclass", s, re.M) and "\\begin{document}" in s:
                    texs.append((("main" in f.lower()) + 0, len(s), p))
    return max(texs)[2] if texs else None


def expand(path, base, depth=0):
    s = strip_comments(read(path) or "")
    if depth > 8:
        return s

    def rep(m):
        name = m.group(2).strip()
        for cand in (name, name + ".tex"):
            for b in (base, os.path.dirname(path)):
                p = os.path.normpath(os.path.join(b, cand))
                if p.startswith(os.path.abspath(SD)) and os.path.isfile(p) and not p.endswith((".pdf", ".png")):
                    if p.endswith((".tikz", ".pgf", ".tex")) or cand == name + ".tex":
                        return expand(p, base, depth + 1)
        return m.group(0)
    return re.sub(r"\\(input|include|subfile)\s*\{([^}]+)\}", rep, s)


def braced(s, i):
    """s[i] == '{' -> (content, index after closing brace)."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "\\":
            continue
        if c == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif c == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def bracketed(s, i):
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "[":
            depth += 1
        elif s[j] == "]":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return "", i


def macro_args(s, name):
    """All occurrences of \\name[opt]{arg} -> list of (start, opt, arg)."""
    out = []
    for m in re.finditer(r"\\" + name + r"\*?\s*(?=[\[{])", s):
        i = m.end(); opt = None
        if s[i] == "[":
            opt, i = bracketed(s, i)
            while i < len(s) and s[i].isspace():
                i += 1
        if i < len(s) and s[i] == "{":
            arg, _ = braced(s, i)
            out.append((m.start(), opt, arg))
    return out


def totext(t):
    t = re.sub(r"\\label\{[^}]*\}", "", t)
    t = re.sub(r"\\(c|C|auto|f|F|fig|sub)?ref\*?\{([^}]*)\}", r"[ref]", t)
    t = re.sub(r"\\cite[a-z]*\*?(\[[^\]]*\])*\{[^}]*\}", "[cite]", t)
    try:
        t = L2T.latex_to_text(t)
    except Exception:
        pass
    return re.sub(r"\s+", " ", t).strip()


FIG_ENV = r"(figure\*?|wrapfigure|SCfigure\*?|wrapfloat|teaserfigure)"


def envs(s, name_re):
    """Top-level environments matching name_re: list of (start, end, body)."""
    out = []; pos = 0
    pat = re.compile(r"\\begin\{(" + name_re + r")\}")
    while True:
        m = pat.search(s, pos)
        if not m:
            return out
        name = m.group(1); depth = 0
        tok = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
        for t in tok.finditer(s, m.start()):
            depth += 1 if t.group(1) == "begin" else -1
            if depth == 0:
                out.append((m.start(), t.end(), s[m.end():t.start()])); pos = t.end(); break
        else:
            return out


GFX = re.compile(r"\\(includegraphics|includesvg|includeinkscape)\s*(\[[^\]]*\])?\s*\{([^}]+)\}")


def panels_of(body):
    """Sub-figures: subfigure/subfloat/subcaptionbox/subfigure-macro -> list of dicts."""
    ps = []
    for st, en, b in envs(body, r"subfigure|subfloat|subtable"):
        if body[st:st + 30].startswith("\\begin{subtable"):
            continue
        caps = macro_args(b, "caption")
        ps.append({"pos": st, "caption_tex": caps[-1][2] if caps else "",
                   "label": (re.findall(r"\\label\{([^}]+)\}", b) or [None])[-1],
                   "gfx": [m.group(3) for m in GFX.finditer(b)], "tikz": "tikzpicture" in b})
    if not ps:
        for name in ("subfloat", "subfigure", "subcaptionbox", "subcaptionbox\\*"):
            for m in re.finditer(r"\\" + name + r"\s*(?=[\[{])", body):
                i = m.end(); cap = ""
                if name.startswith("subcaptionbox"):
                    cap, i = braced(body, i)
                elif body[i] == "[":
                    cap, i = bracketed(body, i)
                while i < len(body) and body[i].isspace():
                    i += 1
                if i < len(body) and body[i] == "[":
                    _, i = bracketed(body, i)
                    while i < len(body) and body[i].isspace():
                        i += 1
                inner = braced(body, i)[0] if i < len(body) and body[i] == "{" else ""
                ps.append({"pos": m.start(), "caption_tex": cap,
                           "label": (re.findall(r"\\label\{([^}]+)\}", cap + inner) or [None])[-1],
                           "gfx": [g.group(3) for g in GFX.finditer(inner)], "tikz": "tikzpicture" in inner})
    ps.sort(key=lambda p: p["pos"])
    return ps


def strip_sub(body):
    for st, en, _ in reversed(envs(body, r"subfigure|subfloat|subtable")):
        body = body[:st] + body[en:]
    return body


SEC = re.compile(r"\\(section|subsection|appendix)\*?(?:\s*\[[^\]]*\])?\s*(\{)?")


def sections(doc):
    out = []; appendix = False
    for m in SEC.finditer(doc):
        if m.group(1) == "appendix":
            appendix = True; continue
        if m.group(2) is None:
            continue
        title, _ = braced(doc, m.end() - 1)
        out.append((m.start(), m.group(1), totext(title), appendix))
    return out


def section_at(secs, pos):
    top = sub = None
    for st, kind, title, app in secs:
        if st > pos:
            break
        if kind == "section":
            top, sub = (title, app), None
        else:
            sub = title
    return top, sub


ABBR = re.compile(r"(Fig|Figs|Figure|Eq|Eqs|Sec|Secs|Tab|Ref|e\.g|i\.e|et al|vs|cf|resp|approx|No|Alg|App|Appx|Thm|Def|Lem|etc)$", re.I)
BOUND = re.compile(r"(?<=[.!?])[)'\"]?\s+(?=[A-Z\\(\[$])|\n\s*\n")


def sentence_bounds(doc, s, e):
    lo, hi = max(0, s - 800), min(len(doc), e + 800)
    a = lo; b = hi
    for m in BOUND.finditer(doc, lo, s):
        if m.group(0).strip() == "" and "\n" in m.group(0) and m.group(0).count("\n") >= 2:
            a = m.end(); continue
        if not ABBR.search(doc[max(0, m.start() - 8):m.start()].rstrip(".)'\"")):
            a = m.end()
    for m in BOUND.finditer(doc, e, hi):
        if m.group(0).count("\n") >= 2 or not ABBR.search(doc[max(0, m.start() - 8):m.start()].rstrip(".)'\"")):
            b = m.start(); break
    return a, b


REF = re.compile(r"\\(?:ref|cref|Cref|autoref|figref|Figref|fref|Fref|subref|vref|hyperref)\*?(?:\[[^\]]*\])?\{([^}]+)\}")


def mentions(doc, labels, secs, fig_spans):
    out = []
    for m in REF.finditer(doc):
        keys = [k.strip() for k in m.group(1).split(",")]
        if not any(k in labels for k in keys):
            continue
        if any(a <= m.start() < b for a, b in fig_spans):
            continue  # inside a float
        a, b = sentence_bounds(doc, m.start(), m.end())
        sent = totext(doc[a:b]).strip(" .") + "."
        top, sub = section_at(secs, m.start())
        out.append({"keys": [k for k in keys if k in labels], "text": sent[:900],
                    "section": top[0] if top else None, "appendix": bool(top and top[1]), "subsection": sub})
    return out

# ---------------------------------------------------------------- images

def resolve(name, d, gpaths):
    name = name.strip()
    for b in gpaths + [""]:
        for ext in ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps", ".PNG", ".JPG", ".PDF", ".svg"):
            p = os.path.normpath(os.path.join(d, b, name + ext))
            if p.startswith(d) and os.path.isfile(p):
                return p
    return None


def to_png(src, dst):
    try:
        ext = src.lower().rsplit(".", 1)[-1]
        if ext == "pdf":
            doc = pymupdf.open(src); pg = doc[0]
            z = min(3.0, MAXPX / max(pg.rect.width, pg.rect.height, 1))
            pg.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False).save(dst); return True
        if ext in ("eps", "ps"):
            subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dEPSCrop", "-sDEVICE=png16m", "-r150",
                            "-sOutputFile=" + dst, src], timeout=60, check=True, capture_output=True)
        else:
            im = Image.open(src); im.load(); im = im.convert("RGB"); im.save(dst)
        im = Image.open(dst); im.thumbnail((MAXPX, MAXPX)); im.save(dst); return True
    except Exception:
        return False


def montage(pngs, dst):
    ims = [Image.open(p) for p in pngs]
    for im in ims:
        im.thumbnail((600, 600))
    cols = min(len(ims), 4); rows = (len(ims) + cols - 1) // cols
    W, H = max(i.width for i in ims), max(i.height for i in ims)
    out = Image.new("RGB", (cols * W, rows * H), "white")
    for k, im in enumerate(ims):
        out.paste(im, ((k % cols) * W, (k // cols) * H))
    out.save(dst)


CAPRE = re.compile(r"^\s*(Figure|Fig\.?|FIGURE|FIG\.?)\s*([A-Z]?\.?\d+(?:\.\d+)?)\s*[:.|]")


def pdf_captions(pdf):
    """Caption blocks in the paper's PDF: list of (num, page, rect, text). A block that starts with
    'Figure N:' is preferred; for numbers not found that way, a line inside a block that starts so."""
    out, extra = [], []
    try:
        doc = pymupdf.open(pdf)
    except Exception:
        return None, []
    for pno, pg in enumerate(doc):
        for b in pg.get_text("dict")["blocks"]:
            lines = [("".join(sp["text"] for sp in ln["spans"]), pymupdf.Rect(ln["bbox"])) for ln in b.get("lines", [])]
            for i, (t, r) in enumerate(lines):
                m = CAPRE.match(t)
                if m:
                    rect = pymupdf.Rect(r)
                    for _, r2 in lines[i:]:
                        rect |= r2
                    text = " ".join(x for x, _ in lines[i:])
                    (out if i == 0 else extra).append((m.group(2), pno, rect, " ".join(text.split())))
    have = {c[0] for c in out}
    out += [c for c in extra if c[0] not in have]
    out.sort(key=lambda c: (c[1], c[2].y0))
    return doc, out


def _columns(pg, cap_rect):
    """x-range of the figure from the page layout and the caption's position."""
    W = pg.rect.width
    prose = lambda t: len(t) > 200 and sum(c.isalpha() for c in t) > 0.6 * len(t)   # not table rows of numbers
    body = [pymupdf.Rect(b[:4]) for b in pg.get_text("blocks") if prose(b[4])]
    narrow = sum(1 for r in body if r.width < 0.5 * W)
    two_col = bool(body) and narrow > len(body) / 2           # most long text blocks are column-wide
    if cap_rect.width > 0.55 * W:                                # full-width caption: full-width figure
        return pg.rect.x0 + 15, pg.rect.x1 - 15
    if two_col and cap_rect.x1 <= W / 2 + 15:                    # caption in the left column
        return pg.rect.x0 + 10, W / 2 + 5
    if two_col and cap_rect.x0 >= W / 2 - 15:                    # caption in the right column
        return W / 2 - 5, pg.rect.x1 - 10
    full = (pg.rect.x0 + 15, pg.rect.x1 - 15)
    if two_col:                         # short centred caption of a full-width figure* on a two-column page
        return full
    # one-column page, narrow caption: a wrapped figure if prose runs beside the caption's lines
    left, right = [], []
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            t = "".join(sp["text"] for sp in ln["spans"]); r = pymupdf.Rect(ln["bbox"])
            if len(t.strip()) >= 3 and r.y1 > cap_rect.y0 + 2 and r.y0 < cap_rect.y1 - 2:   # any text level with the caption
                if r.x1 < cap_rect.x0 - 5:
                    left.append(r.x1)
                elif r.x0 > cap_rect.x1 + 5:
                    right.append(r.x0)
    if right and not left:              # figure wrapped on the left, text on the right
        return pg.rect.x0 + 15, min(right) - 3
    if left and not right:              # figure wrapped on the right
        return max(left) + 3, pg.rect.x1 - 15
    if left and right:                  # e.g. three figures side by side: the caption's own span
        return max(left) + 3, min(right) - 3
    return full


def _region(pg, cap_rect, x0, x1, above=True):
    """Vertical extent between the caption and the nearest body-text block / other caption on that side.
    A block bounds the region only if most of its width lies inside [x0, x1]."""
    lim = pg.rect.y0 + 20 if above else pg.rect.y1 - 20
    for b in pg.get_text("blocks"):
        r = pymupdf.Rect(b[:4])
        inside = max(0.0, min(r.x1, x1) - max(r.x0, x0))
        if inside < 0.5 * r.width and inside < 0.4 * (x1 - x0):
            continue
        body = len(b[4]) > 150 and sum(c.isalpha() for c in b[4]) > 0.6 * len(b[4]) and not CAPRE.match(b[4]) \
            and r.width > 0.35 * (x1 - x0)
        table = len(b[4]) > 80 and sum(c.isdigit() for c in b[4]) > 0.3 * len(b[4]) and r.width > 0.6 * (x1 - x0)
        body = body or table
        other = re.match(r"^\s*(Figure|Fig\.?|FIGURE|Table|TABLE)\s*[A-Z]?\.?\d+", b[4]) and r != cap_rect
        if body or other:
            if above and r.y1 <= cap_rect.y0 - 2:
                lim = max(lim, r.y1)
            if not above and r.y0 >= cap_rect.y1 + 2:
                lim = min(lim, r.y0)
    # other captions that share a text block with axis labels: check line by line
    for blk in pg.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            t = "".join(sp["text"] for sp in ln["spans"]); r = pymupdf.Rect(ln["bbox"])
            if re.match(r"^\s*(Figure|Fig\.?|FIGURE|Table|TABLE)\s*[A-Z]?\.?\d+\s*[:.|]", t) \
                    and max(0.0, min(r.x1, x1) - max(r.x0, x0)) > 0.3 * r.width:
                if above and r.y1 <= cap_rect.y0 - 2:
                    lim = max(lim, r.y1)
                if not above and r.y0 >= cap_rect.y1 + 2:
                    lim = min(lim, r.y0)
    return pymupdf.Rect(x0, lim, x1, cap_rect.y0) if above else pymupdf.Rect(x0, cap_rect.y1, x1, lim)


def _content(pg, region, cap_rect=None):
    """Bounding box of graphics and short text inside the region; whether any vector drawing or raster image
    touches it; how much text it holds."""
    content = pymupdf.Rect(); graphic = False
    for d in pg.get_drawings():
        r = d["rect"]
        if r.intersects(region):
            graphic = True                                   # any drawing, also a frame taller than the region
            if r.height < region.height + 5:
                content |= (r & region)
    for info in pg.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.intersects(region):
            graphic = True; content |= (r & region)
    # a framed figure (box drawn around it) next to the caption: take the whole frame, even if prose is inside
    for d in pg.get_drawings():
        r = d["rect"]
        if cap_rect is not None and (r.intersects(cap_rect) or r.height > 0.7 * pg.rect.height):
            continue
        if r.width > 0.5 * region.width and r.height > 40 and r.x0 >= region.x0 - 20 and r.x1 <= region.x1 + 20 \
                and ((abs(r.y1 - region.y1) < 40 and r.y1 <= region.y1 + 3) or (abs(r.y0 - region.y0) < 40 and r.y0 >= region.y0 - 3)):
            graphic = True; content |= r
    chars = 0
    for b in pg.get_text("blocks"):
        r = pymupdf.Rect(b[:4])
        if r in region and len(b[4]) < 250:
            content |= r; chars += len(b[4])
    return content, graphic, chars


def crop_above(doc, pno, cap_rect, dst):
    """Figure image: the graphics between the caption and the nearest body text, within the caption's column.
    Usually above the caption; below it when only running text lies above and graphics lie below (captions
    placed on top, as in economics papers)."""
    pg = doc[pno]
    x0, x1 = _columns(pg, cap_rect)
    cands = []
    for above in (True, False):
        region = _region(pg, cap_rect, x0, x1, above)
        if region.height < 25:
            continue
        content, graphic, chars = _content(pg, region, cap_rect)
        if content.is_empty or content.height < 25 or content.width < 40:
            continue
        if not graphic and chars > 400:                      # only running text: the figure is not here
            continue
        cands.append((not graphic, not above, content))      # prefer the side with graphics, then above
    if not cands:
        return False
    best = min(cands, key=lambda c: c[:2])[2]
    clip = (best + (-4, -4, 4, 2)) & pg.rect
    z = min(3.0, MAXPX / max(clip.width, clip.height))
    pg.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=clip, alpha=False).save(dst)
    return True


def words(t):
    return [w for w in re.findall(r"[A-Za-z]{4,}", t.lower())][:12]

# ---------------------------------------------------------------- main

def tex_figures(doc):
    """Candidate figure sites in the expanded source: figure environments, \\captionof{figure} and
    \\captionsetup{type=figure}\\caption. Returns list of (start, end, body)."""
    figs = envs(doc, FIG_ENV)
    spans = [(a, b) for a, b, _ in figs]
    sites = [(m, m.end()) for m in re.finditer(r"\\captionof\s*\{figure\}", doc)]
    for m in re.finditer(r"\\captionsetup\s*\{[^}]*type\s*=\s*figure[^}]*\}", doc):
        c = re.compile(r"\\caption\s*(?=[\[{])").search(doc, m.end(), m.end() + 400)
        if c:
            sites.append((m, c.end()))
    for m, capstart in sorted(sites, key=lambda x: x[0].start()):
        if any(a <= m.start() < b for a, b in spans):
            continue
        prev = max([b for a, b in spans if b <= m.start()] + [m.start() - 2500, 0])
        st = prev
        for k in ("\\begin{center}", "\\begin{minipage}", "\\twocolumn[", "\\begin{strip}", "\\newcommand", "\\def"):
            j = doc.rfind(k, prev, m.start())
            if j > st and not GFX.search(doc, prev, j):
                st = j
        i = capstart
        if doc[i:i + 1] == "[":
            _, i = bracketed(doc, i)
        try:
            cap, en = braced(doc, doc.index("{", i))
        except ValueError:
            continue
        lab = re.match(r"\s*\\label\{[^}]+\}", doc[en:])
        label = lab.group(0) if lab else ""
        en += lab.end() if lab else 0
        figs.append((st, en, doc[st:m.start()] + "\\caption{" + cap + "}" + label))
        spans.append((st, en))
    figs.sort(key=lambda f: f[0])
    return figs


def process(row):
    aid = row["arxiv_id"]; d = os.path.abspath(os.path.join(SD, "src", aid))
    main = find_main(d)
    pdfdoc, pcaps = pdf_captions(os.path.join(CORPUS, row["pdf"]))
    seen = set(); uniq = []
    for c in pcaps:                       # one caption block per printed number
        if c[0] not in seen:
            seen.add(c[0]); uniq.append(c)
    pcaps = uniq
    doc = expand(main, os.path.dirname(main)) if main else ""
    gp = []
    if main:
        gp = [g for _, _, a in macro_args(strip_comments(read(main) or ""), "graphicspath") for g in re.findall(r"\{([^}]*)\}", a)]
        gp = [os.path.join(os.path.relpath(os.path.dirname(main), d), g) for g in gp] + [os.path.relpath(os.path.dirname(main), d)]
    secs = sections(doc)
    figs = tex_figures(doc)
    spans = [(a, b) for a, b, _ in figs]
    texfigs = []
    for st, en, body in figs:
        main_body = strip_sub(body)
        caps = macro_args(main_body, "caption")
        if not caps:
            continue
        cap = totext(caps[-1][2])
        if any(t["caption"] == cap and t["body"] == body for t in texfigs):
            continue                      # macro defined in the preamble and used later
        top = section_at(secs, st)[0]
        texfigs.append({"st": st, "body": body, "caption": cap,
                        "labels": re.findall(r"\\label\{([^}]+)\}", main_body),
                        "section": top[0] if top else None, "appendix": bool(top and top[1]),
                        "star": doc[st:st + 15].startswith("\\begin{figure*")})
    # match tex figures to PDF captions (one to one, by caption words)
    pairs = []
    for ti, t in enumerate(texfigs):
        cw = set(words(t["caption"]))
        for pi, (num, pno, r, txt) in enumerate(pcaps):
            ov = len(cw & set(words(txt[txt.find(" ") + 1:]))) / max(1, len(cw))
            if ov >= 0.4:
                pairs.append((ov, ti, pi))
    t2p, used = {}, set()
    for ov, ti, pi in sorted(pairs, reverse=True):
        if ti not in t2p and pi not in used:
            t2p[ti] = pi; used.add(pi)
    p2t = {pi: ti for ti, pi in t2p.items()}
    if pcaps:
        order = [(pi, p2t.get(pi)) for pi in range(len(pcaps))]
    else:                                 # no caption found in the PDF: fall back to source order
        order = [(None, ti) for ti in range(len(texfigs))]
    fd = os.path.join(SD, "figures", aid); os.makedirs(fd, exist_ok=True)
    recs = []
    for k, (pi, ti) in enumerate(order, 1):
        num = pcaps[pi][0] if pi is not None else str(k)
        tag = num.replace(".", "_")
        t = texfigs[ti] if ti is not None else None
        rec = {"paper": aid, "fig_id": f"{aid}-fig{tag}", "figure_number": f"Figure {num}",
               "pdf_page": pcaps[pi][1] + 1 if pi is not None else None,
               "source": "tex+pdf" if (t and pi is not None) else ("tex" if t else "pdf"),
               "caption": t["caption"] if t else re.sub(r"^\s*\S+\s*\S+\s*[:.|]\s*", "", pcaps[pi][3]),
               "labels": t["labels"] if t else [], "section": t["section"] if t else None,
               "appendix": t["appendix"] if t else None, "star": t["star"] if t else None,
               "graphics": [], "graphic_images": [], "tikz": False, "panels": [], "mentions": []}
        img = os.path.join(fd, f"fig{tag}.png"); rec["image"] = rec["image_source"] = None
        if pi is not None and crop_above(pdfdoc, pcaps[pi][1], pcaps[pi][2], img):
            rec["image"], rec["image_source"] = img, "pdf-crop"
        if t:
            body = t["body"]
            rec["graphics"] = [m.group(3) for m in GFX.finditer(body)]
            rec["tikz"] = bool("tikzpicture" in body or "\\begin{axis}" in body or re.search(r"\\input\{[^}]*\.(tikz|pgf)", body))
            for j, p in enumerate(panels_of(body)):
                rec["panels"].append({"letter": "(" + "abcdefghijklmnopqrstuvwxyz"[j % 26] + ")", "caption": totext(p["caption_tex"]),
                                      "label": p["label"], "graphics": p["gfx"], "tikz": p["tikz"]})
            conv = []
            for g in rec["graphics"]:
                pth = resolve(g, d, gp)
                if pth:
                    q = os.path.join(fd, f"fig{tag}_g{len(conv) + 1}.png")
                    if to_png(pth, q):
                        conv.append((g, q))
            gmap = dict(conv)
            for p in rec["panels"]:
                imgs = [gmap[g] for g in p["graphics"] if g in gmap]
                p["image"] = os.path.relpath(imgs[0], SD) if len(imgs) == 1 else None
            rec["graphic_images"] = [os.path.relpath(q, SD) for _, q in conv]
            if rec["image"] is None and conv:
                if len(conv) == 1:
                    rec["image"], rec["image_source"] = conv[0][1], "graphic-file"
                else:
                    montage([q for _, q in conv], img); rec["image"], rec["image_source"] = img, "montage"
            labs = set(rec["labels"]) | {p["label"] for p in rec["panels"] if p["label"]}
            rec["mentions"] = mentions(doc, labs, secs, spans) if labs else []
        if rec["image"]:
            rec["image"] = os.path.relpath(rec["image"], SD)
        recs.append(rec)
    return aid, recs, len(texfigs), len(pcaps)


if __name__ == "__main__":
    from multiprocessing import Pool
    ARG = sys.argv[3] if len(sys.argv) > 3 else None
    SAMPLE = ARG if ARG and ARG.endswith(".csv") else "sample.csv"      # e.g. sample_extra.csv
    sample = list(csv.DictReader(open(os.path.join(SD, SAMPLE))))
    ONLY = set(ARG.split(",")) if ARG and not ARG.endswith(".csv") else None
    if ONLY:
        sample = [r for r in sample if r["arxiv_id"] in ONLY]
    sample = [r for r in sample if os.path.exists(os.path.join(SD, "src", r["arxiv_id"], ".done"))]
    stats = {}
    OUT = "figures_test.jsonl" if ONLY else ("figures.jsonl" if SAMPLE == "sample.csv" else "figures_" + SAMPLE[7:-4] + ".jsonl")
    with open(os.path.join(SD, OUT), "w") as out, Pool(12) as pool:
        jobs = [(r["arxiv_id"], pool.apply_async(process, (r,))) for r in sample]
        for aid0, job in jobs:
            try:        # a worker killed by a native crash (MuPDF) loses its task; don't wait forever
                aid, recs, ntex, npdf = job.get(timeout=900)
            except Exception as e:
                print(aid0, "FAILED", type(e).__name__, flush=True); continue
            for r in recs:
                out.write(json.dumps(r) + "\n")
            stats[aid] = {"figures": len(recs), "tex_figures": ntex, "pdf_captions": npdf,
                          "matched": sum(r["source"] == "tex+pdf" for r in recs)}
            print(aid, stats[aid], flush=True)
    if not ONLY:
        json.dump(stats, open(os.path.join(SD, OUT.replace("figures", "extract_stats").replace(".jsonl", ".json")), "w"), indent=1)
