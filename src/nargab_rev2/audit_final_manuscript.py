#!/usr/bin/env python3
"""Automated triple audit for NARGAB Rev2 manuscript (LaTeX/PDF integrity, De-AI style, JSON accuracy, SHA-256)."""
from __future__ import annotations
import shutil
import os

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GENE_NGS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
from src.nargab_rev2.run_mc8_stats_and_final_audit import verify_frozen_assets_postrun

TEX_DIR = ROOT / "tex"
PDFTOTEXT = os.environ.get("PDFTOTEXT", shutil.which("pdftotext") or "pdftotext")


def extract_pdf_text(pdf: Path) -> str:
    return subprocess.check_output([PDFTOTEXT, str(pdf), "-"], text=True, errors="replace")


def extract_prose_only(tex: str) -> str:
    """Strip preamble, tables, figures, equations, bibliography, and captions to inspect pure prose."""
    body = tex.split(r"\begin{document}")[1].split(r"\begin{thebibliography}")[0]
    for env in ("table", "figure", "equation", "align"):
        body = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", body, flags=re.S)
    body = re.sub(r"%.*", "", body)
    return body


def main() -> None:
    main_tex = (TEX_DIR / "main.tex").read_text(encoding="utf-8")
    supp_tex = (TEX_DIR / "supplementary.tex").read_text(encoding="utf-8")
    main_pdf_txt = extract_pdf_text(TEX_DIR / "main.pdf")
    supp_pdf_txt = extract_pdf_text(TEX_DIR / "supplementary.pdf")

    issues: list[str] = []
    checks: dict[str, object] = {}

    # 1. PDF cleanliness (including broken LaTeX {} in URLs/DOIs!)
    for label, txt in [("main.pdf", main_pdf_txt), ("supplementary.pdf", supp_pdf_txt)]:
        n_stars = txt.count("**")
        n_q = txt.count("??")
        n_dash_pool = txt.count("–pooled")
        n_braces = txt.count("{}")
        checks[f"{label}_clean"] = {
            "stars": n_stars, "undef_ref_qq": n_q,
            "en_dash_pooled": n_dash_pool, "broken_braces": n_braces,
        }
        if n_stars or n_q or n_dash_pool or n_braces:
            issues.append(f"{label} artifact check failed: stars={n_stars}, ??={n_q}, en_dash_pooled={n_dash_pool}, braces={n_braces}")

    # 2. Citation & Reference closure on main.tex
    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", main_tex))
    cites = set()
    for m in re.findall(r"\\cite\{([^}]+)\}", main_tex):
        for k in m.split(","):
            cites.add(k.strip())
    uncited = sorted(bibs - cites)
    undef_cites = sorted(cites - bibs)
    checks["citations"] = {"total_bibitems": len(bibs), "total_cited": len(cites), "uncited": uncited, "undefined": undef_cites}
    ordered = list(dict.fromkeys(key.strip() for group in re.findall(r"\\cite\{([^}]+)\}",main_tex) for key in group.split(",")))
    checks["first_citation_order"] = ordered == re.findall(r"\\bibitem\{([^}]+)\}",main_tex)
    if not checks["first_citation_order"]:
        issues.append("Bibliography differs from first citation order")
    marks = re.findall(r"\b(?:rev[2-6]|mc[1-9]|gate\s*0|patch\s*[23])\b|nargab_rev\d|zenodo\.25233324", main_pdf_txt+" "+supp_pdf_txt, re.I)
    checks["legacy_markers"] = marks
    if marks:
        issues.append("Legacy manuscript labels or DOI found")
    if uncited:
        issues.append(f"Uncited bibitems: {uncited}")
    if undef_cites:
        issues.append(f"Undefined citations: {undef_cites}")

    # 3. Abstract word count (strict NARGAB <= 200 words cap!)
    abs_m = re.search(r"Abstract\s+(.*?)\s+(?:Keywords|1\s+Introduction)", main_pdf_txt, flags=re.S)
    abs_txt_clean = re.sub(r"-\n\s*", "", abs_m.group(1).strip()) if abs_m else ""
    abs_words = len(abs_txt_clean.split()) if abs_m else -1
    checks["abstract_word_count"] = abs_words
    if not (150 <= abs_words <= 200):
        issues.append(f"Abstract word count out of NARGAB <=200 cap: {abs_words}")

    # 4. De-AI style & zero engineering-bleed audit on main.tex prose
    prose = extract_prose_only(main_tex)
    ai_banned = [
        r"\bCrucially\b", r"\bNotably\b", r"\bMoreover\b", r"\bFurthermore\b",
        r"\bAdditionally\b", r"\bSpecifically\b", r"\bAccordingly\b", r"\bConsequently\b",
        r"\bTaken together\b", r"\bdelve\b", r"\bshowcase\b", r"\bunderscor",
        r"\bpivotal\b", r"\bparamount\b", r"\bseamless", r"\bbridge the gap\b",
    ]
    ai_hits = {}
    for pat in ai_banned:
        m = re.findall(pat, prose, flags=re.I)
        if m:
            ai_hits[pat] = m
    checks["de_ai_banned_hits"] = ai_hits
    if ai_hits:
        issues.append(f"AI filler/transition hits in main prose: {ai_hits}")

    prose_no_cli = re.sub(r"\\texttt\{[^}]+\}", "", prose)
    bleed_pats = [
        r"\.json\b", r"\.tsv\b", r"(?<!hap)\.py\b", r"\.md\b", r"\.sh\b",
        r"\bMC10\b", r"\bMC[1-9]\b", r"\bGate~?0\b", r"V3\\_SYN\\_",
    ]
    bleed_hits = {}
    for pat in bleed_pats:
        m = re.findall(pat, prose_no_cli)
        if m:
            bleed_hits[pat] = m
    checks["engineering_bleed_hits"] = bleed_hits
    if bleed_hits:
        issues.append(f"Engineering bleed hits in main prose: {bleed_hits}")

    # Check MC10 absent from both PDFs completely
    if "MC10" in main_pdf_txt or "MC10" in supp_pdf_txt:
        issues.append("MC10 found in compiled PDFs!")

    # Check prose boundary pseudo-precision (0.0% / 100.0%) and bare numeric slashes (e.g., 82/94)
    prose_no_urls = re.sub(r"\\url\{[^}]+\}", "", prose)
    pct_pseudo = re.findall(r"(?<!\d)(?:0\.0|100\.0)\\?%", prose_no_urls)
    bare_slashes = re.findall(r"\b\d+/\d+\b", prose_no_urls)
    checks["prose_precision_and_slashes"] = {"pseudo_0_100": pct_pseudo, "bare_numeric_slashes": bare_slashes}
    if pct_pseudo:
        issues.append(f"Pseudo-precision 0.0%/100.0% in main prose: {pct_pseudo}")
    if bare_slashes:
        issues.append(f"Bare numeric slashes in main prose: {bare_slashes}")

    # 5. Required strings, SEQC2 accessions, NARGAB citations & zero orphaned Supplementary items
    required_in_pdf = [
        "10.5281/zenodo.25239225",
        "10.57760/sciencedb.0131a",
        "https://github.com/liyu-1028/gene-ngs",
        "PRJNA489865",
        "SRP162370",
        "NAR Genom. Bioinform.",
        "AI-assisted tool disclosure",
        "Ethics Statement",
        "96.3%",
        "100%",
        "87.72%",
        "93.29%",
        "0.0156",
        "0.2500",
        "72.0%",
        "GC_MAX_FRACTION",
        "audit_cli.py", "0.00055", "v3.3.0-nargab",
        "DeepSomatic",
        "Synth4bench",
        "CDKN2B",
        "CRLF2",
        "4,964",
        "96.61%",
        "NOTCH4",
        "AKT3",
        "TERT--ZNF595",
        "B2M--TRIM69",
    ]
    main_pdf_flat = re.sub(r"\s+", " ", main_pdf_txt)
    main_pdf_nobreak = re.sub(r"\s+", "", main_pdf_txt)
    missing_req = [
        s for s in required_in_pdf
        if s not in main_pdf_txt and s not in main_pdf_flat and s.replace(" ", "") not in main_pdf_nobreak
    ]
    checks["required_verified_strings_missing"] = missing_req
    if missing_req:
        issues.append(f"Missing verified strings in main.pdf: {missing_req}")

    # Verify all Supplementary Notes 1-8, Figs 1-4, Tables 1-12 are cited in main.tex
    def _expand_refs(kind_pat: str, text: str) -> set[int]:
        found: set[int] = set()
        for m in re.finditer(kind_pat + r"(?:s\.?|s|\.)?~?([0-9,\s\-–and]+)", text):
            chunk = m.group(1)
            for a, b in re.findall(r"(\d+)\s*(?:--|-|–)\s*(\d+)", chunk):
                found.update(range(int(a), int(b) + 1))
            for n in re.findall(r"\b(\d+)\b", chunk):
                found.add(int(n))
        return found

    cited_notes = _expand_refs(r"Supplementary Note", main_tex)
    cited_sfigs = _expand_refs(r"Supplementary Fig", main_tex)
    cited_stabs = _expand_refs(r"Supplementary Table", main_tex)
    miss_notes = sorted(set(range(1, 9)) - cited_notes)
    miss_sfigs = sorted(set(range(1, 5)) - cited_sfigs)
    miss_stabs = sorted(set(range(1, 13)) - cited_stabs)
    checks["supplementary_coverage"] = {
        "missing_notes": miss_notes, "missing_figs": miss_sfigs, "missing_tables": miss_stabs,
    }
    if miss_notes or miss_sfigs or miss_stabs:
        issues.append(f"Orphaned Supplementary items: notes={miss_notes}, figs={miss_sfigs}, tables={miss_stabs}")

    # 6. Frozen asset SHA-256 check
    integrity = verify_frozen_assets_postrun()
    checks["frozen_assets_35_intact"] = integrity["ALL_35_FROZEN_ASSETS_100PCT_INTACT"]
    if not integrity["ALL_35_FROZEN_ASSETS_100PCT_INTACT"]:
        issues.append("Frozen asset SHA-256 check failed!")

    out = {"PASS": len(issues) == 0, "issues": issues, "checks": checks}
    out_p = ROOT / "evaluation/nargab_rev2/FINAL_MANUSCRIPT_TRIPLE_AUDIT.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
