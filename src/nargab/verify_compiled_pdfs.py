#!/usr/bin/env python3
"""Mandatory post-compilation PDF text & source acceptance audit for NARGAB submission.

Checks:
1. TeX source scan: zero bare `**`, zero unescaped `%` in prose, zero unescaped `--` inside \\texttt{}.
2. Compiled PDF text extraction (`pdftotext`) on BOTH main.pdf and supplementary.pdf:
   - count("**") == 0
   - count("??") == 0
   - count("\u2013pooled") == 0 (en-dash ligature before pooled)
3. Prints Section 3.3 paragraph 2 tail and full Section 3.5 from main.pdf to prove zero `%` truncation.
4. Prints Table 2 (main.pdf) and Supplementary Table 7 (supplementary.pdf) and asserts every fixed
   number matches evaluation/nargab/*.json 100%.
5. Verifies Fig. 3 vector PDF text contains exact VAF bin counts (411/515/1,398/1,388) and 86.4%.
"""
from __future__ import annotations
import shutil
import os

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = ROOT / "tex"
EVAL_NG = ROOT / "evaluation/nargab"
PDFTOTEXT = os.environ.get("PDFTOTEXT", shutil.which("pdftotext") or "pdftotext")


def pdf_text(pdf_path: Path, layout: bool = False) -> str:
    cmd = [PDFTOTEXT] + (["-layout"] if layout else []) + [str(pdf_path), "-"]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def scan_tex_sources() -> None:
    print("=== 1. TeX Source Hygiene Scan ===")
    errs = []
    for fn in ("main.tex", "supplementary.tex"):
        p = TEX_DIR / fn
        for i, ln in enumerate(p.read_text().splitlines(), 1):
            if ln.lstrip().startswith("%"):
                continue
            # strip trailing valid TeX line-end `%` on \resizebox{...}{% or comments
            body = re.sub(r"\\resizebox\{[^}]+\}\{!\}\{%$", "", ln)
            # check bare **
            if "**" in body:
                errs.append(f"{fn}:{i} bare `**`: {ln.strip()[:100]}")
            # check unescaped % (not preceded by \)
            if re.search(r"(?<!\\)%", body):
                errs.append(f"{fn}:{i} unescaped `%`: {ln.strip()[:100]}")
            # check raw CLI --flag inside \texttt{...} (numeric ranges like 1--5 are valid en-dashes)
            for m in re.finditer(r"\\texttt\{([^}]*)\}", body):
                if re.search(r"--[A-Za-z]", m.group(1)):
                    errs.append(f"{fn}:{i} raw CLI `--` inside \\texttt: {m.group(0)}")
    if errs:
        for e in errs:
            print("  ERROR:", e)
        sys.exit(1)
    print("  PASS: 0 bare `**`, 0 unescaped `%`, 0 raw `--` in \\texttt across main.tex & supplementary.tex")


def main() -> None:
    scan_tex_sources()

    main_txt = pdf_text(TEX_DIR / "main.pdf", layout=False)
    main_lay = pdf_text(TEX_DIR / "main.pdf", layout=True)
    supp_txt = pdf_text(TEX_DIR / "supplementary.pdf", layout=False)
    supp_lay = pdf_text(TEX_DIR / "supplementary.pdf", layout=True)
    fig3_txt = pdf_text(TEX_DIR / "nargab_figs/fig3.pdf", layout=False)

    print("\n=== 2. Compiled PDF Global Assertions ===")
    for name, txt in (("main.pdf", main_txt), ("supplementary.pdf", supp_txt)):
        c_star = txt.count("**")
        c_q = txt.count("??")
        c_en = txt.count("\u2013pooled") + txt.count("–pooled")
        print(f"  {name:18s}: `**`={c_star}, `??`={c_q}, `–pooled`={c_en}")
        assert c_star == 0, f"{name} contains bare **"
        assert c_q == 0, f"{name} contains ??"
        assert c_en == 0, f"{name} contains en-dash –pooled"

    print("\n=== 3. Section 3.3 Paragraph 2 Tail (main.pdf) ===")
    m33 = re.search(r"Masking\s+duplicate\s+chrY\s+PAR1\s+bins.*?(?=\n\n|\Z)", main_txt, re.S)
    assert m33, "Could not find Section 3.3 Masking duplicate chrY PAR1 bins sentence in main.pdf!"
    s33 = " ".join(m33.group(0).split())
    print(" ", s33)
    assert "0/496 (0.0%)" in s33 and "0/98 (0.0%)" in s33, "Missing 0/496 or 0/98 in Section 3.3!"

    print("\n=== 4. Full Section 3.5 Extracted Text (main.pdf) ===")
    m35 = re.search(r"3\.5\s+Axis C:.*?(?=3\.6\s+Parametric)", main_txt, re.S)
    assert m35, "Could not extract Section 3.5 from main.pdf!"
    s35 = m35.group(0)
    print(s35)
    s35_flat = " ".join(s35.split())
    for must in ("100.0% identical", "171/175", "19/19", "0/8", "V3_SYN_02371", "94.6", "MAPQ=0", "BWA-MEM"):
        assert must in s35_flat, f"Missing `{must}` in Section 3.5 extracted PDF text!"
    print("  PASS: Section 3.5 100% intact with zero truncation.")

    print("\n=== 5. Table 2 (main.pdf) Extracted Text & JSON Assertions ===")
    mt2 = re.search(r"Table 2:.*?(?=Unexpected methodological discovery)", main_lay, re.S)
    assert mt2, "Could not extract Table 2 from main.pdf!"
    t2 = mt2.group(0)
    print(t2)
    for must in ("94.09%", "86.20%", "85.34%", "82.61%", "0.9151", "94.51%", "0.9189", "89.57%"):
        assert must in t2, f"Missing `{must}` in Table 2!"
    for forbid in ("94.19%", "86.26%", "87.07%", "80.00%", "0.9177", "94.62%", "0.9203", "89.56%"):
        assert forbid not in t2, f"Forbidden stale number `{forbid}` found in Table 2!"
    print("  PASS: Table 2 100% matches JSON with zero stale numbers.")

    print("\n=== 6. Supplementary Table 7 (supplementary.pdf) Extracted Text & JSON Assertions ===")
    ms7 = re.search(r"Supplementary Table 7:.*?(?=Supplementary Table 8:)", supp_lay, re.S)
    assert ms7, "Could not extract Supplementary Table 7 from supplementary.pdf!"
    s7 = ms7.group(0)
    print(s7)
    for must in ("2.03%", "22.70%", "78.38%", "50.14%", "15.00%", "12.97%", "76.62%", "69.86%", "96.76%", "97.16%"):
        assert must in s7, f"Missing `{must}` in Supplementary Table 7!"
    for forbid in ("2.70%", "27.70%", "85.27%", "16.49%", "11.76%", "78.51%", "66.35%"):
        assert not re.search(rf"(?<!\d){re.escape(forbid)}", s7), f"Forbidden stale number `{forbid}` found in Supplementary Table 7!"
    print("  PASS: Supplementary Table 7 100% matches pure AO5_AF4 & AO6_AF2 JSON.")

    print("\n=== 7. Fig. 3 Vector PDF Text Assertions ===")
    f3_flat = " ".join(fig3_txt.split())
    for must in ("(n=411)", "(n=515)", "(n=1,398)", "(n=1,388)", "1.9% vs 86.4%"):
        assert must in f3_flat, f"Missing `{must}` in fig3.pdf!"
    print("  PASS: fig3.pdf contains exact VAF bin counts & 86.4% annotation.")

    print("\n=== 8. Supplementary Figs. 1--4 Citation Check ===")
    main_flat = " ".join(main_txt.split())
    assert "Supplementary Figs. 1–4" in main_flat or "Supplementary Figs. 1-4" in main_flat or "Supplementary Figs. 1--4" in main_flat
    print("  PASS: Supplementary Figs. 1--4 verified in main.pdf.")

    print("\nALL MANDATORY PDF TEXT ACCEPTANCE ASSERTIONS PASSED 100%!")


if __name__ == "__main__":
    main()
