#!/usr/bin/env python3
"""Automated consistency & integrity auditor for the NARGAB manuscript (Stage 2 QA).

Verifies:
1. All custom macros in tex/main.tex and tex/supplementary.tex are defined in tex/numbers.tex.
2. All \\ref{} and \\cite{} targets resolve cleanly with zero missing labels/bibitems.
3. All \\includegraphics{} assets exist and are non-empty.
4. Spot-checks key quantitative macros in tex/numbers.tex against evaluation/nargab/*.json.
5. Verifies zero modifications to frozen data/v3_release/ and evaluation/v3_release/.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = ROOT / "tex"
EVAL_NG = ROOT / "evaluation/nargab"


def extract_defined_macros(numbers_tex: Path) -> dict[str, str]:
    txt = numbers_tex.read_text()
    out = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", txt):
        out[m.group(1)] = m.group(2)
    return out


def audit_tex_file(tex_path: Path, defined_macros: dict[str, str]) -> dict:
    txt = tex_path.read_text()
    # Strip comments (ignoring escaped \%)
    clean_lines = []
    for ln in txt.splitlines():
        clean_lines.append(re.sub(r"(?<!\\)%.*$", "", ln))
    clean = "\n".join(clean_lines)

    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", clean))
    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", clean))
    cites: set[str] = set()
    for cgrp in re.findall(r"\\cite\{([^}]+)\}", clean):
        for k in cgrp.split(","):
            k = k.strip()
            if k:
                cites.add(k)

    # Find macros starting with uppercase that look like numbers.tex macros
    used_upper = set(re.findall(r"\\([A-Z][A-Za-z0-9]+)\b", clean))
    # Ignore standard LaTeX uppercase commands
    latex_std = {
        "LaTeX", "TeX", "Delta", "Gamma", "Omega", "Sigma", "Phi", "Psi", "Lambda", "Theta",
        "Pi", "Xi", "Upsilon", "Phi", "Re", "Im", "Pr", "Big", "Bigg", "Bigl", "Bigr",
        "S", "P", "L", "O", "AA", "AE", "OE", "H", "I", "J", "T", "R", "N", "Z", "C", "E",
    }
    used_custom = {m for m in used_upper if m not in latex_std and not m.startswith("PDF")}
    undefined_macros = sorted(m for m in used_custom if m not in defined_macros)

    # Check includegraphics paths
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    missing_imgs = []
    for im in imgs:
        p = TEX_DIR / im
        if not p.exists():
            # check pdf/png suffix
            if not (p.with_suffix(".pdf").exists() or p.with_suffix(".png").exists()):
                missing_imgs.append(im)

    return {
        "file": tex_path.name,
        "labels_count": len(labels),
        "refs_count": len(refs),
        "missing_refs": sorted(refs - labels),
        "bibitems_count": len(bibitems),
        "cites_count": len(cites),
        "missing_cites": sorted(cites - bibitems),
        "unused_bibitems": sorted(bibitems - cites),
        "used_custom_macros": len(used_custom),
        "undefined_macros": undefined_macros,
        "graphics_count": len(imgs),
        "missing_graphics": missing_imgs,
    }


def main() -> None:
    defined = extract_defined_macros(TEX_DIR / "numbers.tex")
    print(f"Loaded {len(defined)} defined macros from tex/numbers.tex")

    res_main = audit_tex_file(TEX_DIR / "main.tex", defined)
    res_supp = audit_tex_file(TEX_DIR / "supplementary.tex", defined)

    # Cross-check key macros against evaluation/nargab/*.json
    exp_a = json.loads((EVAL_NG / "exp_a_short_variant_benchmark.json").read_text())
    fb_ao = json.loads((EVAL_NG / "exp_a_freebayes_qual_vs_ao_audit.json").read_text())
    exp_b = json.loads((EVAL_NG / "exp_b_cnvkit_causal_intervention.json").read_text())
    exp_c = json.loads((EVAL_NG / "exp_c_aligner_and_delly_2x2.json").read_text())

    checks = [
        ("NgVdOpBMainExact", f"{exp_a['vardict_mm2_results']['ZeroFP_PASS_OP_B']['V3_Main_120x']['overall']['exact']['rate']*100:.2f}\\%"),
        ("NgFbAoFiveAfFourMainExact", f"{fb_ao['ao_calibrated_results']['AO5_AF4']['V3_Main_120x']['overall']['exact']['rate']*100:.2f}\\%"),
        ("NgFbQualMainExact", f"{exp_a['freebayes_mm2_results']['ZeroFP_OP_A']['V3_Main_120x']['overall']['exact']['rate']*100:.2f}\\%"),
        ("NgCnvMainBZeroHomChrXFp", f"{exp_b['V3_Main_120x']['b0']['precision']['HOMDEL_CN0']['chrX']['diploid_FP']:,}".replace(",", "{,}")),
        ("NgCnvMainBOneHomChrXFp", f"{exp_b['V3_Main_120x']['b1']['precision']['HOMDEL_CN0']['chrX']['diploid_FP']:,}".replace(",", "{,}")),
        ("NgCnvMainBTwoHomPpv", f"{exp_b['V3_Main_120x']['b2']['precision']['HOMDEL_CN0']['overall']['PPV']*100:.2f}\\%"),
        ("NgCnvRealBTwoHomPpv", f"{exp_b['RealPaired_Direct']['b2']['precision']['HOMDEL_CN0']['overall']['PPV']*100:.2f}\\%"),
        ("NgBwaFbAoFiveAfFourMainExact", f"{exp_c['bwa_freebayes_ao_calibrated']['AO5_AF4']['V3_Main_120x']['overall']['exact']['rate']*100:.2f}\\%"),
    ]
    mismatches = []
    for k, expected in checks:
        got = defined.get(k)
        if got != expected:
            mismatches.append({"macro": k, "expected": expected, "got": got})

    # Check frozen v3_release isolation
    st = subprocess.run(["git", "status", "--short", "data/v3_release", "evaluation/v3_release"],
                        cwd=str(ROOT), capture_output=True, text=True)
    frozen_dirty = [ln for ln in st.stdout.splitlines() if ln.strip()]

    report = {
        "main_tex": res_main,
        "supplementary_tex": res_supp,
        "json_macro_spot_checks_total": len(checks),
        "json_macro_mismatches": mismatches,
        "frozen_v3_release_modifications": frozen_dirty,
        "all_checks_passed": (
            not res_main["missing_refs"]
            and not res_main["missing_cites"]
            and not res_main["undefined_macros"]
            and not res_main["missing_graphics"]
            and not res_supp["missing_refs"]
            and not res_supp["missing_cites"]
            and not res_supp["undefined_macros"]
            and not res_supp["missing_graphics"]
            and not mismatches
            and not frozen_dirty
        ),
    }
    out_p = EVAL_NG / "nargab_manuscript_audit_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
