#!/usr/bin/env python3
"""Static, read-only reproducibility audit of a Jupyter EEG notebook.

No EEG data are loaded, and no analytical results are fabricated.
"""
import argparse
import ast
import json
import re
from pathlib import Path

PATTERNS = {
    "absolute_local_path": re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\\\Users\\\\)"),
    "global_warning_suppression": re.compile(r"warnings\.filterwarnings\s*\(\s*['\"]ignore['\"]"),
    "csv_discovery": re.compile(r"(?:rglob|glob)\s*\(\s*['\"][^'\"]*\.csv"),
    "literal_p_value": re.compile(r"(?<![A-Za-z_])(?:p_value|pval|p_raw|p_fdr|p_adj)\s*[:=]\s*(?:0\.\d+|1\.0)"),
    "literal_effect_size": re.compile(r"(?<![A-Za-z_])(?:effect_size|cohens_d|hedges_g)\s*[:=]\s*-?\d+(?:\.\d+)?"),
}

def audit(notebook):
    doc = json.loads(Path(notebook).read_text(encoding="utf-8"))
    cells = doc.get("cells", [])
    findings = []
    syntax_errors = []
    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(src):
                line = src.count("\n", 0, match.start()) + 1
                findings.append({"cell": idx + 1, "line": line, "kind": name,
                                 "excerpt": src.splitlines()[line - 1].strip()[:160]})
        if src.strip():
            try:
                ast.parse(src)
            except SyntaxError as exc:
                # Notebook magics are not valid standalone Python.
                if not src.lstrip().startswith(("%", "!")):
                    syntax_errors.append({"cell": idx + 1, "message": str(exc)})
    return {
        "notebook": str(notebook), "cells": len(cells),
        "code_cells": sum(c.get("cell_type") == "code" for c in cells),
        "cells_with_saved_outputs": sum(bool(c.get("outputs")) for c in cells),
        "findings": findings, "syntax_errors": syntax_errors,
        "interpretation": "Static indicators only; not proof of incorrect scientific results."
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", default="MethodsX_EEG_Analysis.ipynb")
    parser.add_argument("--out", default="audit.json")
    args = parser.parse_args()
    result = audit(args.notebook)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {result['code_cells']} code cells; "
          f"{len(result['findings'])} risk indicators; "
          f"{len(result['syntax_errors'])} syntax exceptions. Report: {args.out}")

if __name__ == "__main__":
    main()
