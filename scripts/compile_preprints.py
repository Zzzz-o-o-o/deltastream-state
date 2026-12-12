"""Compile English and Japanese Typst academic preprints to PDF and report any compiler warnings."""

from __future__ import annotations

import sys
from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parent.parent
PREPRINT_DIR = ROOT / "preprint"


def compile_one(typ_name: str) -> None:
    src = PREPRINT_DIR / typ_name
    if not src.exists():
        print(f"[Skip] {src} does not exist yet.")
        return
    dst = src.with_suffix(".pdf")
    try:
        pdf_bytes, warnings = typst.compile_with_warnings(str(src), root=str(ROOT))
    except typst.TypstError as e:
        print(f"[ERROR] {src.name}: {e} | details={getattr(e, 'diagnostics', e.args)}")
        raise
    dst.write_bytes(pdf_bytes)
    print(f"[OK] Compiled {src.name} -> {dst.name} ({len(pdf_bytes)/1024:.1f} KB) | warnings={len(warnings)}")
    for w in warnings:
        print(f"  [WARN] {w}")


def main() -> None:
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "DeltaStream_State_Archive_Preprint_en.typ",
        "DeltaStream_State_Archive_Preprint_ja.typ",
    ]
    for t in targets:
        compile_one(t)


if __name__ == "__main__":
    main()
