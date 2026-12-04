"""PDF parsing via MinerU."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


def parse_pdfs(cfg: Dict[str, Any]) -> None:
    """Invoke MinerU on every PDF in input_path and write Markdown to output/mineru."""
    pdf_dir = Path(cfg["input_path"])
    out_dir = Path(cfg["output_path"]) / "mineru"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        cmd = [sys.executable, "-m", "magic_pdf", "-p", str(pdf), "-o", str(out_dir)]
        subprocess.run(cmd, check=True)
