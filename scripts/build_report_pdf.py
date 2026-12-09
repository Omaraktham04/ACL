"""Export REPORT.md to REPORT.pdf (after you fill in names, IDs and the raters' scores).

    python scripts/build_report_pdf.py

Needs pandoc and Google Chrome / Chromium on the PATH.  Without them, open
REPORT.md in VS Code (Markdown preview -> print) or on GitHub and print to PDF.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
pandoc = shutil.which("pandoc")
chrome = next((shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge")
               if shutil.which(c)), None)
if not pandoc or not chrome:
    sys.exit("pandoc and Chrome/Chromium are needed; otherwise print REPORT.md to PDF from VS Code or GitHub.")
with tempfile.TemporaryDirectory() as tmp:
    html = Path(tmp) / "REPORT.html"
    subprocess.run([pandoc, "REPORT.md", "-f", "gfm", "-t", "html5", "-s", "--metadata",
                    "pagetitle=PitWall - Milestone 3 report", "--css", str(ROOT / "docs" / "report.css"),
                    "--embed-resources", "-o", str(html)], cwd=ROOT, check=True)
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={ROOT / 'REPORT.pdf'}", html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f"wrote {ROOT / 'REPORT.pdf'}")
