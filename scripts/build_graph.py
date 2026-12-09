"""Build the Milestone 2 knowledge graph in your Neo4j by running the
unchanged Milestone 2 script kg/Create_kg.py on the CSVs in data/.

    1. copy config.example.txt to kg/config.txt and put your Neo4j password in it
    2. python scripts/build_graph.py

Create_kg.py looks for config.txt next to itself (kg/) and for the CSVs in the
working directory, so it is started from data/.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "kg" / "config.txt").is_file():
    sys.exit("kg/config.txt not found: copy config.example.txt to kg/config.txt and set your password.")
sys.exit(subprocess.call([sys.executable, str(ROOT / "kg" / "Create_kg.py")], cwd=ROOT / "data"))
