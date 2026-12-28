import subprocess, sys
from pathlib import Path
for i in (1, 2, 3):
    subprocess.run([sys.executable, str(Path(__file__).parent / f"lab{i}" / "main.py")], check=True)
