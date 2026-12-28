import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "senior-computer-vision-engineer"
PIPELINE, SCRIPTS = SKILL / "assets" / "pipeline", SKILL / "scripts"
sys.path[:0] = [str(PIPELINE), str(SCRIPTS)]


def run(*args, cwd=None):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
    return r.stdout
