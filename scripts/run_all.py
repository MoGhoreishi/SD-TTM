"""Run the full analysis pipeline in order (about 20-30 minutes on two cores)."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ['s01_screening.py', 's02_calibration.py', 's03_identifiability.py', 's04_evaluation.py']

if __name__ == '__main__':
    for step in STEPS:
        t0 = time.time()
        print(f'\n=== {step} ===', flush=True)
        subprocess.run([sys.executable, str(HERE / step)], cwd=HERE, check=True)
        print(f'--- {step} finished in {time.time() - t0:.0f} s', flush=True)
