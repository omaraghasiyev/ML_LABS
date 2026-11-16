
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

scripts = [
    "inspect_data.py",
    "validate_data.py",
    "pipeline.py",
    "label_audit.py",
    "hash_dataset.py",
]

print("=" * 50, flush=True)
print("LAB 4 - REPRODUCIBLE DATA PIPELINE", flush=True)
print("=" * 50, flush=True)

for script in scripts:
    print(f"\nRunning {script}...", flush=True)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / script),
        ],
        check=True,
    )

print("\n" + "=" * 50)
print("LAB 4 PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 50)
