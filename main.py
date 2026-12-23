import subprocess
import sys
from pathlib import Path

# Path to your src folder
SRC_DIR = Path(__file__).parent / "src"

# Order in which to run your scripts
SCRIPTS = [
    "clean_data.py",
    "data_understanding.py",
    "eda.py",
    "preprocessing.py",
    "train_test_split.py",
    "model_training.py",
]


def run_pipeline():
    for script_name in SCRIPTS:
        script_path = SRC_DIR / script_name

        if not script_path.exists():
            print(f"[SKIP] File not found: {script_path}")
            continue

        print(f"\n================ RUNNING: {script_name} ================")
        result = subprocess.run([sys.executable, str(script_path)], check=False)

        if result.returncode != 0:
            print(f"\n[ERROR] {script_name} failed with exit code {result.returncode}. Stopping pipeline.")
            break
    else:
        print("\n================ ALL SCRIPTS COMPLETED ================")


if __name__ == "__main__":
    run_pipeline()