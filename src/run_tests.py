"""
Run the full test-suite and save the output as testing evidence
-> results/test_evidence.txt

Run:  python -m src.run_tests
"""
import platform
import subprocess
import sys
from datetime import datetime

import sklearn

from src import config


def main() -> int:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v", "--tb=short", "-rs", "-s", "-p", "no:cacheprovider"],
        cwd=config.ROOT, capture_output=True, text=True,
    )
    header = (
        "TruthLens - automated test evidence\n"
        f"Run at   : {datetime.now().isoformat(timespec='seconds')}\n"
        f"Python   : {platform.python_version()}   scikit-learn: {sklearn.__version__}\n"
        f"Exit code: {proc.returncode} ({'ALL PASSED' if proc.returncode == 0 else 'FAILURES - see below'})\n"
        + "=" * 78 + "\n"
    )
    out = config.RESULTS_DIR / "test_evidence.txt"
    out.write_text(header + proc.stdout + proc.stderr)
    print(proc.stdout[-3000:])
    print(f"\nEvidence saved to {out}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
