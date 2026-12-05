"""
Create the single zip that is uploaded to GCR.

Included : source code, app, tests, trained model, results, report, docs
Excluded : data/raw, data/processed (large), caches, virtual envs, .git, old zips

Run:  python -m src.make_submission_zip --group 12
"""
import argparse
import zipfile

from src import config

EXCLUDE_DIRS = {"__pycache__", ".git", "venv", ".venv", "env", ".pytest_cache", ".ipynb_checkpoints",
                "raw", "processed"}
EXCLUDE_SUFFIX = {".pyc", ".zip"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="X", help="your group number")
    args = ap.parse_args()
    out = config.ROOT.parent / f"Group{args.group}_TruthLens.zip"

    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(config.ROOT.rglob("*")):
            rel = p.relative_to(config.ROOT)
            if p.is_dir() or any(part in EXCLUDE_DIRS for part in rel.parts) or p.suffix in EXCLUDE_SUFFIX:
                continue
            z.write(p, arcname=str(config.ROOT.name / rel))
            n += 1
    size = out.stat().st_size / 1e6
    print(f"Created {out}  ({n} files, {size:.1f} MB)")
    if not config.MODEL_FILES[config.PRIMARY_MODEL].exists():
        print("WARNING: trained model is missing from models/ - run the pipeline first.")
    if not (config.REPORT_DIR / "TruthLens_Report.md").exists():
        print("WARNING: report/TruthLens_Report.md not generated yet.")


if __name__ == "__main__":
    main()
