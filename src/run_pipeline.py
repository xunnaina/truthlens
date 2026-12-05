"""
Run the whole offline pipeline in order:
EDA -> preprocess -> train -> evaluate -> diagram -> tests -> report

Run:  python -m src.run_pipeline
"""
import subprocess
import sys

STEPS = ["src.eda", "src.preprocess", "src.train", "src.evaluate",
         "src.make_pipeline_diagram", "src.run_tests", "src.build_report"]


def main():
    for step in STEPS:
        print(f"\n{'=' * 70}\n>>> python -m {step}\n{'=' * 70}")
        code = subprocess.call([sys.executable, "-m", step])
        if code != 0 and step != "src.run_tests":     # tests may fail; keep going so evidence is saved
            raise SystemExit(f"Step {step} failed (exit {code}). Fix it and re-run.")
    print("\nPipeline finished. Next: streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
