"""Deploy the FastAPI web app to a Hugging Face Docker Space.

Uploads only what the Space needs to run server.py: the app code, the fitted
bundle, the front end and the one results table /api/results reads. The
training code, the raw dataset and the rest of results/ stay local.

    pip install huggingface_hub
    python deploy_space.py --repo your-username/term-deposit-predictor

The token is read from, in order: --token, the HF_TOKEN environment variable,
or the cached login from `hf auth login`. Add --private for a private Space,
and --dry-run to list the files without uploading anything.

The companion script deploy_to_huggingface.py deploys the older Gradio app in
app/ to a separate Gradio Space; the two do not interfere.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Exactly what the Docker image needs, and nothing more. Keep this list in
# step with the COPY lines in the Dockerfile.
REQUIRED = [
    "README.md",            # carries the Space configuration header
    "Dockerfile",
    "requirements.txt",
    "server.py",
    "model_utils.py",
    "artifacts/bundle.joblib",
    "app/features_runtime.py",
    "app/id3_runtime.py",
    "frontend/index.html",
    "frontend/styles.css",
    "frontend/app.js",
    "frontend/assets/favicon.svg",
    "results/final/final_results_all_scenarios.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Deploy the FastAPI app to a Hugging Face Docker Space")
    parser.add_argument("--repo", required=True,
                        help="Space id, e.g. your-username/term-deposit-predictor")
    parser.add_argument("--token", default=None,
                        help="HF access token with write permission "
                             "(else HF_TOKEN, else the cached login)")
    parser.add_argument("--private", action="store_true",
                        help="Create the Space as private")
    parser.add_argument("--dry-run", action="store_true",
                        help="List the files that would be uploaded, then stop")
    return parser.parse_args()


def collect_files():
    """Return the files to upload, or exit naming what is missing."""
    found, missing = [], []
    for name in REQUIRED:
        path = PROJECT_DIR / name
        if path.is_file():
            found.append((name, path.stat().st_size))
        else:
            missing.append(name)

    if missing:
        print("Cannot deploy: these files are missing.", file=sys.stderr)
        for name in missing:
            print("  -", name, file=sys.stderr)
        if "artifacts/bundle.joblib" in missing:
            print("\nRun `python build_bundle.py` first to create the bundle.",
                  file=sys.stderr)
        sys.exit(1)
    return found


def check_readme():
    """The Space card must say docker, or the Space will not build."""
    text = (PROJECT_DIR / "README.md").read_text(encoding="utf-8")
    if not text.lstrip().startswith("---"):
        sys.exit("README.md has no YAML header; the Space needs one.")
    header = text.split("---", 2)[1]
    for line in ("sdk: docker", "app_port: 7860"):
        if line not in header:
            sys.exit(f"README.md's Space header is missing `{line}`.")


def main():
    args = parse_args()
    check_readme()
    files = collect_files()

    total = sum(size for _, size in files)
    print(f"Files to upload ({len(files)}, {total / 1024:.0f} KB):")
    for name, size in files:
        print(f"  {size:>9,}  {name}")

    if args.dry_run:
        print("\nDry run: nothing was uploaded.")
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("huggingface_hub is not installed. Run: pip install huggingface_hub")

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    try:
        who = api.whoami()
    except Exception:
        sys.exit("Not signed in. Pass --token, set HF_TOKEN, or run `hf auth login`.")
    print(f"\nSigned in as: {who.get('name', '?')}")

    print(f"Creating or reusing Space: {args.repo}")
    api.create_repo(repo_id=args.repo, repo_type="space", space_sdk="docker",
                    private=args.private, exist_ok=True)

    print("Uploading...")
    api.upload_folder(
        repo_id=args.repo,
        repo_type="space",
        folder_path=str(PROJECT_DIR),
        allow_patterns=[name for name, _ in files],
        commit_message="Deploy the FastAPI term deposit predictor",
    )

    url = f"https://huggingface.co/spaces/{args.repo}"
    print(f"\nDone. The Space is building at:\n  {url}")
    print("The first build takes a few minutes while it installs scikit-learn.")
    print(f"Build logs: {url}?logs=build")


if __name__ == "__main__":
    main()
