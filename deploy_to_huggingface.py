"""Deploy the app/ folder to a Hugging Face Space.

Uploads only what the Space needs: app.py, the two runtime modules, the verified
artifacts, the figures and the sample CSV. The training code, the raw dataset and
the results folder stay local.

    pip install huggingface_hub
    huggingface-cli login                 # or set the HF_TOKEN env variable
    python deploy_to_huggingface.py --repo your-username/bank-term-deposit

Add --private to create a private Space, and --dry-run to list the files that
would be uploaded without uploading anything.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parent
APP_DIR = PROJECT_DIR / "app"

# Exactly what the Space needs, nothing more.
REQUIRED = [
    "README.md",            # carries the Space configuration header
    "app.py",
    "requirements.txt",
    "theme.py",             # palette, stylesheet and fonts
    "features_runtime.py",
    "id3_runtime.py",
    "artifacts/feature_params.json",
    "artifacts/metrics.json",
    "artifacts/models.joblib",
    "artifacts/id3_tree.json",
]
OPTIONAL_GLOBS = ["assets/*.png", "sample_customers.csv"]


def parse_args():
    parser = argparse.ArgumentParser(description="Deploy the app to a HF Space")
    parser.add_argument("--repo", required=True,
                        help="Space id, e.g. your-username/bank-term-deposit")
    parser.add_argument("--private", action="store_true",
                        help="Create the Space as private")
    parser.add_argument("--dry-run", action="store_true",
                        help="List the files that would be uploaded, then stop")
    parser.add_argument("--token", default=None,
                        help="HF token (defaults to a cached login or HF_TOKEN)")
    return parser.parse_args()


def collect_files():
    files, missing = [], []
    for name in REQUIRED:
        path = APP_DIR / name
        (files if path.is_file() else missing).append(path if path.is_file() else name)
    for pattern in OPTIONAL_GLOBS:
        files.extend(sorted(p for p in APP_DIR.glob(pattern) if p.is_file()))
    return files, missing


def main():
    args = parse_args()
    files, missing = collect_files()

    if missing:
        print("Cannot deploy. These required files are missing:")
        for name in missing:
            print(f"  - app/{name}")
        print("\nBuild the artifacts first:")
        print("  python build_app_artifacts.py")
        raise SystemExit(1)

    total = sum(path.stat().st_size for path in files)
    print(f"Files to upload ({len(files)}, {total / 1e6:.2f} MB total):")
    for path in files:
        print(f"  {path.relative_to(APP_DIR).as_posix():<42} "
              f"{path.stat().st_size / 1e3:>9,.1f} KB")

    if args.dry_run:
        print("\n--dry-run given: nothing was uploaded.")
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("\nhuggingface_hub is not installed. Run:  pip install huggingface_hub")
        raise SystemExit(1)

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    try:
        whoami = api.whoami()
    except Exception as error:                      # noqa: BLE001
        print(f"\nNot authenticated with Hugging Face: {error}")
        print("Run 'huggingface-cli login', or pass --token, or set HF_TOKEN.")
        raise SystemExit(1)
    print(f"\nAuthenticated as: {whoami.get('name', '?')}")

    print(f"Creating or reusing Space: {args.repo}")
    api.create_repo(repo_id=args.repo, repo_type="space", space_sdk="gradio",
                    private=args.private, exist_ok=True)

    print("Uploading...")
    api.upload_folder(
        folder_path=str(APP_DIR),
        repo_id=args.repo,
        repo_type="space",
        allow_patterns=REQUIRED + OPTIONAL_GLOBS,
        ignore_patterns=["__pycache__/*", "scored_customers.csv", ".gitignore"],
        commit_message="Deploy bank term deposit predictor",
    )
    print(f"\nDone. The Space will build in a few minutes:")
    print(f"  https://huggingface.co/spaces/{args.repo}")
    print("If the build fails, open the Space's 'Logs' tab — it is almost always "
          "a version mismatch in requirements.txt.")


if __name__ == "__main__":
    main()
