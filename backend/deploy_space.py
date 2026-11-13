"""Uploads the AI server to a free Hugging Face Space (Docker).

One time:   .\\.venv\\Scripts\\python -m pip install huggingface_hub
            .\\.venv\\Scripts\\hf auth login          (paste a token with "write" access)
Then:       .\\.venv\\Scripts\\python deploy_space.py YOUR_HF_USERNAME/pneumofusion-api

Run make_demo_bundle.py first. Re-run this script any time to update the Space.
"""
import sys

from huggingface_hub import HfApi

import config as C

README = """---
title: PneumoFusion AI API
emoji: 🫁
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

AI server for the PneumoFusion AI website (research prototype, not for clinical use).
Endpoints: `/api/health`, `/api/samples`, `/api/predict/sample`, `/api/predict/upload`.
"""


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python deploy_space.py YOUR_HF_USERNAME/SPACE_NAME")
    repo = sys.argv[1]
    if not (C.ROOT / "demo" / "demo_bundle.npz").exists():
        sys.exit("Run make_demo_bundle.py first.")
    api = HfApi()
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=repo, repo_type="space")
    api.upload_folder(
        folder_path=str(C.ROOT), repo_id=repo, repo_type="space",
        allow_patterns=["Dockerfile", "requirements.txt", "config.py", "pipeline/*.py", "api/*.py",
                        "models/fold_*.joblib", "demo/*"],
        commit_message="Deploy PneumoFusion AI API",
    )
    user, name = repo.split("/")
    print(f"\nUploaded. Build progress: https://huggingface.co/spaces/{repo}")
    print(f"API URL for the website (VITE_API_URL): https://{user.lower()}-{name.lower().replace('_', '-')}.hf.space")


if __name__ == "__main__":
    main()
