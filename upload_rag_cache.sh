#!/usr/bin/env bash
# upload_rag_cache.sh — Upload .rag_cache/ to Hugging Face Hub
#
# Usage:
#   chmod +x upload_rag_cache.sh
#   ./upload_rag_cache.sh
#
# Prerequisites:
#   pip install huggingface_hub
#   huggingface-cli login   (run once, stores your token)
#
# Set HF_REPO below to your dataset repo, e.g. "your-username/houdini-rag-index"

set -e

HF_REPO="wdgl/houdini-rag-index"
LOCAL_DIR=".rag_cache"

if [ ! -d "$LOCAL_DIR" ]; then
  echo "ERROR: $LOCAL_DIR does not exist. Build the index first (uv run main.py)."
  exit 1
fi

echo "Uploading $LOCAL_DIR → hf://datasets/$HF_REPO ..."
uv run hf upload-large-folder "$HF_REPO" "$LOCAL_DIR" --repo-type dataset

echo "Done. Index available at: https://huggingface.co/datasets/$HF_REPO"
