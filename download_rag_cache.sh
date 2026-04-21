#!/usr/bin/env bash
# download_rag_cache.sh — Download .rag_cache/ from Hugging Face Hub
#
# Usage:
#   chmod +x download_rag_cache.sh
#   ./download_rag_cache.sh
#
# Prerequisites:
#   pip install huggingface_hub
#   huggingface-cli login   (run once, stores your token)
#
# Set HF_REPO below to your dataset repo, e.g. "your-username/houdini-rag-index"

set -e

HF_REPO="wdgl/houdini-rag-index"

echo "Downloading hf://datasets/$HF_REPO → .rag_cache/ ..."

# Remove existing cache to avoid stale files
rm -rf .rag_cache

uv run hf download "$HF_REPO" --repo-type dataset --local-dir .rag_cache/

echo "Done. Index saved to .rag_cache/"
