#!/bin/bash
# One command to run Connoisseur Companion on your Mac with a free local LLM.
# Usage:  bash run_local.sh
set -e
cd "$(dirname "$0")"
MODEL="${OLLAMA_MODEL:-qwen2.5:7b}"

echo "== 1/5 Finding Python 3.10+"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10 or newer. Install it with:  brew install python@3.12"; exit 1
fi
echo "   using $($PY --version)"

echo "== 2/5 Setting up the virtual environment (first run takes a few minutes)"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "== 3/5 Checking Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Get it from https://ollama.com/download or run:  brew install ollama"; exit 1
fi
if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "   starting the Ollama server in the background"
  (ollama serve >/tmp/ollama.log 2>&1 &)
  sleep 4
fi
if ! ollama list | grep -q "^${MODEL}"; then
  echo "   downloading $MODEL (one time, a few GB)"
  ollama pull "$MODEL"
fi

echo "== 4/5 Testing the MCP server"
cd src/mcp_server
python test_client.py | head -8

echo "== 5/5 Starting the app: open http://127.0.0.1:7860"
LLM_PROVIDER=ollama OLLAMA_MODEL="$MODEL" python app.py
