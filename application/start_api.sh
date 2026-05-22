#!/bin/bash
# start_api.sh — Start the CardiacSeg Python FastAPI server
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$SCRIPT_DIR/ml"

echo "=============================================="
echo "CardiacSeg AI — Python API"
echo "=============================================="

# Check Python
if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Please install Python 3.9+"
  exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python: $PYTHON_VERSION"

# Check virtual environment
VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
  echo ""
  echo "Creating virtual environment..."
  python3 -m venv "$VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# Install dependencies
if [ ! -f "$VENV_DIR/.deps_installed" ]; then
  echo ""
  echo "Installing Python dependencies (this may take a few minutes)..."
  pip install --upgrade pip --quiet
  pip install -r "$ML_DIR/requirements.txt" --quiet
  touch "$VENV_DIR/.deps_installed"
  echo "Dependencies installed."
fi

echo ""
echo "Starting FastAPI server on http://localhost:8000"
echo "API docs at http://localhost:8000/docs"
echo "Press Ctrl+C to stop"
echo ""

# Start API
cd "$ML_DIR"
python3 -m uvicorn inference.api:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload \
  --reload-dir . \
  --log-level info
