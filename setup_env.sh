#!/bin/bash
echo "Setting up Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
echo "Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt
echo "Environment setup complete."
