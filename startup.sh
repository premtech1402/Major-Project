#!/bin/bash

# Structural Crack Detection - Startup Script (Linux/Mac)
# This script sets up the environment and starts the backend API

echo ""
echo "🏗️  Structural Crack Detection System - Startup"
echo "============================================================"
echo ""

# Check Python installation
echo "Checking Python installation..."
python3 --version > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "✗ Python not found. Please install Python 3.8+"
    exit 1
fi

echo "✓ Python found"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
    echo ""
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt -q
echo "✓ Dependencies installed"
echo ""

# Check if model exists
echo "Checking for model file..."
if [ ! -f "model/resunet.h5" ]; then
    echo "⚠️  Model not found. Building ResU-Net model..."
    python model/resunet_builder.py
    echo "✓ Model built successfully"
    echo ""
else
    echo "✓ Model found"
    echo ""
fi

# Display configuration
echo "Starting backend API..."
echo ""
echo "============================================================"
echo "CONFIGURATION:"
echo "============================================================"
echo "API URL:       http://localhost:8000"
echo "API Docs:      http://localhost:8000/docs"
echo "Frontend:      Open frontend/index.html in browser"
echo ""
echo "Press Ctrl+C to stop"
echo "============================================================"
echo ""

# Start API
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
