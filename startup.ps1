# Structural Crack Detection - Startup Script
# This script sets up the environment and starts the backend API

Write-Host "`n" -ForegroundColor Green
Write-Host "🏗️  Structural Crack Detection System - Startup" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "`n"

# Check Python installation
Write-Host "Checking Python installation..." -ForegroundColor Yellow
python --version 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Python not found. Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Python found`n" -ForegroundColor Green

# Check if virtual environment exists
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
    Write-Host "✓ Virtual environment created`n" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"
Write-Host "✓ Virtual environment activated`n" -ForegroundColor Green

# Install dependencies
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt -q
Write-Host "✓ Dependencies installed`n" -ForegroundColor Green

# Check if model exists
Write-Host "Checking for model file..." -ForegroundColor Yellow
if (-not (Test-Path "model\resunet.h5")) {
    Write-Host "⚠️  Model not found. Building ResU-Net model..." -ForegroundColor Yellow
    python model/resunet_builder.py
    Write-Host "✓ Model built successfully`n" -ForegroundColor Green
} else {
    Write-Host "✓ Model found`n" -ForegroundColor Green
}

# Display configuration
Write-Host "Starting backend API..." -ForegroundColor Yellow
Write-Host "`n"
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "CONFIGURATION:" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "API URL:       http://localhost:8000" -ForegroundColor Green
Write-Host "API Docs:      http://localhost:8000/docs" -ForegroundColor Green
Write-Host "Frontend:      Open frontend/index.html in browser" -ForegroundColor Green
Write-Host "`nPress Ctrl+C to stop" -ForegroundColor Yellow
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "`n"

# Start API
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
