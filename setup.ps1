
#Environment Setup

Write-Host "Setting up..." -ForegroundColor Cyan

# Check Python installation
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python is not installed or not in PATH." -ForegroundColor Red
    exit 1
}

# Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
} else {
    Write-Host "Virtual environment already exists."
}

# Activate virtual environment
Write-Host "Activating virtual environment..."
& ".\.venv\Scripts\Activate.ps1"

# Upgrade pip
Write-Host "Upgrading pip..."
python -m pip install --upgrade pip

# Install dependencies
Write-Host "Installing dependencies..."
python -m pip install torch torchvision
python -m pip install opencv-python numpy pandas matplotlib ultralytics

# Verify installation
Write-Host "`nVerifying installations..." -ForegroundColor Cyan

python -c "import torch, cv2, numpy, pandas, matplotlib, ultralytics; print('All packages installed successfully!'); print('PyTorch:', torch.__version__); print('OpenCV:', cv2.__version__); print('CUDA available:', torch.cuda.is_available())"

if ($LASTEXITCODE -ne 0) {
    Write-Host "Some packages failed to install. Check the errors above." -ForegroundColor Red
    exit 1
}

Write-Host "`nSetup complete!" -ForegroundColor Green
