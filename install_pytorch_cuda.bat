@echo off
REM PyTorch Installation Script for Windows with CUDA Support
REM For Python 3.11

echo ========================================
echo PyTorch CUDA Installation
echo ========================================
echo.

echo Detecting CUDA version...
echo.

REM Check if nvidia-smi is available
where nvidia-smi >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo WARNING: nvidia-smi not found. Make sure NVIDIA drivers are installed.
    echo.
)

echo Please select your CUDA version:
echo 1. CUDA 11.8 (Recommended for most systems)
echo 2. CUDA 12.1 (For newer GPUs)
echo 3. CPU Only (No CUDA)
echo.

set /p choice="Enter choice (1, 2, or 3): "

if "%choice%"=="1" (
    echo.
    echo Installing PyTorch with CUDA 11.8...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
) else if "%choice%"=="2" (
    echo.
    echo Installing PyTorch with CUDA 12.1...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
) else if "%choice%"=="3" (
    echo.
    echo Installing PyTorch CPU version...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
) else (
    echo Invalid choice. Exiting.
    exit /b 1
)

echo.
echo ========================================
echo Verifying PyTorch installation...
echo ========================================
echo.

python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'Number of GPUs: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')"

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo PyTorch installed successfully!
    echo ========================================
) else (
    echo.
    echo ERROR: PyTorch installation verification failed.
    echo Please check the error messages above.
)

echo.
pause

