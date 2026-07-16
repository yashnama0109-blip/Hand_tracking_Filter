# PowerShell Launcher script for building and running C++ or Python versions

# Ensure the script runs within its own directory to avoid path mismatch errors
Set-Location $PSScriptRoot

$vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
$vcpkg = "C:\vcpkg\scripts\buildsystems\vcpkg.cmake"
$exePath = ".\build\Release\HandTrackingFilter.exe"
$pythonScript = ".\hand_tracker_filters.py"

Clear-Host
Write-Host "=========================================================" -ForegroundColor Cyan
Write-Host "   Hand Tracking & Image Processing Launcher             " -ForegroundColor Cyan
Write-Host "=========================================================" -ForegroundColor Cyan
Write-Host "Which version of the project do you want to launch?" -ForegroundColor Gray
Write-Host ""
Write-Host "  [1] Real Hand Tracking (Python + MediaPipe)" -ForegroundColor Green
Write-Host "      - Tracks your physical hand (thumb & index finger) via webcam."
Write-Host "      - Performs real-time resizing and overlay filter translation."
Write-Host "      - Requires Python runtime environment."
Write-Host ""
Write-Host "  [2] Mock Tracking (C++ + OpenCV)" -ForegroundColor Yellow
Write-Host "      - Simulates fingertip landmarks using mouse clicks/drags."
Write-Host "      - Bypasses Bazel build requirements for local execution."
Write-Host "      - Runs native compiled C++ code."
Write-Host "=========================================================" -ForegroundColor Cyan

$choice = Read-Host "Select an option [1 or 2]"

if ($choice -eq "1") {
    Write-Host ""
    Write-Host "[Launcher] Initializing Real Hand Tracking (Python)..." -ForegroundColor Green
    
    # Check if Python is installed in PATH
    $pyCheck = Get-Command "python" -ErrorAction SilentlyContinue
    if (!$pyCheck) {
        Write-Host "[Launcher] Error: Python was not found in your system PATH!" -ForegroundColor Red
        Write-Host "Please install Python (version 3.8+) from python.org or the Microsoft Store." -ForegroundColor Yellow
        exit
    }
    
    # Check if mediapipe and opencv-python are installed, offer auto-install if missing
    Write-Host "[Launcher] Verifying Python library dependencies..." -ForegroundColor Yellow
    python -c "from mediapipe.tasks.python import vision; import cv2" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[Launcher] Warning: Required packages 'mediapipe' or 'opencv-python' are not installed." -ForegroundColor Yellow
        $installChoice = Read-Host "Would you like this launcher to install them via pip now? (y/n)"
        if ($installChoice.ToLower() -eq "y" -or $installChoice.ToLower() -eq "yes") {
            Write-Host "[Launcher] Installing packages... This may take a minute." -ForegroundColor Yellow
            python -m pip install --upgrade pip
            python -m pip install opencv-python mediapipe
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[Launcher] Error: Dependency installation failed! Please install them manually using:" -ForegroundColor Red
                Write-Host "    pip install opencv-python mediapipe" -ForegroundColor White
                exit
            }
        } else {
            Write-Host "[Launcher] Cancelled. Please run: pip install opencv-python mediapipe" -ForegroundColor Red
            exit
        }
    }
    
    Write-Host "[Launcher] Launching hand tracking script..." -ForegroundColor Green
    python $pythonScript
}
else {
    Write-Host ""
    Write-Host "[Launcher] Initializing Mock Tracking (C++)..." -ForegroundColor Yellow
    
    # 1. Configure CMake if build files don't exist
    if (!(Test-Path "build")) {
        Write-Host "[Launcher] Configuring project with CMake and vcpkg..." -ForegroundColor Yellow
        cmd.exe /c "call `"$vcvars`" && cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=`"$vcpkg`" -DVCPKG_TARGET_TRIPLET=x64-windows"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[Launcher] Error: CMake configuration failed!" -ForegroundColor Red
            exit $LASTEXITCODE
        }
    }

    # 2. Build the C++ executable
    Write-Host "[Launcher] Compiling C++ code..." -ForegroundColor Yellow
    cmd.exe /c "call `"$vcvars`" && cmake --build build --config Release"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[Launcher] Error: C++ Compilation failed!" -ForegroundColor Red
        exit $LASTEXITCODE
    }

    # 3. Launch the C++ application
    if (Test-Path $exePath) {
        Write-Host "[Launcher] Launching C++ application..." -ForegroundColor Green
        Write-Host "---------------------------------------------------------" -ForegroundColor Gray
        & $exePath
    } else {
        Write-Host "[Launcher] Error: Compiled executable not found at $exePath!" -ForegroundColor Red
    }
}
