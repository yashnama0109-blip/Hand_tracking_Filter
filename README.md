# Real-Time Hand Tracking & Image Processing in C++

This project implements a real-time C++ application that captures video from a webcam, tracks two simulated hand landmarks (thumb and index finger) to calculate a Region of Interest (ROI), applies a randomized image processing filter to the cropped ROI, and blends it back into the main video stream.

The project is built natively on Windows using **Visual Studio 18 (MSVC)**, **CMake**, and **OpenCV** (managed via **vcpkg**).

---

## Project Architecture

The codebase is organized using clean object-oriented principles:

1. **`CameraStream` Class (`include/CameraStream.hpp` & `src/CameraStream.cpp`)**
   - Encapsulates webcam video capture.
   - Handles opening the camera, grabbing frames in the main loop, and releasing camera hardware resources safely in the destructor.

2. **`GestureDetector` Class (`include/GestureDetector.hpp` & `src/GestureDetector.cpp`)**
   - Handles hand tracking coordinates.
   - Runs in **Mock Mode** using the pre-processor toggle `#define USE_MOCK_TRACKING` to bypass complex external dependencies like Bazel or WSL-based MediaPipe.
   - Provides mouse-controlled coordinate dragging: click and drag inside the window to move simulated thumb/index finger landmarks and dynamically adjust the ROI bounding box.
   - Extends interface paths for the official MediaPipe C++ Tasks API.

3. **`FilterManager` Class (`include/FilterManager.hpp` & `src/FilterManager.cpp`)**
   - Implements image processing functions.
   - Crops the ROI using the bounding box from the GestureDetector.
   - Randomly selects and applies one of four visual filters:
     - **Gaussian Blur** (`cv::GaussianBlur`)
     - **Grayscale** (`cv::cvtColor` to Gray)
     - **Canny Edge Detection** (`cv::Canny` and converted back to BGR)
     - **Invert Colors** (`cv::bitwise_not`)
   - Blends the filtered ROI back into the original video frame.

---

## File Structure

```text
HandTrackingFilterCpp/
├── CMakeLists.txt         # CMake build configuration
├── README.md              # Project documentation
├── include/
│   ├── CameraStream.hpp   # Camera stream definitions
│   ├── GestureDetector.hpp # Gesture detector definitions
│   └── FilterManager.hpp  # Filter manager definitions
└── src/
    ├── CameraStream.cpp   # Camera stream implementation
    ├── GestureDetector.cpp # Gesture detector implementation
    ├── FilterManager.cpp  # Filter manager implementation
    └── main.cpp           # App entry point and execution loop
```

---

## How to Build & Run

Since **OpenCV 4.12** is already installed on your PC via `vcpkg` at `C:\vcpkg`, you can configure and compile the project using standard CMake and Visual Studio build tools.

### 1. Open Visual Studio Developer Command Prompt
In a terminal, run the MSVC developer environment initialization script to load CMake and compile tools into your shell path:
```powershell
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
```

### 2. Configure the Project
Run CMake and point it to the `vcpkg.cmake` toolchain file so it automatically locates OpenCV:
```powershell
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE="C:/vcpkg/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
```

### 3. Build the Project
Build the executable in Release mode:
```powershell
cmake --build build --config Release
```

### 4. Run the Application
Start the compiled executable:
```powershell
.\build\Release\HandTrackingFilter.exe
```

---

## Interactive Controls

- **Mouse Drag (Mock Hand Tracking):** Click and drag anywhere in the window to relocate the bounding box. This simulates moving your fingers closer or farther apart.
- **Keypress `F`:** Trigger a new randomized visual filter applied to the ROI.
- **Keypress `ESC` or `Q`:** Safely exit the application, closing the webcam feed and destroying window resources.
