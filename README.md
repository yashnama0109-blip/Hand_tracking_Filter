# Cyberpunk Holographic Vision Panel & Hand Tracker

An interactive, real-time computer vision application that turns your webcam stream into a futuristic cyberpunk HUD vision terminal. Using **MediaPipe Tasks API** and **OpenCV**, it tracks up to 4 hands to define visual filter regions, integrates real-time microphone levels for audio-reactive UI elements, supports AI silhouette segmentation, and features hoverable touch-screen buttons and dials.

---

## 🌟 Key Features

*   **⚡ GPU-Accelerated ML Tracking:** Runs hand pose landmarking and segmentation on the GPU (via `Delegate.GPU`) for maximum frame rates, with a seamless fallback to CPU if drivers are unsupported.
*   **👥 Multi-User Tracking (Dual-Quads):** Tracks up to **4 hands** concurrently, grouping them into left/right pairs to render independent filter bounding quads for two separate users at the same time.
*   **👤 AI Silhouette Masking:** Integrates Google's `selfie_segmenter` model. When enabled, visual filters are applied **strictly to your body/face silhouette** inside the hand quad boundaries, leaving the background behind you normal.
*   **🎵 Audio-Reactive UI Elements:** Connects to your default PC microphone in the background. The neon cyan quad borders and sweeping horizontal scanlines **pulse and swell in thickness** in sync with your voice or background music.
*   **🎛️ Holographic Touch Dashboard:**
    *   **Circular Parameter Dial:** Hover your index finger over the knob in the top-right and rotate it to scale webcam gain/brightness from `50%` to `200%` in real-time.
    *   **AI Mask Toggle:** Hover over the button for 0.7 seconds (visualized by a green loading bar) to toggle body segmentation.
    *   **Reshuffle Playlist:** Hover over the button to reshuffle the randomized filter playlist.
*   **🎭 30-Filter Suite:** Includes 30 unique, high-performance visual effects (like Thermal Heatmaps, Night Vision, Chromatic Aberration, Halftones, and Edge Detectors) in a randomized, non-repeating cycle.
*   **🎬 Cinematic Transitions:** Smooth **0.4s linear alpha cross-fade** transitions blend visual effects seamlessly when filters are changed.
*   **⏱️ Gesture Validation Queue:** Static gestures must be held for **3 consecutive frames** before triggering to prevent coordinate jumps and accidental activations.

---

## 🎮 Hands-Free Gesture Commands

| Gesture | Action | Description |
| :--- | :--- | :--- |
| **👍 Thumbs Up** | **Play / Pause** | Toggles the 2.5-second automatic filter cycle timer. |
| **✊ Fist** | **Hide Filters** | Temporarily hides the visual filters and shows the clean camera feed. |
| **👋 Swipe (Wave)** | **Next Filter** | Wave your hand horizontally to manually cycle to the next filter. |
| **✌️ Peace Sign** | **Capture Snapshot** | Saves a clean PNG snapshot of the filtered area (excluding HUD text) with a screen flash effect. |

---

## 📁 File Structure

```text
HandTrackingFilterCpp/
├── hand_tracker_filters.py  # Main Python application (MediaPipe + OpenCV)
├── run.ps1                  # Interactive PowerShell script launcher
├── README.md                # Project documentation
├── .gitignore               # Excludes builds, ML models, and snapshots
├── CMakeLists.txt           # C++ mock engine compilation configuration
├── include/                 # C++ headers for mock client
└── src/                     # C++ source code for mock client
```

---

## 🛠️ How to Setup & Run

The repository contains an interactive PowerShell launcher script (`run.ps1`) that automatically checks for Python, installs necessary library dependencies (`mediapipe`, `opencv-python`, `sounddevice`), and runs the correct script.

### 1. Launch the Application
Open a PowerShell terminal, navigate to the folder, and run:
```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

### 2. Choose Your Runtime Mode
The launcher will prompt you:
*   Select **`1`** to run the Python Hand Tracker (Real webcam hand tracking, GPU models, AI Masking, and HUD controls).
*   Select **`2`** to compile and run the native C++ mock client (Mouse-drag landmarks bounding box).

---

## 🎨 30 Visual Filters Suite

1. **Gaussian Blur** (Depth of Field)
2. **Grayscale** (Monochrome blend)
3. **Canny Edge Detection** (Matrix-style wireframe)
4. **Invert Colors** (Negative mapping)
5. **Sepia Tone** (Vintage photographic tint)
6. **HSV Color Space** (Raw Hue/Sat/Val)
7. **Dilation** (Spread bright pixels)
8. **Erosion** (Shrink bright pixels)
9. **Laplacian Filter** (High-frequency details)
10. **Sobel Edge Detection** (Directional edge gradients)
11. **Median Blur** (Noise reduction painting)
12. **Bilateral Filter** (Edge-preserving smooth)
13. **Binary Threshold** (Stark black and white)
14. **Adaptive Threshold** (Lighting-robust text mapping)
15. **Pixelate (Mosaic)** (Low-resolution pixel grids)
16. **Cartoon Shader** (Bilateral filtering + adaptive black inks)
17. **Pencil Sketch** (Stipple and divide line-drawing)
18. **Posterize** (Reduced color palettes)
19. **Emboss** (3D relief carvings)
20. **Sun-kissed Warmth** (Amber and red channel gain)
21. **Night Vision** (Green amplification + animated static scanlines)
22. **Thermal Vision** (Jet colormap infrared heatmap)
23. **Glitch / RGB Split** (Chromatic aberration red/blue offset)
24. **Mirror Reflection** (Left-to-right axis mirroring)
25. **Vignette** (Radial Gaussian shading)
26. **X-Ray** (High-contrast monochrome inversion)
27. **Rainbow Hue** (HSV color cycle over time)
28. **Solarize** (Threshold-based pixel value inversion)
29. **Comic Halftone** (Simulated print page halftone dots)
30. **High-Contrast Noir** (Deep shadow film noir monochrome)
