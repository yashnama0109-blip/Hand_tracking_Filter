import cv2
import numpy as np
import sys
import os
import urllib.request
import time
import random

# Check and import MediaPipe Tasks API
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError:
    print("Error: MediaPipe is not installed.")
    print("Please install it using: pip install mediapipe opencv-python")
    sys.exit(-1)

# Global audio volume variable
audio_volume = 0.0

# Audio callback to capture real-time microphone levels
def audio_callback(indata, frames, time_info, status):
    global audio_volume
    if indata.size > 0:
        rms = np.sqrt(np.mean(indata**2))
        audio_volume = 0.7 * audio_volume + 0.3 * rms

# Define the 30 Filters List
FILTERS = [
    "Gaussian Blur",
    "Grayscale",
    "Canny Edge Detection",
    "Invert Colors",
    "Sepia Tone",
    "HSV Color Space",
    "Dilation",
    "Erosion",
    "Laplacian Filter",
    "Sobel Edge Detection",
    "Median Blur",
    "Bilateral Filter",
    "Binary Threshold",
    "Adaptive Threshold",
    "Pixelate (Mosaic)",
    "Cartoon Shader",
    "Pencil Sketch",
    "Posterize",
    "Emboss",
    "Sun-kissed Warmth",
    "Night Vision",
    "Thermal Vision",
    "Glitch / RGB Split",
    "Mirror Reflection",
    "Vignette",
    "X-Ray",
    "Rainbow Hue",
    "Solarize",
    "Comic Halftone",
    "High-Contrast Noir"
]

# Random playlist state to ensure non-repeating filters in each cycle
shuffled_indices = list(range(len(FILTERS)))
random.shuffle(shuffled_indices)
playlist_idx = 0

# Cross-fade transition variables
prev_filter_name = None
transition_start_time = 0
in_transition = False
transition_duration = 0.4  # seconds

def get_active_filter_name():
    return FILTERS[shuffled_indices[playlist_idx]]

def cycle_filter():
    global playlist_idx, shuffled_indices, prev_filter_name, transition_start_time, in_transition
    prev_filter_name = get_active_filter_name()
    
    playlist_idx = (playlist_idx + 1) % len(FILTERS)
    # Reshuffle at the end of each cycle so the next cycle is random but still non-repeating
    if playlist_idx == 0:
        random.shuffle(shuffled_indices)
        
    transition_start_time = time.time()
    in_transition = True

def is_finger_extended(hand, tip_idx, mcp_idx):
    # In MediaPipe, Y decreases as you go UP. So tip.y < mcp.y means extended.
    return hand[tip_idx].y < hand[mcp_idx].y

def detect_hand_gesture(hand):
    # Check extension status of the 4 fingers
    index_ext = is_finger_extended(hand, 8, 5)
    middle_ext = is_finger_extended(hand, 12, 9)
    ring_ext = is_finger_extended(hand, 16, 13)
    pinky_ext = is_finger_extended(hand, 20, 17)
    
    # Check if thumb is extended (IP knuckle below tip)
    thumb_ext = hand[4].y < hand[2].y
    
    # 1. Fist: all 5 fingers folded
    if not index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
        return "fist"
        
    # 2. Peace Sign: index and middle extended, ring and pinky folded
    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return "peace"
        
    # 3. Thumbs Up: thumb extended up, other 4 fingers folded
    if thumb_ext and not index_ext and not middle_ext and not ring_ext and not pinky_ext:
        if hand[4].y < hand[3].y < hand[2].y:
            return "thumbs_up"
            
    return "none"

def apply_filter(roi, filter_name, k):
    h, w = roi.shape[:2]
    if h <= 0 or w <= 0:
        return roi

    if filter_name == "Gaussian Blur":
        # Map k to kernel size from 1 to 81 (must be odd)
        ksize = int(k * 40) * 2 + 1
        return cv2.GaussianBlur(roi, (ksize, ksize), 0)

    elif filter_name == "Grayscale":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(roi, 1.0 - k, gray_bgr, k, 0)

    elif filter_name == "Canny Edge Detection":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        thresh1 = int(k * 150) + 10
        thresh2 = thresh1 * 2
        edges = cv2.Canny(gray, thresh1, thresh2)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif filter_name == "Invert Colors":
        inv = cv2.bitwise_not(roi)
        return cv2.addWeighted(roi, 1.0 - k, inv, k, 0)

    elif filter_name == "Sepia Tone":
        sepia_kernel = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])
        sepia = cv2.transform(roi, sepia_kernel)
        return cv2.addWeighted(roi, 1.0 - k, sepia, k, 0)

    elif filter_name == "HSV Color Space":
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return cv2.addWeighted(roi, 1.0 - k, hsv, k, 0)

    elif filter_name == "Dilation":
        ksize = int(k * 10) + 1
        element = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        return cv2.dilate(roi, element)

    elif filter_name == "Erosion":
        ksize = int(k * 10) + 1
        element = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
        return cv2.erode(roi, element)

    elif filter_name == "Laplacian Filter":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        abs_lap = cv2.convertScaleAbs(lap)
        lap_bgr = cv2.cvtColor(abs_lap, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(roi, 1.0 - k, lap_bgr, k, 0)

    elif filter_name == "Sobel Edge Detection":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        abs_x = cv2.convertScaleAbs(grad_x)
        abs_y = cv2.convertScaleAbs(grad_y)
        sobel = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
        sobel_bgr = cv2.cvtColor(sobel, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(roi, 1.0 - k, sobel_bgr, k, 0)

    elif filter_name == "Median Blur":
        ksize = int(k * 20) * 2 + 3
        return cv2.medianBlur(roi, ksize)

    elif filter_name == "Bilateral Filter":
        d = int(k * 20) + 5
        sigma = int(k * 150) + 10
        return cv2.bilateralFilter(roi, d, sigma, sigma)

    elif filter_name == "Binary Threshold":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        thresh_val = int(k * 150) + 50
        _, thresh = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    elif filter_name == "Adaptive Threshold":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        block_size = int(k * 10) * 2 + 5
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, 2)
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    elif filter_name == "Pixelate (Mosaic)":
        pixel_size = int(k * 45) + 3
        w_small = max(1, w // pixel_size)
        h_small = max(1, h // pixel_size)
        temp = cv2.resize(roi, (w_small, h_small), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

    elif filter_name == "Cartoon Shader":
        d = int(k * 10) + 5
        color = cv2.bilateralFilter(roi, d, 75, 75)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(color, edges)

    elif filter_name == "Pencil Sketch":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        blur_size = int(k * 20) * 2 + 11
        blur = cv2.GaussianBlur(inv, (blur_size, blur_size), 0)
        sketch = cv2.divide(gray, cv2.bitwise_not(blur), scale=256.0)
        sketch_bgr = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(roi, 1.0 - k, sketch_bgr, k, 0)

    elif filter_name == "Posterize":
        div = int(k * 112) + 16
        return (roi // div) * div

    elif filter_name == "Emboss":
        kernel = np.array([[-2, -1, 0],
                           [-1,  1, 1],
                           [ 0,  1, 2]])
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        emb = cv2.filter2D(gray, -1, kernel) + 128
        emb_bgr = cv2.cvtColor(emb, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(roi, 1.0 - k, emb_bgr, k, 0)

    elif filter_name == "Sun-kissed Warmth":
        warm_kernel = np.array([
            [1.0 - 0.2 * k, 0.0, 0.0],
            [0.0, 1.0 + 0.2 * k, 0.0],
            [0.0, 0.0, 1.0 + 0.4 * k]
        ])
        return cv2.transform(roi, warm_kernel)

    elif filter_name == "Night Vision":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        green = np.zeros_like(roi)
        green[:, :, 1] = gray
        noise = np.random.randint(-15, 15, (h, w), dtype=np.int16)
        green[:, :, 1] = np.clip(green[:, :, 1].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return green

    elif filter_name == "Thermal Vision":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    elif filter_name == "Glitch / RGB Split":
        shift = int(k * 25) + 3
        glitch = roi.copy()
        glitch[:, shift:, 2] = roi[:, :-shift, 2]
        glitch[:, :-shift, 0] = roi[:, shift:, 0]
        return glitch

    elif filter_name == "Mirror Reflection":
        mirrored = roi.copy()
        mid = w // 2
        left = roi[:, :mid]
        flip_left = cv2.flip(left, 1)
        mirrored[:, mid:mid+flip_left.shape[1]] = flip_left
        return mirrored

    elif filter_name == "Vignette":
        kernel_x = cv2.getGaussianKernel(w, w/2 * (1.6 - k))
        kernel_y = cv2.getGaussianKernel(h, h/2 * (1.6 - k))
        kernel = kernel_y * kernel_x.T
        mask = kernel / kernel.max()
        vignette = roi.copy()
        for c in range(3):
            vignette[:, :, c] = (vignette[:, :, c] * mask).astype(np.uint8)
        return vignette

    elif filter_name == "X-Ray":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        equalized = cv2.equalizeHist(inv)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

    elif filter_name == "Rainbow Hue":
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.int32)
        shift = int(time.time() * 60) % 180
        hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    elif filter_name == "Solarize":
        thresh = int(k * 200) + 20
        solarized = roi.copy()
        solarized[roi > thresh] = 255 - roi[roi > thresh]
        return solarized

    elif filter_name == "Comic Halftone":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        halftone = np.full_like(roi, 255)
        step = int(k * 12) + 6
        for y in range(0, h, step):
            for x in range(0, w, step):
                block = gray[y:y+step, x:x+step]
                val = np.mean(block) if block.size > 0 else 255
                rad = int((1.0 - val/255.0) * (step / 2.0))
                if rad > 0:
                    cv2.circle(halftone, (x + step//2, y + step//2), rad, (0, 0, 0), -1)
        return halftone

    elif filter_name == "High-Contrast Noir":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        _, thresh = cv2.threshold(equalized, 127, 255, cv2.THRESH_BINARY)
        noir = cv2.addWeighted(equalized, 1.0 - k, thresh, k, 0)
        return cv2.cvtColor(noir, cv2.COLOR_GRAY2BGR)

    return roi

def main():
    global in_transition, transition_start_time, audio_volume
    print("=========================================================")
    print("  Python Real-Time Hand Tracking & Image Processing App  ")
    print("=========================================================")
    print("Features Activated:")
    print("  - Resolution : 1920x1080 Full HD & Autoscale HUD elements")
    print("  - Processing : GPU Acceleration (with CPU fallback)")
    print("  - Multi-User : Supports up to 2 people (4 hands) with dual quads")
    print("  - Audio      : Reactive scanlines & neon borders (mic input)")
    print("  - Tuner Dial : Virtual circular dial for real-time brightness adjustment")
    print("  - Touch Panel: Hover to click AI Mask (Selfie Segmenter) & Reshuffle")
    print("  - Gestures   : Thumbs Up (Pause), Fist (Hide), Wave (Cycle), Peace (Snapshot)")
    print("  - Transitions: Smooth 0.4s cross-fade transitions")
    print("=========================================================")

    # 1. Download hand model file if not present
    model_filename = "hand_landmarker.task"
    if not os.path.exists(model_filename):
        print(f"[Python] Downloading '{model_filename}' from Google storage...")
        model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        try:
            urllib.request.urlretrieve(model_url, model_filename)
            print("[Python] Model file downloaded successfully.")
        except Exception as e:
            print(f"[Python] Error downloading model file: {e}")
            sys.exit(-1)

    # 2. Download selfie segmenter model file if not present
    selfie_model_filename = "selfie_segmenter.tflite"
    if not os.path.exists(selfie_model_filename):
        print(f"[Python] Downloading '{selfie_model_filename}' from Google storage...")
        selfie_url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
        try:
            urllib.request.urlretrieve(selfie_url, selfie_model_filename)
            print("[Python] Selfie Segmenter model file downloaded successfully.")
        except Exception as e:
            print(f"[Python] Warning: Could not download selfie model: {e}")

    # 3. Configure HandLandmarker with 4 hands support in VIDEO mode
    # Attempt to initialize on GPU for fast execution
    try:
        base_options = python.BaseOptions(
            model_asset_path=model_filename,
            delegate=python.BaseOptions.Delegate.GPU
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=4,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        detector = vision.HandLandmarker.create_from_options(options)
        print("[Python] Hand Landmarker initialized on GPU.")
    except Exception as e:
        print(f"[Python] Hand Landmarker GPU delegate failed: {e}. Falling back to CPU.")
        base_options = python.BaseOptions(
            model_asset_path=model_filename,
            delegate=python.BaseOptions.Delegate.CPU
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=4,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        detector = vision.HandLandmarker.create_from_options(options)

    # 4. Configure Selfie Segmenter if model is present
    # Attempt to initialize on GPU for fast execution
    segmenter = None
    if os.path.exists(selfie_model_filename):
        try:
            seg_options = vision.ImageSegmenterOptions(
                base_options=python.BaseOptions(
                    model_asset_path=selfie_model_filename,
                    delegate=python.BaseOptions.Delegate.GPU
                ),
                running_mode=vision.RunningMode.VIDEO,
                output_category_mask=True
            )
            segmenter = vision.ImageSegmenter.create_from_options(seg_options)
            print("[Python] Selfie Segmenter initialized on GPU.")
        except Exception as e:
            print(f"[Python] Selfie Segmenter GPU delegate failed: {e}. Falling back to CPU.")
            try:
                seg_options = vision.ImageSegmenterOptions(
                    base_options=python.BaseOptions(
                        model_asset_path=selfie_model_filename,
                        delegate=python.BaseOptions.Delegate.CPU
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    output_category_mask=True
                )
                segmenter = vision.ImageSegmenter.create_from_options(seg_options)
                print("[Python] Selfie Segmenter initialized on CPU.")
            except Exception as ex:
                print(f"[Python] Warning: Could not initialize segmenter on CPU: {ex}")
                segmenter = None

    # 5. Initialize audio stream in the background using sounddevice
    stream = None
    try:
        import sounddevice as sd
        stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=16000)
        stream.start()
        print("[Python] Audio stream started successfully.")
    except Exception as e:
        print(f"[Python] Warning: Audio stream failed to start: {e}")

    # 6. Initialize webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.open(0)
        if not cap.isOpened():
            print("Error: Could not access the webcam!")
            sys.exit(-1)

    # Force 1920x1080 Full HD camera resolution & buffer size 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Configure fullscreen display window
    window_name = "Physical Hand Tracking & Filtering - Python Tasks API"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # State variables
    last_filter_change_time = time.time()
    FILTER_CYCLE_INTERVAL = 2.5
    timer_paused = False
    last_pause_toggle_time = 0.0

    # Gesture history & validation counters
    last_swipe_time = 0.0
    last_snapshot_time = 0.0
    quad_center_history = []
    
    thumbs_up_frames = 0
    peace_frames = 0
    
    # Camera Flash effect
    trigger_flash = False
    flash_start_time = 0.0

    # Virtual HUD Dashboard Interactive State
    brightness_mult = 1.0
    ai_segmentation_enabled = False
    dial_active = False
    
    btn1_hover_frames = 0  # AI Mask Toggle
    btn2_hover_frames = 0  # Reshuffle Playlist

    # Exponential Moving Average (EMA) state variables for coord smoothing (Supports 2 users / 2 quads)
    alpha = 0.6
    smoothed_states = [None, None]

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Warning: Empty camera frame received.")
            continue

        # Flip horizontally for natural mirror view
        frame = cv2.flip(frame, 1)
        h_frame, w_frame = frame.shape[:2]

        # Calculate dynamic HUD scaling parameters based on actual camera width
        hud_scale = w_frame / 1280.0
        hud_thick = int(w_frame / 640.0) + 1

        # Define Virtual HUD bounds dynamically based on hud_scale
        panel_x = w_frame - int(250 * hud_scale)
        dial_center = (w_frame - int(125 * hud_scale), int(170 * hud_scale))
        btn1_rect = (w_frame - int(230 * hud_scale), int(260 * hud_scale), w_frame - int(20 * hud_scale), int(315 * hud_scale))
        btn2_rect = (w_frame - int(230 * hud_scale), int(340 * hud_scale), w_frame - int(20 * hud_scale), int(395 * hud_scale))

        # Scale input frame brightness based on parameter tuner dial (Act as global gain)
        if brightness_mult != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=brightness_mult, beta=0)

        # Handle 2.5-second automatic filter cycling (if not paused)
        current_time = time.time()
        time_elapsed = current_time - last_filter_change_time
        if timer_paused:
            last_filter_change_time = current_time - time_elapsed

        if not timer_paused and time_elapsed >= FILTER_CYCLE_INTERVAL:
            cycle_filter()
            last_filter_change_time = current_time
            print(f"Auto-cycled filter to: {get_active_filter_name()}")

        # Convert OpenCV BGR to RGB, then wrap in MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run hand landmark detection & selfie segmenter synchronously in VIDEO mode
        timestamp_ms = int(time.time() * 1000)
        results = detector.detect_for_video(mp_image, timestamp_ms)

        # Run Selfie Segmenter if initialized and enabled
        person_mask = None
        if segmenter and ai_segmentation_enabled:
            try:
                seg_result = segmenter.segment_for_video(mp_image, timestamp_ms)
                category_mask = seg_result.category_mask
                mask_data = category_mask.numpy_view()
                # Swapped conditions (< instead of >) so that person/silhouette is selected (value 0 represents person background boundary)
                if mask_data.dtype == np.float32:
                    person_mask = (mask_data < 0.4)
                else:
                    person_mask = (mask_data < 100)
            except Exception as e:
                pass

        # Scan gestures on all detected hands
        thumbs_up_detected = False
        fist_detected = False
        peace_detected = False
        
        # Track hovering fingertips on virtual dials/buttons
        hover_finger = None

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                gesture = detect_hand_gesture(hand_landmarks)
                if gesture == "thumbs_up":
                    thumbs_up_detected = True
                elif gesture == "fist":
                    fist_detected = True
                elif gesture == "peace":
                    peace_detected = True
                
                # Check for hover interactions using index finger tip (Landmark 8)
                idx_tip = hand_landmarks[8]
                x_f = int(idx_tip.x * w_frame)
                y_f = int(idx_tip.y * h_frame)

                # 1. Check circular Brightness dial hover
                dx_dial = x_f - dial_center[0]
                dy_dial = y_f - dial_center[1]
                dist_dial = np.sqrt(dx_dial**2 + dy_dial**2)
                if dist_dial < int(50 * hud_scale):
                    hover_finger = (x_f, y_f)
                    dial_active = True
                    angle_rad = np.arctan2(dy_dial, dx_dial)
                    val_pct = (angle_rad + np.pi) / (2.0 * np.pi)
                    brightness_mult = 0.5 + val_pct * 1.5
            
            # If dial was not hovered, check button hovers (AI Mask & Reshuffle)
            if hover_finger is None:
                for hand_landmarks in results.hand_landmarks:
                    idx_tip = hand_landmarks[8]
                    x_f = int(idx_tip.x * w_frame)
                    y_f = int(idx_tip.y * h_frame)

                    # Button 1: AI Segmenter Toggle Hover
                    if btn1_rect[0] <= x_f <= btn1_rect[2] and btn1_rect[1] <= y_f <= btn1_rect[3]:
                        btn1_hover_frames += 1
                        hover_finger = (x_f, y_f)
                        if btn1_hover_frames >= 20:  # ~0.7 seconds click confirmation
                            ai_segmentation_enabled = not ai_segmentation_enabled
                            btn1_hover_frames = -15  # Cooldown
                            print(f"AI Segmenter toggled: {ai_segmentation_enabled}")
                        break

                    # Button 2: Reshuffle Playlist Hover
                    if btn2_rect[0] <= x_f <= btn2_rect[2] and btn2_rect[1] <= y_f <= btn2_rect[3]:
                        btn2_hover_frames += 1
                        hover_finger = (x_f, y_f)
                        if btn2_hover_frames >= 20:
                            random.shuffle(shuffled_indices)
                            playlist_idx = 0
                            btn2_hover_frames = -15
                            print("Playlist reshuffled!")
                        break

        # Decay hovers back to 0 if not actively hovered
        if hover_finger is None:
            dial_active = False
            btn1_hover_frames = max(0, btn1_hover_frames - 1)
            btn2_hover_frames = max(0, btn2_hover_frames - 1)
        else:
            # If a hover was triggered, lock the value from being negative
            if btn1_hover_frames < 0:
                btn1_hover_frames += 1
            if btn2_hover_frames < 0:
                btn2_hover_frames += 1

        # Temporal validation window for static gestures
        if thumbs_up_detected:
            thumbs_up_frames += 1
        else:
            thumbs_up_frames = 0

        if peace_detected:
            peace_frames += 1
        else:
            peace_frames = 0

        # Trigger Thumbs Up Play/Pause
        if thumbs_up_frames >= 3:
            if current_time - last_pause_toggle_time > 1.0:
                timer_paused = not timer_paused
                last_pause_toggle_time = current_time
            thumbs_up_frames = 0

        # Trigger Peace Sign Snapshot
        if peace_frames >= 3:
            if current_time - last_snapshot_time > 3.0:
                last_snapshot_time = current_time
                trigger_flash = True
                flash_start_time = current_time
            peace_frames = 0

        quads_list = []
        mode_text = "No Hands (Filter Disabled)"
        k = 0.5  # Default intensity at 50%

        # --- MULTI-USER HAND GROUPING ---
        if results.hand_landmarks and len(results.hand_landmarks) >= 2 and not fist_detected:
            # Sort hands horizontally by wrist X position
            sorted_hands = sorted(results.hand_landmarks, key=lambda h: h[0].x)
            
            # Group hands into pairs of adjacent hands
            pairs = []
            for idx in range(0, len(sorted_hands) - 1, 2):
                pairs.append((sorted_hands[idx], sorted_hands[idx+1]))

            # Process up to 2 pairs (2 users) concurrently
            for pair_idx, pair in enumerate(pairs[:2]):
                hand_l, hand_r = pair[0], pair[1]

                # Map vertices: A: L-Index, B: R-Index, C: R-Thumb, D: L-Thumb
                pt_A = hand_l[8]
                pt_B = hand_r[8]
                pt_C = hand_r[4]
                pt_D = hand_l[4]

                # Convert normalized coordinates to raw pixel coordinates (Clamped to edges)
                raw_x_A = max(0, min(w_frame - 1, int(pt_A.x * w_frame)))
                raw_y_A = max(0, min(h_frame - 1, int(pt_A.y * h_frame)))
                raw_x_B = max(0, min(w_frame - 1, int(pt_B.x * w_frame)))
                raw_y_B = max(0, min(h_frame - 1, int(pt_B.y * h_frame)))
                raw_x_C = max(0, min(w_frame - 1, int(pt_C.x * w_frame)))
                raw_y_C = max(0, min(h_frame - 1, int(pt_C.y * h_frame)))
                raw_x_D = max(0, min(w_frame - 1, int(pt_D.x * w_frame)))
                raw_y_D = max(0, min(h_frame - 1, int(pt_D.y * h_frame)))

                # Apply Exponential Moving Average (EMA) coordinates smoothing to this quad
                raw_coords = np.array([
                    [raw_x_A, raw_y_A],
                    [raw_x_B, raw_y_B],
                    [raw_x_C, raw_y_C],
                    [raw_x_D, raw_y_D]
                ], dtype=np.float32)

                if smoothed_states[pair_idx] is None:
                    smoothed_states[pair_idx] = raw_coords.copy()
                else:
                    smoothed_states[pair_idx] = alpha * raw_coords + (1 - alpha) * smoothed_states[pair_idx]

                s_quad = smoothed_states[pair_idx]
                x_A, y_A = int(s_quad[0][0]), int(s_quad[0][1])
                x_B, y_B = int(s_quad[1][0]), int(s_quad[1][1])
                x_C, y_C = int(s_quad[2][0]), int(s_quad[2][1])
                x_D, y_D = int(s_quad[3][0]), int(s_quad[3][1])

                quads_list.append(((x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D)))

            # Calculate dynamic filter intensity factor 'k' based on first pair distance
            if quads_list:
                (x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D) = quads_list[0]
                dist_L = np.linalg.norm(np.array([x_A, y_A]) - np.array([x_D, y_D]))
                dist_R = np.linalg.norm(np.array([x_B, y_B]) - np.array([x_C, y_C]))
                avg_dist = (dist_L + dist_R) / 2.0
                scale_factor = w_frame / 1280.0
                k = np.clip((avg_dist - 30.0 * scale_factor) / (150.0 * scale_factor), 0.0, 1.0)
                
            mode_text = f"Active Users: {len(quads_list)} (Dual-Quad Mode)"
        else:
            smoothed_states = [None, None]

        if fist_detected:
            mode_text = "Fist Gesture (Filter Paused)"

        # Swipe gesture detection: tracks horizontal center of the first pair quad
        if quads_list:
            (x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D) = quads_list[0]
            center_x = (x_A + x_B + x_C + x_D) / 4
            quad_center_history.append(center_x)
            if len(quad_center_history) > 10:
                quad_center_history.pop(0)
            
            if len(quad_center_history) == 10:
                dx = quad_center_history[-1] - quad_center_history[0]
                if abs(dx) > (w_frame * 0.22):  
                    if current_time - last_swipe_time > 1.0:
                        last_swipe_time = current_time
                        cycle_filter()
                        last_filter_change_time = current_time
                        print(f"Swipe detected! dx: {dx}")
        else:
            quad_center_history.clear()

        # Apply visual filter to each user quad independently
        for quad in quads_list:
            (x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D) = quad

            # Calculate axis-aligned bounding box to optimize filtering performance
            x_min = max(0, min(x_A, x_B, x_C, x_D))
            x_max = min(w_frame, max(x_A, x_B, x_C, x_D))
            y_min = max(0, min(y_A, y_B, y_C, y_D))
            y_max = min(h_frame, max(y_A, y_B, y_C, y_D))

            width = x_max - x_min
            height = y_max - y_min

            if width > 15 and height > 15:
                # Extract cropped Region of Interest (ROI)
                roi = frame[y_min:y_max, x_min:x_max]

                # Create a binary polygon mask relative to the cropped ROI size
                mask_roi = np.zeros(roi.shape[:2], dtype=np.uint8)
                pts_shifted = np.array([
                    [x_A - x_min, y_A - y_min],
                    [x_B - x_min, y_B - y_min],
                    [x_C - x_min, y_C - y_min],
                    [x_D - x_min, y_D - y_min]
                ], dtype=np.int32)
                
                cv2.fillPoly(mask_roi, [pts_shifted], 255)
                
                # --- AI SILHOUETTE INTERSECTION ---
                # Intersect the custom hand quad mask with the selfie segmenter's body mask
                if person_mask is not None:
                    # Extract slice of body mask matching the cropped ROI area
                    person_mask_roi = person_mask[y_min:y_max, x_min:x_max]
                    mask_roi = cv2.bitwise_and(mask_roi, mask_roi, mask=person_mask_roi.astype(np.uint8) * 255)
                
                mask_indices = (mask_roi == 255)

                # Process filter cross-fade transition
                if in_transition:
                    t_val = (current_time - transition_start_time) / transition_duration
                    if t_val >= 1.0:
                        in_transition = False
                        filtered_roi = apply_filter(roi.copy(), get_active_filter_name(), k)
                    else:
                        old_filtered = apply_filter(roi.copy(), prev_filter_name, k)
                        new_filtered = apply_filter(roi.copy(), get_active_filter_name(), k)
                        filtered_roi = cv2.addWeighted(old_filtered, 1.0 - t_val, new_filtered, t_val, 0)
                else:
                    filtered_roi = apply_filter(roi.copy(), get_active_filter_name(), k)

                # Copy filtered pixels back to original frame ONLY inside the final mask
                roi[mask_indices] = filtered_roi[mask_indices]

                # Audio-Reactive Scanline Sweep inside this quad
                scan_period = max(0.5, 2.0 - audio_volume * 10.0)  # Sweeps faster to sound/music
                scan_y_frac = (current_time % scan_period) / scan_period
                scan_y = int(y_min + scan_y_frac * height)
                scan_thick = int((1 + audio_volume * 35) * hud_scale)
                cv2.line(frame, (x_min, scan_y), (x_max, scan_y), (255, 255, 0), scan_thick)

        # Write clean snapshot frame (without HUD drawings) if peace sign triggered
        if peace_detected and trigger_flash and abs(current_time - flash_start_time) < 0.05:
            snapshot_filename = f"snapshot_{int(current_time)}.png"
            cv2.imwrite(snapshot_filename, frame)
            print(f"[Launcher] Peace Sign Snapshot Captured: {snapshot_filename}")

        # --- DRAW SCI-FI HUD GRAPHICS FOR ALL QUADS ---
        for quad in quads_list:
            (x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D) = quad

            # Draw vertex circles (green circles)
            cv2.circle(frame, (x_A, y_A), int(8 * hud_scale), (0, 255, 0), -1)
            cv2.circle(frame, (x_B, y_B), int(8 * hud_scale), (0, 255, 0), -1)
            cv2.circle(frame, (x_C, y_C), int(8 * hud_scale), (0, 255, 0), -1)
            cv2.circle(frame, (x_D, y_D), int(8 * hud_scale), (0, 255, 0), -1)

            # Draw Corner crosshairs
            tick_len = int(15 * hud_scale)
            for vx, vy in [(x_A, y_A), (x_B, y_B), (x_C, y_C), (x_D, y_D)]:
                cv2.line(frame, (vx - tick_len, vy), (vx + tick_len, vy), (0, 255, 0), int(1 * hud_scale) + 1)
                cv2.line(frame, (vx, vy - tick_len), (vx, vy + tick_len), (0, 255, 0), int(1 * hud_scale) + 1)

            # Draw Labels A, B, C, D
            lbl_scale = 0.5 * hud_scale
            lbl_offset_x = int(15 * hud_scale)
            lbl_offset_y = int(15 * hud_scale)
            cv2.putText(frame, "A (L-Index)", (x_A - lbl_offset_x, y_A - lbl_offset_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (0, 255, 0), int(1 * hud_scale) + 1)
            cv2.putText(frame, "B (R-Index)", (x_B + lbl_offset_x // 2, y_B - lbl_offset_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (0, 255, 0), int(1 * hud_scale) + 1)
            cv2.putText(frame, "C (R-Thumb)", (x_C + lbl_offset_x // 2, y_C + lbl_offset_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (0, 255, 0), int(1 * hud_scale) + 1)
            cv2.putText(frame, "D (L-Thumb)", (x_D - lbl_offset_x, y_D + lbl_offset_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (0, 255, 0), int(1 * hud_scale) + 1)

            # Draw neon cyan border lines outlining the quad boundaries (A -> B -> C -> D -> A)
            line_thick = int((2 + audio_volume * 130) * hud_scale)
            cv2.line(frame, (x_A, y_A), (x_B, y_B), (255, 255, 0), line_thick)
            cv2.line(frame, (x_B, y_B), (x_C, y_C), (255, 255, 0), line_thick)
            cv2.line(frame, (x_C, y_C), (x_D, y_D), (255, 255, 0), line_thick)
            cv2.line(frame, (x_D, y_D), (x_A, y_A), (255, 255, 0), line_thick)

        # --- DRAW INTERACTIVE HOLOGRAPHIC DASHBOARD ---
        # 1. Circular Brightness Parameter Tuner Dial
        dc_x, dc_y = dial_center
        dr = int(50 * hud_scale)
        cv2.circle(frame, (dc_x, dc_y), dr, (50, 50, 50), 2)
        angle_rad = (brightness_mult - 0.5) / 1.5 * (2.0 * np.pi) - np.pi
        tick_x = int(dc_x + dr * np.cos(angle_rad))
        tick_y = int(dc_y + dr * np.sin(angle_rad))
        dial_color = (0, 165, 255) if dial_active else (0, 255, 0)
        cv2.line(frame, (dc_x, dc_y), (tick_x, tick_y), dial_color, hud_thick)
        cv2.circle(frame, (dc_x, dc_y), int(5 * hud_scale), dial_color, -1)
        cv2.putText(frame, "BRIGHTNESS", (dc_x - int(45 * hud_scale), dc_y - dr - int(10 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * hud_scale, (255, 255, 255), 1)
        cv2.putText(frame, f"{int(brightness_mult * 100)}%", (dc_x - int(15 * hud_scale), dc_y + int(5 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * hud_scale, dial_color, 1)

        # 2. Button 1: AI Segmenter Toggle (Hover Clickable)
        b1_x1, b1_y1, b1_x2, b1_y2 = btn1_rect
        btn1_color = (0, 255, 255) if ai_segmentation_enabled else (100, 100, 100)
        cv2.rectangle(frame, (b1_x1, b1_y1), (b1_x2, b1_y2), btn1_color, 2)
        if btn1_hover_frames > 0:
            fill_w = int((btn1_hover_frames / 20.0) * (b1_x2 - b1_x1))
            cv2.rectangle(frame, (b1_x1, b1_y1), (b1_x1 + fill_w, b1_y2), (btn1_color[0], btn1_color[1], btn1_color[2]), -1)
        b1_text = "AI MASK: ON" if ai_segmentation_enabled else "AI MASK: OFF"
        cv2.putText(frame, b1_text, (b1_x1 + int(20 * hud_scale), b1_y1 + int(35 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (255, 255, 255) if btn1_hover_frames > 0 else btn1_color, hud_thick)

        # 3. Button 2: Reshuffle Playlist (Hover Clickable)
        b2_x1, b2_y1, b2_x2, b2_y2 = btn2_rect
        btn2_color = (255, 255, 0)
        cv2.rectangle(frame, (b2_x1, b2_y1), (b2_x2, b2_y2), btn2_color, 2)
        if btn2_hover_frames > 0:
            fill_w = int((btn2_hover_frames / 20.0) * (b2_x2 - b2_x1))
            cv2.rectangle(frame, (b2_x1, b2_y1), (b2_x1 + fill_w, b2_y2), (255, 255, 0), -1)
        cv2.putText(frame, "RESHUFFLE PLAY", (b2_x1 + int(20 * hud_scale), b2_y1 + int(35 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (255, 255, 255) if btn2_hover_frames > 0 else btn2_color, hud_thick)

        # --- DRAW TEXT OVERLAYS ---
        # 1. System header
        cv2.putText(frame, "HUD SYSTEM v1.4 // ACTIVE", (int(30 * hud_scale), int(50 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * hud_scale, (0, 255, 0), hud_thick)
        
        # 2. Active Filter Name
        if quads_list:
            hud_text = f"FILTER: {get_active_filter_name().upper()}"
        else:
            hud_text = "SHOW 2 HANDS TO START TRACKING"
        cv2.putText(frame, hud_text, (int(30 * hud_scale), int(95 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1 * hud_scale, (0, 255, 255), hud_thick + 1)

        # 3. Dynamic Filter Intensity HUD Bar
        intensity_pct = int(k * 100)
        cv2.putText(frame, f"INTENSITY: {intensity_pct}%", (int(30 * hud_scale), int(140 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * hud_scale, (255, 255, 255), int(1 * hud_scale) + 1)
        
        # Draw progress bar fill
        bar_w = int(200 * hud_scale)
        bar_h = int(10 * hud_scale)
        bx = int(30 * hud_scale)
        by = int(150 * hud_scale)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 50), -1)
        cv2.rectangle(frame, (bx, by), (bx + int(k * bar_w), by + bar_h), (0, 255, 0), -1)

        # 4. Auto Cycle Timer HUD Bar
        cycle_pct = min(1.0, time_elapsed / FILTER_CYCLE_INTERVAL)
        cv2.putText(frame, "AUTO CYCLE TIMER", (int(30 * hud_scale), int(195 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (255, 255, 255), int(1 * hud_scale) + 1)
        
        by_timer = int(205 * hud_scale)
        cv2.rectangle(frame, (bx, by_timer), (bx + bar_w, by_timer + int(7 * hud_scale)), (50, 50, 50), -1)
        
        if not timer_paused:
            cv2.rectangle(frame, (bx, by_timer), (bx + int(cycle_pct * bar_w), by_timer + int(7 * hud_scale)), (255, 255, 0), -1)
        else:
            cv2.rectangle(frame, (bx, by_timer), (bx + bar_w, by_timer + int(7 * hud_scale)), (0, 0, 255), -1)
            cv2.putText(frame, "PAUSED", (bx + bar_w + int(15 * hud_scale), by_timer + int(7 * hud_scale)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (0, 0, 255), hud_thick)

        # 5. Right side stats
        stats_x = w_frame - int(340 * hud_scale)
        cv2.putText(frame, f"CAM RESOLUTION: {w_frame}x{h_frame}", (stats_x, int(50 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (200, 200, 200), int(1 * hud_scale) + 1)
        cv2.putText(frame, f"TRACKING MODE: {mode_text.upper()}", (stats_x, int(80 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, (0, 255, 0), int(1 * hud_scale) + 1)
        # Show audio detection active on HUD
        audio_color = (0, 255, 0) if audio_volume > 0.01 else (100, 100, 100)
        cv2.putText(frame, f"AUDIO INPUT LEVEL: {int(audio_volume * 1000)} dB", (stats_x, int(110 * hud_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * hud_scale, audio_color, int(1 * hud_scale) + 1)

        # 6. Interactive controls info
        cv2.putText(frame, "Thumbs Up: Pause Timer | Fist: Hide Filter | Peace Sign: Snapshot | Wave: Cycle", 
                    (int(30 * hud_scale), h_frame - int(40 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * hud_scale, (255, 255, 255), hud_thick)

        # 7. Visual "Snapshot Saved" message overlay
        if time.time() - last_snapshot_time < 1.0:
            cv2.putText(frame, "SNAPSHOT SAVED!", (w_frame // 2 - int(160 * hud_scale), h_frame // 2 - int(20 * hud_scale)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2 * hud_scale, (0, 255, 0), hud_thick + 1)

        # Camera Flash effect (white screen blend overlay)
        if trigger_flash:
            dt_flash = time.time() - flash_start_time
            if dt_flash < 0.15:
                flash_intensity = 1.0 - (dt_flash / 0.15)
                white_frame = np.full_like(frame, 255)
                frame = cv2.addWeighted(frame, 1.0 - flash_intensity, white_frame, flash_intensity, 0)
            else:
                trigger_flash = False

        # Display window
        cv2.imshow(window_name, frame)

        # Handle keys
        key = cv2.waitKey(1)
        if key == 27 or key == ord('q') or key == ord('Q'):
            break
        elif key == ord('f') or key == ord('F'):
            cycle_filter()
            last_filter_change_time = time.time()  # Reset timer
            print(f"Manually cycled filter to: {get_active_filter_name()}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    if segmenter:
        segmenter.close()
    if stream:
        stream.stop()
    print("Application closed.")

if __name__ == "__main__":
    main()
