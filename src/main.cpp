#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include "CameraStream.hpp"
#include "GestureDetector.hpp"
#include "FilterManager.hpp"

// Mouse callback bridge to forward events to the GestureDetector instance
void onMouse(int event, int x, int y, int flags, void* userdata) {
    GestureDetector* detector = static_cast<GestureDetector*>(userdata);
    if (detector) {
        detector->updateMousePosition(x, y, event);
    }
}

int main() {
    std::cout << "=========================================================" << std::endl;
    std::cout << "   C++ Real-Time Hand Tracking & Image Processing App    " << std::endl;
    std::cout << "=========================================================" << std::endl;
    std::cout << "Controls:" << std::endl;
    std::cout << "  - Drag Mouse: Move simulated hand landmarks and change ROI" << std::endl;
    std::cout << "  - Press 'F' : Randomly select a new visual filter effect" << std::endl;
    std::cout << "  - Press ESC / 'Q' : Quit the application" << std::endl;
    std::cout << "=========================================================" << std::endl;

    // 1. Initialize Camera Stream (Default webcam ID 0)
    CameraStream camera(0);
    if (!camera.isOpened()) {
        std::cerr << "Fatal Error: Camera could not be opened. Exiting..." << std::endl;
        return -1;
    }

    // 2. Initialize GestureDetector and FilterManager
    GestureDetector detector;
    FilterManager::selectRandomFilter(); // Select an initial filter

    const std::string windowName = "Hand Tracking & Image Filtering - C++ OpenCV";
    cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);

    // 3. Register mouse callback for interactive hand movement simulation
    cv::setMouseCallback(windowName, onMouse, &detector);

    cv::Mat frame;
    cv::Rect boundingBox;

    // 4. Main Processing Loop
    while (true) {
        // Capture next frame from camera
        if (!camera.readFrame(frame)) {
            std::cerr << "Warning: Empty frame received from camera. Retrying..." << std::endl;
            cv::waitKey(100);
            continue;
        }

        // Mirror the frame (horizontal flip) for a more natural webcam user experience
        cv::flip(frame, frame, 1);

        // Detect landmarks (simulated or real) and get the bounding box
        if (detector.detectBoundingBox(frame, boundingBox)) {
            // Apply current filter to the Region of Interest (ROI)
            cv::Mat processedFrame = FilterManager::applyFilter(frame, boundingBox);

            // Draw bounding box rectangle
            cv::rectangle(processedFrame, boundingBox, cv::Scalar(0, 255, 0), 2);

            // Get fingertip coordinates to draw them
            cv::Point2f lThumb, lIndex, rThumb, rIndex;
            detector.getFingertips(lThumb, lIndex, rThumb, rIndex);

            // Draw Left Hand Fingertips (Red)
            cv::circle(processedFrame, lThumb, 8, cv::Scalar(0, 0, 255), -1);
            cv::circle(processedFrame, lIndex, 8, cv::Scalar(0, 0, 255), -1);

            // Draw Right Hand Fingertips (Blue)
            cv::circle(processedFrame, rThumb, 8, cv::Scalar(255, 0, 0), -1);
            cv::circle(processedFrame, rIndex, 8, cv::Scalar(255, 0, 0), -1);

            // Draw UI HUD Text Overlays
            cv::putText(processedFrame, "Active Filter: " + FilterManager::getActiveFilterName(),
                        cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);

            cv::putText(processedFrame, "Drag mouse to move hands. Press 'F' to change filter. 'Q' to Exit.",
                        cv::Point(20, frame.rows - 20), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

            // Display fully composited frame
            cv::imshow(windowName, processedFrame);
        } else {
            // If bounding box detection failed, just display original frame
            cv::imshow(windowName, frame);
        }

        // 5. Handle Keyboard Input
        int key = cv::waitKey(30);
        if (key == 27 || key == 'q' || key == 'Q') { // ESC or Q key to exit
            break;
        } else if (key == 'f' || key == 'F') { // F key to switch filters
            FilterManager::selectRandomFilter();
        }
    }

    // Clean up windows on exit
    cv::destroyAllWindows();
    std::cout << "Application exited cleanly." << std::endl;
    return 0;
}
