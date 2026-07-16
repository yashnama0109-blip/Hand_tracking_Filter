#include "CameraStream.hpp"
#include <iostream>

CameraStream::CameraStream(int deviceId) : useSynthetic(false), syntheticFrameCount(0) {
    std::cout << "[CameraStream] Initializing webcam (Device ID: " << deviceId << ")..." << std::endl;
    cap.open(deviceId);
    if (!cap.isOpened()) {
        std::cout << "[CameraStream] Warning: Physical webcam not found. Initializing synthetic webcam simulator..." << std::endl;
        useSynthetic = true;
    } else {
        std::cout << "[CameraStream] Camera stream opened successfully." << std::endl;
    }
}

CameraStream::~CameraStream() {
    std::cout << "[CameraStream] Releasing webcam resources..." << std::endl;
    if (cap.isOpened()) {
        cap.release();
    }
}

bool CameraStream::isOpened() const {
    return cap.isOpened() || useSynthetic;
}

bool CameraStream::readFrame(cv::Mat& frame) {
    if (useSynthetic) {
        // Generate a 640x480 synthetic test frame
        frame = cv::Mat::zeros(480, 640, CV_8UC3);
        syntheticFrameCount++;

        // Draw a dynamic moving gradient background
        for (int r = 0; r < frame.rows; ++r) {
            for (int c = 0; c < frame.cols; ++c) {
                frame.at<cv::Vec3b>(r, c) = cv::Vec3b(
                    static_cast<uchar>((c + syntheticFrameCount) % 256),
                    static_cast<uchar>((r + syntheticFrameCount * 2) % 256),
                    static_cast<uchar>((c + r) % 256)
                );
            }
        }

        // Draw a grid pattern
        int gridSpacing = 40;
        for (int x = 0; x < frame.cols; x += gridSpacing) {
            cv::line(frame, cv::Point(x, 0), cv::Point(x, frame.rows), cv::Scalar(60, 60, 60), 1);
        }
        for (int y = 0; y < frame.rows; y += gridSpacing) {
            cv::line(frame, cv::Point(0, y), cv::Point(frame.cols, y), cv::Scalar(60, 60, 60), 1);
        }

        // Draw simulation labels
        cv::putText(frame, "SYNTHETIC WEBCAM FEED", cv::Point(40, 220), 
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 3);
        cv::putText(frame, "No hardware webcam detected. Running simulator...", cv::Point(40, 260), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(200, 200, 200), 2);

        // Add an animated orbiting object
        double angle = syntheticFrameCount * 0.05;
        int cx = static_cast<int>(320 + 180 * std::cos(angle));
        int cy = static_cast<int>(240 + 120 * std::sin(angle));
        cv::circle(frame, cv::Point(cx, cy), 25, cv::Scalar(0, 255, 0), -1);
        cv::circle(frame, cv::Point(cx, cy), 15, cv::Scalar(255, 255, 255), -1);

        // Introduce a small sleep to simulate standard camera frame-rate (approx 30 FPS / 33ms)
        cv::waitKey(33);
        return true;
    }

    if (!cap.isOpened()) {
        return false;
    }
    return cap.read(frame);
}
