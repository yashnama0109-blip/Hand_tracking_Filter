#include "GestureDetector.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>

GestureDetector::GestureDetector() {
    // Start tracking in the center of a standard 640x480 frame
    currentTarget = cv::Point2f(320.0f, 240.0f);
    animationTime = 0.0f;

    // Initialize fingertip coordinates
    leftThumb = currentTarget + cv::Point2f(-120.0f, 30.0f);
    leftIndex = currentTarget + cv::Point2f(-100.0f, -30.0f);
    rightThumb = currentTarget + cv::Point2f(120.0f, 30.0f);
    rightIndex = currentTarget + cv::Point2f(100.0f, -30.0f);
}

GestureDetector::~GestureDetector() {}

bool GestureDetector::detectBoundingBox(const cv::Mat& frame, cv::Rect& boundingBox) {
    if (frame.empty()) {
        return false;
    }

    // --- Mock Hand Landmarks Tracking ---
    // Smoothly ease the center of the hands towards the mouse target
    static cv::Point2f currentCenter = currentTarget;
    currentCenter.x += (currentTarget.x - currentCenter.x) * 0.1f;
    currentCenter.y += (currentTarget.y - currentCenter.y) * 0.1f;

    // Increment animation time (controls the "pinch/spread" hand motion)
    animationTime += 0.05f;
    float pinchOscillation = std::sin(animationTime); // Ranges from -1 to 1

    // Simulate Left Hand Center and Right Hand Center spreading apart slightly
    float handDistance = 150.0f + 30.0f * pinchOscillation;
    cv::Point2f leftHandCenter = currentCenter - cv::Point2f(handDistance / 2.0f, 0.0f);
    cv::Point2f rightHandCenter = currentCenter + cv::Point2f(handDistance / 2.0f, 0.0f);

    // Simulate fingertip pinch gesture (distance between thumb and index finger)
    float fingerSpread = 50.0f + 25.0f * pinchOscillation;

    // Calculate coordinates for Left Hand landmarks
    leftIndex = leftHandCenter + cv::Point2f(0.0f, -fingerSpread);
    leftThumb = leftHandCenter + cv::Point2f(-20.0f, fingerSpread / 2.0f);

    // Calculate coordinates for Right Hand landmarks
    rightIndex = rightHandCenter + cv::Point2f(0.0f, -fingerSpread);
    rightThumb = rightHandCenter + cv::Point2f(20.0f, fingerSpread / 2.0f);

    // Calculate bounding box encapsulating all four points
    boundingBox = calculateBoundingBoxFromPoints();

    // Intersect bounding box with frame boundaries to avoid out-of-bounds crops
    boundingBox = boundingBox & cv::Rect(0, 0, frame.cols, frame.rows);

    // Return true if the box has a positive area
    return (boundingBox.width > 0 && boundingBox.height > 0);
}

void GestureDetector::updateMousePosition(int x, int y, int eventType) {
    // Update the target coordinates to follow the mouse on hover/drag
    currentTarget = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
}

void GestureDetector::getFingertips(cv::Point2f& lThumb, cv::Point2f& lIndex, cv::Point2f& rThumb, cv::Point2f& rIndex) const {
    lThumb = leftThumb;
    lIndex = leftIndex;
    rThumb = rightThumb;
    rIndex = rightIndex;
}

cv::Rect GestureDetector::calculateBoundingBoxFromPoints() {
    float minX = std::min({leftThumb.x, leftIndex.x, rightThumb.x, rightIndex.x});
    float maxX = std::max({leftThumb.x, leftIndex.x, rightThumb.x, rightIndex.x});
    float minY = std::min({leftThumb.y, leftIndex.y, rightThumb.y, rightIndex.y});
    float maxY = std::max({leftThumb.y, leftIndex.y, rightThumb.y, rightIndex.y});

    return cv::Rect(
        static_cast<int>(minX),
        static_cast<int>(minY),
        static_cast<int>(maxX - minX),
        static_cast<int>(maxY - minY)
    );
}
