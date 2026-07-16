#ifndef GESTURE_DETECTOR_HPP
#define GESTURE_DETECTOR_HPP

#include <opencv2/opencv.hpp>

// Pre-processor toggle to switch between local mock tracking and the full MediaPipe Tasks SDK
#define USE_MOCK_TRACKING 1

struct HandLandmarks {
    cv::Point2f thumbTip;  // Landmark 4
    cv::Point2f indexTip;  // Landmark 8
    bool detected = false;
};

class GestureDetector {
public:
    GestureDetector();
    ~GestureDetector();

    // Detects hand landmarks and calculates the bounding box (min/max X and Y of the fingertips)
    // Returns true if hands/landmarks are detected (or simulated) and a valid Rect is calculated.
    bool detectBoundingBox(const cv::Mat& frame, cv::Rect& boundingBox);

    // Updates coordinates using mouse drag inputs to simulate hand movements
    void updateMousePosition(int x, int y, int eventType);

    // Retrieves individual fingertip locations for drawing them as circles
    void getFingertips(cv::Point2f& lThumb, cv::Point2f& lIndex, cv::Point2f& rThumb, cv::Point2f& rIndex) const;

private:
    // Bounding box calculation helper
    cv::Rect calculateBoundingBoxFromPoints();

    // Coordinates of fingertips
    cv::Point2f leftThumb;  // Landmark 4 (Left)
    cv::Point2f leftIndex;  // Landmark 8 (Left)
    cv::Point2f rightThumb; // Landmark 4 (Right)
    cv::Point2f rightIndex; // Landmark 8 (Right)

    // Used for dynamic animation in mock tracking
    float animationTime;
    cv::Point2f currentTarget;
};

#endif // GESTURE_DETECTOR_HPP
