#ifndef CAMERA_STREAM_HPP
#define CAMERA_STREAM_HPP

#include <opencv2/opencv.hpp>

class CameraStream {
public:
    // Opens the camera channel (default is 0 for built-in webcam)
    CameraStream(int deviceId = 0);
    
    // Safely releases the cv::VideoCapture resource in the destructor
    ~CameraStream();

    // Checks if the camera stream is open and ready
    bool isOpened() const;

    // Captures the next video frame
    bool readFrame(cv::Mat& frame);

private:
    cv::VideoCapture cap;
    bool useSynthetic;
    int syntheticFrameCount;
};

#endif // CAMERA_STREAM_HPP
