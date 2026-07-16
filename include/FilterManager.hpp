#ifndef FILTER_MANAGER_HPP
#define FILTER_MANAGER_HPP

#include <opencv2/opencv.hpp>
#include <string>

enum class FilterType {
    GAUSSIAN_BLUR,
    GRAYSCALE,
    CANNY_EDGES,
    INVERT_COLORS,
    SEPIA,
    HSV,
    DILATE,
    ERODE,
    LAPLACIAN,
    SOBEL_EDGES,
    MEDIAN_BLUR,
    BILATERAL_FILTER,
    THRESHOLD_BINARY,
    THRESHOLD_ADAPTIVE,
    PIXELATE,
    CARTOON,
    COUNT // Helper for counting filters
};

class FilterManager {
public:
    // Randomly selects an active filter from the FilterType enum
    static void selectRandomFilter();

    // Returns a human-readable name of the active filter
    static std::string getActiveFilterName();

    // Crops the frame based on the bounding box (ROI), applies the active filter, 
    // and blends the result back into the main video stream.
    static cv::Mat applyFilter(const cv::Mat& frame, const cv::Rect& boundingBox);

private:
    static FilterType activeFilter;
};

#endif // FILTER_MANAGER_HPP
