#include "FilterManager.hpp"
#include <cstdlib>
#include <ctime>
#include <iostream>

// Initialize static member variables
FilterType FilterManager::activeFilter = FilterType::GAUSSIAN_BLUR;

void FilterManager::selectRandomFilter() {
    static bool seeded = false;
    if (!seeded) {
        std::srand(static_cast<unsigned int>(std::time(nullptr)));
        seeded = true;
    }
    
    // Choose a random filter different from the current one if possible
    FilterType current = activeFilter;
    for (int i = 0; i < 5; ++i) {
        int filterInt = std::rand() % static_cast<int>(FilterType::COUNT);
        activeFilter = static_cast<FilterType>(filterInt);
        if (activeFilter != current) {
            break;
        }
    }
    std::cout << "[FilterManager] Switched filter to: " << getActiveFilterName() << std::endl;
}

std::string FilterManager::getActiveFilterName() {
    switch (activeFilter) {
        case FilterType::GAUSSIAN_BLUR:
            return "Gaussian Blur";
        case FilterType::GRAYSCALE:
            return "Grayscale";
        case FilterType::CANNY_EDGES:
            return "Canny Edge Detection";
        case FilterType::INVERT_COLORS:
            return "Invert Colors";
        case FilterType::SEPIA:
            return "Sepia Tone";
        case FilterType::HSV:
            return "HSV Color Space";
        case FilterType::DILATE:
            return "Dilation";
        case FilterType::ERODE:
            return "Erosion";
        case FilterType::LAPLACIAN:
            return "Laplacian Filter";
        case FilterType::SOBEL_EDGES:
            return "Sobel Edge Detection";
        case FilterType::MEDIAN_BLUR:
            return "Median Blur";
        case FilterType::BILATERAL_FILTER:
            return "Bilateral Filter";
        case FilterType::THRESHOLD_BINARY:
            return "Binary Threshold";
        case FilterType::THRESHOLD_ADAPTIVE:
            return "Adaptive Threshold";
        case FilterType::PIXELATE:
            return "Pixelate (Mosaic)";
        case FilterType::CARTOON:
            return "Cartoon Shader";
        default:
            return "Unknown Filter";
    }
}

cv::Mat FilterManager::applyFilter(const cv::Mat& frame, const cv::Rect& boundingBox) {
    // Clone the frame to keep the original unmodified
    cv::Mat result = frame.clone();

    // Ensure the bounding box is valid
    if (boundingBox.width <= 0 || boundingBox.height <= 0) {
        return result;
    }

    // Extract the region of interest
    cv::Mat roi = result(boundingBox);
    cv::Mat filteredRoi;

    // Apply the active visual effect
    switch (activeFilter) {
        case FilterType::GAUSSIAN_BLUR:
            // Apply Gaussian blur (kernel size 25x25)
            cv::GaussianBlur(roi, filteredRoi, cv::Size(25, 25), 0);
            break;

        case FilterType::GRAYSCALE: {
            cv::Mat gray;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            // Convert back to BGR so we can blend it into the 3-channel display frame
            cv::cvtColor(gray, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::CANNY_EDGES: {
            cv::Mat gray, edges;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::Canny(gray, edges, 50, 150);
            // Convert 1-channel edge mask back to 3-channel BGR
            cv::cvtColor(edges, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::INVERT_COLORS:
            // Invert colors using bitwise NOT
            cv::bitwise_not(roi, filteredRoi);
            break;

        case FilterType::SEPIA: {
            // Apply Sepia transformation matrix
            cv::Mat sepiaKernel = (cv::Mat_<float>(3, 3) <<
                0.131, 0.534, 0.272,
                0.168, 0.686, 0.349,
                0.189, 0.769, 0.393);
            cv::transform(roi, filteredRoi, sepiaKernel);
            break;
        }

        case FilterType::HSV: {
            cv::Mat hsv;
            cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
            filteredRoi = hsv;
            break;
        }

        case FilterType::DILATE: {
            cv::Mat element = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
            cv::dilate(roi, filteredRoi, element);
            break;
        }

        case FilterType::ERODE: {
            cv::Mat element = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
            cv::erode(roi, filteredRoi, element);
            break;
        }

        case FilterType::LAPLACIAN: {
            cv::Mat gray, laplacian, absLaplacian;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::Laplacian(gray, laplacian, CV_16S, 3);
            cv::convertScaleAbs(laplacian, absLaplacian);
            cv::cvtColor(absLaplacian, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::SOBEL_EDGES: {
            cv::Mat gray, gradX, gradY, absGradX, absGradY, sobel;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::Sobel(gray, gradX, CV_16S, 1, 0, 3);
            cv::Sobel(gray, gradY, CV_16S, 0, 1, 3);
            cv::convertScaleAbs(gradX, absGradX);
            cv::convertScaleAbs(gradY, absGradY);
            cv::addWeighted(absGradX, 0.5, absGradY, 0.5, 0, sobel);
            cv::cvtColor(sobel, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::MEDIAN_BLUR:
            cv::medianBlur(roi, filteredRoi, 15);
            break;

        case FilterType::BILATERAL_FILTER:
            cv::bilateralFilter(roi, filteredRoi, 15, 80, 80);
            break;

        case FilterType::THRESHOLD_BINARY: {
            cv::Mat gray, binary;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::threshold(gray, binary, 127, 255, cv::THRESH_BINARY);
            cv::cvtColor(binary, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::THRESHOLD_ADAPTIVE: {
            cv::Mat gray, adaptive;
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::adaptiveThreshold(gray, adaptive, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 11, 2);
            cv::cvtColor(adaptive, filteredRoi, cv::COLOR_GRAY2BGR);
            break;
        }

        case FilterType::PIXELATE: {
            cv::Mat temp;
            int pixelSize = 12;
            int w = std::max(1, roi.cols / pixelSize);
            int h = std::max(1, roi.rows / pixelSize);
            cv::resize(roi, temp, cv::Size(w, h), 0, 0, cv::INTER_NEAREST);
            cv::resize(temp, filteredRoi, roi.size(), 0, 0, cv::INTER_NEAREST);
            break;
        }

        case FilterType::CARTOON: {
            cv::Mat gray, edges, color;
            cv::bilateralFilter(roi, color, 9, 75, 75);
            cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
            cv::medianBlur(gray, gray, 7);
            cv::adaptiveThreshold(gray, edges, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 9, 2);
            cv::cvtColor(edges, edges, cv::COLOR_GRAY2BGR);
            cv::bitwise_and(color, edges, filteredRoi);
            break;
        }

        default:
            filteredRoi = roi.clone();
            break;
    }

    // Replace the pixels in the cloned frame's ROI with the filtered pixels
    filteredRoi.copyTo(result(boundingBox));
    return result;
}
