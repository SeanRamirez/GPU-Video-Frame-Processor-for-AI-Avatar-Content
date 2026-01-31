#ifndef CPU_FILTERS_H
#define CPU_FILTERS_H

#include <opencv2/opencv.hpp>
#include "kernels.cuh"

/**
 * CPU-based image filter implementations for performance comparison
 * These provide baseline CPU performance to compare against GPU implementations
 */
namespace cpu_filters {

/**
 * Apply color grading on CPU
 * @param input Input image (CV_8UC3)
 * @param output Output image
 * @param params Color grading parameters
 */
void colorGrade(const cv::Mat& input, cv::Mat& output, const ColorGradeParams& params);

/**
 * Apply sharpening on CPU using unsharp mask
 * @param input Input image
 * @param output Output image
 * @param strength Sharpening strength (0.0 to 2.0)
 */
void sharpen(const cv::Mat& input, cv::Mat& output, float strength);

/**
 * Apply Gaussian blur on CPU
 * @param input Input image
 * @param output Output image
 * @param radius Blur radius
 * @param sigma Gaussian sigma (0 for auto)
 */
void gaussianBlur(const cv::Mat& input, cv::Mat& output, int radius, float sigma = 0.0f);

/**
 * Apply edge detection on CPU using Sobel operator
 * @param input Input image
 * @param output Output image (grayscale)
 */
void edgeDetection(const cv::Mat& input, cv::Mat& output);

/**
 * Apply LUT color grading on CPU
 * @param input Input image
 * @param output Output image
 * @param lut 3D LUT data
 * @param lutSize Size of each LUT dimension
 */
void lutColorGrade(const cv::Mat& input, cv::Mat& output, const float* lut, int lutSize);

/**
 * Apply grayscale conversion on CPU
 * @param input Input image (CV_8UC3)
 * @param output Output image (CV_8UC1)
 */
void grayscale(const cv::Mat& input, cv::Mat& output);

/**
 * Apply sepia effect on CPU
 * @param input Input image
 * @param output Output image
 * @param intensity Effect intensity (0.0 to 1.0)
 */
void sepia(const cv::Mat& input, cv::Mat& output, float intensity = 1.0f);

/**
 * Apply vignette effect on CPU
 * @param input Input image
 * @param output Output image
 * @param strength Vignette strength
 * @param radius Vignette radius
 */
void vignette(const cv::Mat& input, cv::Mat& output, float strength = 0.5f, float radius = 1.0f);

/**
 * Apply brightness/contrast adjustment on CPU
 * @param input Input image
 * @param output Output image
 * @param brightness Brightness adjustment
 * @param contrast Contrast multiplier
 */
void brightnessContrast(const cv::Mat& input, cv::Mat& output, float brightness, float contrast);

/**
 * Multi-threaded versions using OpenMP
 */
namespace parallel {

void colorGrade(const cv::Mat& input, cv::Mat& output, const ColorGradeParams& params);
void sharpen(const cv::Mat& input, cv::Mat& output, float strength);
void gaussianBlur(const cv::Mat& input, cv::Mat& output, int radius, float sigma = 0.0f);
void edgeDetection(const cv::Mat& input, cv::Mat& output);

} // namespace parallel

/**
 * Timing utility for CPU benchmarks
 */
class Timer {
public:
    Timer();
    void start();
    void stop();
    double elapsedMs() const;
    void reset();

private:
    std::chrono::high_resolution_clock::time_point startTime_;
    std::chrono::high_resolution_clock::time_point endTime_;
    bool running_;
};

/**
 * Run CPU benchmark
 * @param input Test image
 * @param iterations Number of iterations
 * @return Average time in milliseconds
 */
double benchmarkColorGrade(const cv::Mat& input, int iterations = 100);
double benchmarkSharpen(const cv::Mat& input, int iterations = 100);
double benchmarkGaussianBlur(const cv::Mat& input, int iterations = 100);
double benchmarkEdgeDetection(const cv::Mat& input, int iterations = 100);

} // namespace cpu_filters

#endif // CPU_FILTERS_H
