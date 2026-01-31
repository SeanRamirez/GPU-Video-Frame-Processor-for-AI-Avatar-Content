#include "cpu_filters.h"
#include <cmath>
#include <algorithm>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cpu_filters {

// ============================================================================
// Helper Functions
// ============================================================================

inline unsigned char clamp(float val) {
    return static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, val)));
}

inline float gaussian(int x, int y, float sigma) {
    float sigmaSq2 = 2.0f * sigma * sigma;
    return std::exp(-(x * x + y * y) / sigmaSq2) / (3.14159265f * sigmaSq2);
}

// ============================================================================
// Color Grade (CPU)
// ============================================================================

void colorGrade(const cv::Mat& input, cv::Mat& output, const ColorGradeParams& params) {
    output.create(input.size(), input.type());

    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);

            float r = pixel[0];
            float g = pixel[1];
            float b = pixel[2];

            // Brightness
            r *= params.brightness;
            g *= params.brightness;
            b *= params.brightness;

            // Contrast
            r = (r - 128.0f) * params.contrast + 128.0f;
            g = (g - 128.0f) * params.contrast + 128.0f;
            b = (b - 128.0f) * params.contrast + 128.0f;

            // Saturation
            float gray = 0.299f * r + 0.587f * g + 0.114f * b;
            r = gray + params.saturation * (r - gray);
            g = gray + params.saturation * (g - gray);
            b = gray + params.saturation * (b - gray);

            // Gamma correction
            if (params.gamma != 1.0f) {
                float invGamma = 1.0f / params.gamma;
                r = std::pow(std::max(0.0f, std::min(r / 255.0f, 1.0f)), invGamma) * 255.0f;
                g = std::pow(std::max(0.0f, std::min(g / 255.0f, 1.0f)), invGamma) * 255.0f;
                b = std::pow(std::max(0.0f, std::min(b / 255.0f, 1.0f)), invGamma) * 255.0f;
            }

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(r), clamp(g), clamp(b));
        }
    }
}

// ============================================================================
// Sharpen (CPU)
// ============================================================================

void sharpen(const cv::Mat& input, cv::Mat& output, float strength) {
    output.create(input.size(), input.type());

    // Sharpening kernel
    float kernel[3][3] = {
        { 0.0f, -1.0f,  0.0f},
        {-1.0f,  5.0f, -1.0f},
        { 0.0f, -1.0f,  0.0f}
    };

    for (int y = 1; y < input.rows - 1; y++) {
        for (int x = 1; x < input.cols - 1; x++) {
            cv::Vec3b original = input.at<cv::Vec3b>(y, x);
            float sumR = 0, sumG = 0, sumB = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    cv::Vec3b neighbor = input.at<cv::Vec3b>(y + ky, x + kx);
                    float w = kernel[ky + 1][kx + 1];
                    sumR += neighbor[0] * w;
                    sumG += neighbor[1] * w;
                    sumB += neighbor[2] * w;
                }
            }

            // Blend original with sharpened
            float r = original[0] + (sumR - original[0]) * strength;
            float g = original[1] + (sumG - original[1]) * strength;
            float b = original[2] + (sumB - original[2]) * strength;

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(r), clamp(g), clamp(b));
        }
    }

    // Copy border pixels
    for (int x = 0; x < input.cols; x++) {
        output.at<cv::Vec3b>(0, x) = input.at<cv::Vec3b>(0, x);
        output.at<cv::Vec3b>(input.rows - 1, x) = input.at<cv::Vec3b>(input.rows - 1, x);
    }
    for (int y = 0; y < input.rows; y++) {
        output.at<cv::Vec3b>(y, 0) = input.at<cv::Vec3b>(y, 0);
        output.at<cv::Vec3b>(y, input.cols - 1) = input.at<cv::Vec3b>(y, input.cols - 1);
    }
}

// ============================================================================
// Gaussian Blur (CPU)
// ============================================================================

void gaussianBlur(const cv::Mat& input, cv::Mat& output, int radius, float sigma) {
    output.create(input.size(), input.type());

    if (sigma <= 0.0f) {
        sigma = radius / 2.0f;
    }

    // Precompute Gaussian weights
    std::vector<float> weights((2 * radius + 1) * (2 * radius + 1));
    float weightSum = 0.0f;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            float w = gaussian(kx, ky, sigma);
            weights[(ky + radius) * (2 * radius + 1) + (kx + radius)] = w;
            weightSum += w;
        }
    }

    // Normalize weights
    for (auto& w : weights) {
        w /= weightSum;
    }

    // Apply blur
    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            float sumR = 0, sumG = 0, sumB = 0;

            for (int ky = -radius; ky <= radius; ky++) {
                for (int kx = -radius; kx <= radius; kx++) {
                    int ny = std::max(0, std::min(input.rows - 1, y + ky));
                    int nx = std::max(0, std::min(input.cols - 1, x + kx));

                    cv::Vec3b pixel = input.at<cv::Vec3b>(ny, nx);
                    float w = weights[(ky + radius) * (2 * radius + 1) + (kx + radius)];

                    sumR += pixel[0] * w;
                    sumG += pixel[1] * w;
                    sumB += pixel[2] * w;
                }
            }

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(sumR), clamp(sumG), clamp(sumB));
        }
    }
}

// ============================================================================
// Edge Detection (CPU - Sobel)
// ============================================================================

void edgeDetection(const cv::Mat& input, cv::Mat& output) {
    cv::Mat gray;
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_RGB2GRAY);
    } else {
        gray = input.clone();
    }

    output.create(gray.size(), CV_8UC1);

    float sobelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    float sobelY[3][3] = {
        {-1, -2, -1},
        { 0,  0,  0},
        { 1,  2,  1}
    };

    for (int y = 1; y < gray.rows - 1; y++) {
        for (int x = 1; x < gray.cols - 1; x++) {
            float gx = 0, gy = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    float pixel = gray.at<unsigned char>(y + ky, x + kx);
                    gx += pixel * sobelX[ky + 1][kx + 1];
                    gy += pixel * sobelY[ky + 1][kx + 1];
                }
            }

            float magnitude = std::sqrt(gx * gx + gy * gy);
            output.at<unsigned char>(y, x) = clamp(magnitude);
        }
    }

    // Set border to zero
    for (int x = 0; x < output.cols; x++) {
        output.at<unsigned char>(0, x) = 0;
        output.at<unsigned char>(output.rows - 1, x) = 0;
    }
    for (int y = 0; y < output.rows; y++) {
        output.at<unsigned char>(y, 0) = 0;
        output.at<unsigned char>(y, output.cols - 1) = 0;
    }
}

// ============================================================================
// LUT Color Grade (CPU)
// ============================================================================

void lutColorGrade(const cv::Mat& input, cv::Mat& output, const float* lut, int lutSize) {
    output.create(input.size(), input.type());

    auto lutIdx = [lutSize](int ri, int gi, int bi, int c) {
        return ((bi * lutSize + gi) * lutSize + ri) * 3 + c;
    };

    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);

            float r = pixel[0] / 255.0f * (lutSize - 1);
            float g = pixel[1] / 255.0f * (lutSize - 1);
            float b = pixel[2] / 255.0f * (lutSize - 1);

            int r0 = (int)r, g0 = (int)g, b0 = (int)b;
            int r1 = std::min(r0 + 1, lutSize - 1);
            int g1 = std::min(g0 + 1, lutSize - 1);
            int b1 = std::min(b0 + 1, lutSize - 1);

            float rf = r - r0, gf = g - g0, bf = b - b0;

            cv::Vec3b outPixel;
            for (int c = 0; c < 3; c++) {
                float c000 = lut[lutIdx(r0, g0, b0, c)];
                float c100 = lut[lutIdx(r1, g0, b0, c)];
                float c010 = lut[lutIdx(r0, g1, b0, c)];
                float c110 = lut[lutIdx(r1, g1, b0, c)];
                float c001 = lut[lutIdx(r0, g0, b1, c)];
                float c101 = lut[lutIdx(r1, g0, b1, c)];
                float c011 = lut[lutIdx(r0, g1, b1, c)];
                float c111 = lut[lutIdx(r1, g1, b1, c)];

                float c00 = c000 * (1 - rf) + c100 * rf;
                float c01 = c001 * (1 - rf) + c101 * rf;
                float c10 = c010 * (1 - rf) + c110 * rf;
                float c11 = c011 * (1 - rf) + c111 * rf;

                float cx0 = c00 * (1 - gf) + c10 * gf;
                float cx1 = c01 * (1 - gf) + c11 * gf;

                float result = cx0 * (1 - bf) + cx1 * bf;
                outPixel[c] = clamp(result * 255.0f);
            }

            output.at<cv::Vec3b>(y, x) = outPixel;
        }
    }
}

// ============================================================================
// Grayscale (CPU)
// ============================================================================

void grayscale(const cv::Mat& input, cv::Mat& output) {
    cv::cvtColor(input, output, cv::COLOR_RGB2GRAY);
}

// ============================================================================
// Sepia (CPU)
// ============================================================================

void sepia(const cv::Mat& input, cv::Mat& output, float intensity) {
    output.create(input.size(), input.type());

    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);

            float r = pixel[0];
            float g = pixel[1];
            float b = pixel[2];

            float newR = 0.393f * r + 0.769f * g + 0.189f * b;
            float newG = 0.349f * r + 0.686f * g + 0.168f * b;
            float newB = 0.272f * r + 0.534f * g + 0.131f * b;

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(
                clamp(r + (newR - r) * intensity),
                clamp(g + (newG - g) * intensity),
                clamp(b + (newB - b) * intensity)
            );
        }
    }
}

// ============================================================================
// Vignette (CPU)
// ============================================================================

void vignette(const cv::Mat& input, cv::Mat& output, float strength, float radius) {
    output.create(input.size(), input.type());

    float cx = input.cols / 2.0f;
    float cy = input.rows / 2.0f;

    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            float dx = (x - cx) / cx;
            float dy = (y - cy) / cy;
            float dist = std::sqrt(dx * dx + dy * dy);

            float vig = 1.0f - strength * std::pow(dist / radius, 2.0f);
            vig = std::max(0.0f, std::min(1.0f, vig));

            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);
            output.at<cv::Vec3b>(y, x) = cv::Vec3b(
                clamp(pixel[0] * vig),
                clamp(pixel[1] * vig),
                clamp(pixel[2] * vig)
            );
        }
    }
}

// ============================================================================
// Brightness/Contrast (CPU)
// ============================================================================

void brightnessContrast(const cv::Mat& input, cv::Mat& output, float brightness, float contrast) {
    output.create(input.size(), input.type());

    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);
            output.at<cv::Vec3b>(y, x) = cv::Vec3b(
                clamp((pixel[0] - 128.0f) * contrast + 128.0f + brightness),
                clamp((pixel[1] - 128.0f) * contrast + 128.0f + brightness),
                clamp((pixel[2] - 128.0f) * contrast + 128.0f + brightness)
            );
        }
    }
}

// ============================================================================
// Parallel Implementations (OpenMP)
// ============================================================================

namespace parallel {

void colorGrade(const cv::Mat& input, cv::Mat& output, const ColorGradeParams& params) {
    output.create(input.size(), input.type());

    #pragma omp parallel for collapse(2)
    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            cv::Vec3b pixel = input.at<cv::Vec3b>(y, x);

            float r = pixel[0] * params.brightness;
            float g = pixel[1] * params.brightness;
            float b = pixel[2] * params.brightness;

            r = (r - 128.0f) * params.contrast + 128.0f;
            g = (g - 128.0f) * params.contrast + 128.0f;
            b = (b - 128.0f) * params.contrast + 128.0f;

            float gray = 0.299f * r + 0.587f * g + 0.114f * b;
            r = gray + params.saturation * (r - gray);
            g = gray + params.saturation * (g - gray);
            b = gray + params.saturation * (b - gray);

            if (params.gamma != 1.0f) {
                float invGamma = 1.0f / params.gamma;
                r = std::pow(std::max(0.0f, std::min(r / 255.0f, 1.0f)), invGamma) * 255.0f;
                g = std::pow(std::max(0.0f, std::min(g / 255.0f, 1.0f)), invGamma) * 255.0f;
                b = std::pow(std::max(0.0f, std::min(b / 255.0f, 1.0f)), invGamma) * 255.0f;
            }

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(r), clamp(g), clamp(b));
        }
    }
}

void sharpen(const cv::Mat& input, cv::Mat& output, float strength) {
    output.create(input.size(), input.type());

    float kernel[3][3] = {
        { 0.0f, -1.0f,  0.0f},
        {-1.0f,  5.0f, -1.0f},
        { 0.0f, -1.0f,  0.0f}
    };

    #pragma omp parallel for collapse(2)
    for (int y = 1; y < input.rows - 1; y++) {
        for (int x = 1; x < input.cols - 1; x++) {
            cv::Vec3b original = input.at<cv::Vec3b>(y, x);
            float sumR = 0, sumG = 0, sumB = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    cv::Vec3b neighbor = input.at<cv::Vec3b>(y + ky, x + kx);
                    float w = kernel[ky + 1][kx + 1];
                    sumR += neighbor[0] * w;
                    sumG += neighbor[1] * w;
                    sumB += neighbor[2] * w;
                }
            }

            float r = original[0] + (sumR - original[0]) * strength;
            float g = original[1] + (sumG - original[1]) * strength;
            float b = original[2] + (sumB - original[2]) * strength;

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(r), clamp(g), clamp(b));
        }
    }

    // Copy borders (sequential, small region)
    for (int x = 0; x < input.cols; x++) {
        output.at<cv::Vec3b>(0, x) = input.at<cv::Vec3b>(0, x);
        output.at<cv::Vec3b>(input.rows - 1, x) = input.at<cv::Vec3b>(input.rows - 1, x);
    }
    for (int y = 0; y < input.rows; y++) {
        output.at<cv::Vec3b>(y, 0) = input.at<cv::Vec3b>(y, 0);
        output.at<cv::Vec3b>(y, input.cols - 1) = input.at<cv::Vec3b>(y, input.cols - 1);
    }
}

void gaussianBlur(const cv::Mat& input, cv::Mat& output, int radius, float sigma) {
    output.create(input.size(), input.type());

    if (sigma <= 0.0f) {
        sigma = radius / 2.0f;
    }

    std::vector<float> weights((2 * radius + 1) * (2 * radius + 1));
    float weightSum = 0.0f;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            float w = gaussian(kx, ky, sigma);
            weights[(ky + radius) * (2 * radius + 1) + (kx + radius)] = w;
            weightSum += w;
        }
    }

    for (auto& w : weights) {
        w /= weightSum;
    }

    #pragma omp parallel for collapse(2)
    for (int y = 0; y < input.rows; y++) {
        for (int x = 0; x < input.cols; x++) {
            float sumR = 0, sumG = 0, sumB = 0;

            for (int ky = -radius; ky <= radius; ky++) {
                for (int kx = -radius; kx <= radius; kx++) {
                    int ny = std::max(0, std::min(input.rows - 1, y + ky));
                    int nx = std::max(0, std::min(input.cols - 1, x + kx));

                    cv::Vec3b pixel = input.at<cv::Vec3b>(ny, nx);
                    float w = weights[(ky + radius) * (2 * radius + 1) + (kx + radius)];

                    sumR += pixel[0] * w;
                    sumG += pixel[1] * w;
                    sumB += pixel[2] * w;
                }
            }

            output.at<cv::Vec3b>(y, x) = cv::Vec3b(clamp(sumR), clamp(sumG), clamp(sumB));
        }
    }
}

void edgeDetection(const cv::Mat& input, cv::Mat& output) {
    cv::Mat gray;
    if (input.channels() == 3) {
        cv::cvtColor(input, gray, cv::COLOR_RGB2GRAY);
    } else {
        gray = input.clone();
    }

    output.create(gray.size(), CV_8UC1);
    output.setTo(0);

    float sobelX[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    float sobelY[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

    #pragma omp parallel for collapse(2)
    for (int y = 1; y < gray.rows - 1; y++) {
        for (int x = 1; x < gray.cols - 1; x++) {
            float gx = 0, gy = 0;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    float pixel = gray.at<unsigned char>(y + ky, x + kx);
                    gx += pixel * sobelX[ky + 1][kx + 1];
                    gy += pixel * sobelY[ky + 1][kx + 1];
                }
            }

            float magnitude = std::sqrt(gx * gx + gy * gy);
            output.at<unsigned char>(y, x) = clamp(magnitude);
        }
    }
}

} // namespace parallel

// ============================================================================
// Timer Implementation
// ============================================================================

Timer::Timer() : running_(false) {}

void Timer::start() {
    startTime_ = std::chrono::high_resolution_clock::now();
    running_ = true;
}

void Timer::stop() {
    endTime_ = std::chrono::high_resolution_clock::now();
    running_ = false;
}

double Timer::elapsedMs() const {
    auto end = running_ ? std::chrono::high_resolution_clock::now() : endTime_;
    return std::chrono::duration<double, std::milli>(end - startTime_).count();
}

void Timer::reset() {
    running_ = false;
}

// ============================================================================
// Benchmarks
// ============================================================================

double benchmarkColorGrade(const cv::Mat& input, int iterations) {
    cv::Mat output;
    ColorGradeParams params(1.2f, 1.1f, 1.1f);

    Timer timer;
    timer.start();

    for (int i = 0; i < iterations; i++) {
        colorGrade(input, output, params);
    }

    timer.stop();
    return timer.elapsedMs() / iterations;
}

double benchmarkSharpen(const cv::Mat& input, int iterations) {
    cv::Mat output;

    Timer timer;
    timer.start();

    for (int i = 0; i < iterations; i++) {
        sharpen(input, output, 0.5f);
    }

    timer.stop();
    return timer.elapsedMs() / iterations;
}

double benchmarkGaussianBlur(const cv::Mat& input, int iterations) {
    cv::Mat output;

    Timer timer;
    timer.start();

    for (int i = 0; i < iterations; i++) {
        gaussianBlur(input, output, 3, 1.5f);
    }

    timer.stop();
    return timer.elapsedMs() / iterations;
}

double benchmarkEdgeDetection(const cv::Mat& input, int iterations) {
    cv::Mat output;

    Timer timer;
    timer.start();

    for (int i = 0; i < iterations; i++) {
        edgeDetection(input, output);
    }

    timer.stop();
    return timer.elapsedMs() / iterations;
}

} // namespace cpu_filters
