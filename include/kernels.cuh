#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <cuda_runtime.h>
#include <cstdint>

// Block size for CUDA kernels (16x16 = 256 threads per block)
#define BLOCK_SIZE_X 16
#define BLOCK_SIZE_Y 16

// Maximum convolution kernel size
#define MAX_KERNEL_RADIUS 16
#define MAX_KERNEL_SIZE ((2 * MAX_KERNEL_RADIUS + 1) * (2 * MAX_KERNEL_RADIUS + 1))

// Color grading parameters structure
struct ColorGradeParams {
    float brightness;   // Multiplier (1.0 = no change)
    float contrast;     // Multiplier (1.0 = no change)
    float saturation;   // Multiplier (1.0 = no change)
    float gamma;        // Gamma correction (1.0 = no change)

    ColorGradeParams() : brightness(1.0f), contrast(1.0f), saturation(1.0f), gamma(1.0f) {}
    ColorGradeParams(float b, float c, float s, float g = 1.0f)
        : brightness(b), contrast(c), saturation(s), gamma(g) {}
};

// LUT structure for color grading (3D LUT)
struct LUT3D {
    float* data;        // RGB values stored as float3
    int size;           // Size of each dimension (typically 33 or 65)

    LUT3D() : data(nullptr), size(0) {}
};

// ============================================================================
// CUDA Kernel Declarations
// ============================================================================

/**
 * Color grading kernel - adjusts brightness, contrast, and saturation
 * @param input Input image data (RGB, 3 channels)
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param channels Number of channels (3 for RGB)
 * @param params Color grading parameters
 */
__global__ void colorGradeKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    ColorGradeParams params
);

/**
 * Sharpening kernel using unsharp masking
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param channels Number of channels
 * @param strength Sharpening strength (0.0 to 2.0)
 */
__global__ void sharpenKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float strength
);

/**
 * Gaussian blur kernel
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param channels Number of channels
 * @param radius Blur radius
 * @param sigma Gaussian sigma (calculated from radius if 0)
 */
__global__ void gaussianBlurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    int radius,
    float sigma
);

/**
 * Edge detection kernel using Sobel operator
 * @param input Input image data
 * @param output Output image data (grayscale)
 * @param width Image width
 * @param height Image height
 * @param channels Number of input channels
 */
__global__ void edgeDetectionKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels
);

/**
 * LUT-based color grading kernel
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param lut 3D LUT data
 * @param lutSize Size of each LUT dimension
 */
__global__ void lutColorGradeKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    const float* lut,
    int lutSize
);

/**
 * Brightness/contrast adjustment (simple version)
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param channels Number of channels
 * @param brightness Brightness adjustment (-255 to 255)
 * @param contrast Contrast multiplier
 */
__global__ void brightnessContrastKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float brightness,
    float contrast
);

/**
 * Grayscale conversion kernel
 * @param input Input RGB image
 * @param output Output grayscale image (single channel)
 * @param width Image width
 * @param height Image height
 */
__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
);

/**
 * Sepia tone effect kernel
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param intensity Effect intensity (0.0 to 1.0)
 */
__global__ void sepiaKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    float intensity
);

/**
 * Vignette effect kernel
 * @param input Input image data
 * @param output Output image data
 * @param width Image width
 * @param height Image height
 * @param channels Number of channels
 * @param strength Vignette strength (0.0 to 1.0)
 * @param radius Vignette radius (0.0 to 2.0)
 */
__global__ void vignetteKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float strength,
    float radius
);

// ============================================================================
// Host Wrapper Functions
// ============================================================================

/**
 * Apply color grading to an image
 */
cudaError_t applyColorGrade(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    const ColorGradeParams& params,
    cudaStream_t stream = 0
);

/**
 * Apply sharpening to an image
 */
cudaError_t applySharpen(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    float strength,
    cudaStream_t stream = 0
);

/**
 * Apply Gaussian blur to an image
 */
cudaError_t applyGaussianBlur(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    int radius,
    float sigma = 0.0f,
    cudaStream_t stream = 0
);

/**
 * Apply edge detection to an image
 */
cudaError_t applyEdgeDetection(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    cudaStream_t stream = 0
);

/**
 * Apply LUT color grading
 */
cudaError_t applyLUTColorGrade(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    const float* d_lut,
    int lutSize,
    cudaStream_t stream = 0
);

/**
 * Apply sepia effect
 */
cudaError_t applySepia(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    float intensity = 1.0f,
    cudaStream_t stream = 0
);

/**
 * Apply vignette effect
 */
cudaError_t applyVignette(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    float strength = 0.5f,
    float radius = 1.0f,
    cudaStream_t stream = 0
);

#endif // KERNELS_CUH
