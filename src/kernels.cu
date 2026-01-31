#include "kernels.cuh"
#include "utils.cuh"
#include <cmath>

// Constant memory for convolution kernels (optimized access)
__constant__ float c_sharpenKernel[9] = {
     0.0f, -1.0f,  0.0f,
    -1.0f,  5.0f, -1.0f,
     0.0f, -1.0f,  0.0f
};

__constant__ float c_sobelX[9] = {
    -1.0f, 0.0f, 1.0f,
    -2.0f, 0.0f, 2.0f,
    -1.0f, 0.0f, 1.0f
};

__constant__ float c_sobelY[9] = {
    -1.0f, -2.0f, -1.0f,
     0.0f,  0.0f,  0.0f,
     1.0f,  2.0f,  1.0f
};

// ============================================================================
// Color Grading Kernel
// ============================================================================

__global__ void colorGradeKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    ColorGradeParams params
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * channels;

    // Read RGB values
    float r = input[idx];
    float g = input[idx + 1];
    float b = input[idx + 2];

    // Apply brightness
    r *= params.brightness;
    g *= params.brightness;
    b *= params.brightness;

    // Apply contrast (around middle gray)
    r = (r - 128.0f) * params.contrast + 128.0f;
    g = (g - 128.0f) * params.contrast + 128.0f;
    b = (b - 128.0f) * params.contrast + 128.0f;

    // Apply saturation
    float gray = 0.299f * r + 0.587f * g + 0.114f * b;
    r = gray + params.saturation * (r - gray);
    g = gray + params.saturation * (g - gray);
    b = gray + params.saturation * (b - gray);

    // Apply gamma correction
    if (params.gamma != 1.0f) {
        float invGamma = 1.0f / params.gamma;
        r = powf(clampf(r / 255.0f, 0.0f, 1.0f), invGamma) * 255.0f;
        g = powf(clampf(g / 255.0f, 0.0f, 1.0f), invGamma) * 255.0f;
        b = powf(clampf(b / 255.0f, 0.0f, 1.0f), invGamma) * 255.0f;
    }

    // Clamp and write output
    output[idx] = clampuc(r);
    output[idx + 1] = clampuc(g);
    output[idx + 2] = clampuc(b);
}

// ============================================================================
// Sharpening Kernel (Using Shared Memory)
// ============================================================================

__global__ void sharpenKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float strength
) {
    // Shared memory for tile with halo (1 pixel border)
    __shared__ unsigned char tile[BLOCK_SIZE_Y + 2][BLOCK_SIZE_X + 2][3];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    // Load center pixel
    if (x < width && y < height) {
        int idx = (y * width + x) * channels;
        for (int c = 0; c < 3; c++) {
            tile[ty][tx][c] = input[idx + c];
        }
    }

    // Load halo pixels (border threads load extra)
    if (threadIdx.x == 0 && x > 0) {
        int idx = (y * width + (x - 1)) * channels;
        for (int c = 0; c < 3; c++) {
            tile[ty][0][c] = input[idx + c];
        }
    }
    if (threadIdx.x == blockDim.x - 1 && x < width - 1) {
        int idx = (y * width + (x + 1)) * channels;
        for (int c = 0; c < 3; c++) {
            tile[ty][BLOCK_SIZE_X + 1][c] = input[idx + c];
        }
    }
    if (threadIdx.y == 0 && y > 0) {
        int idx = ((y - 1) * width + x) * channels;
        for (int c = 0; c < 3; c++) {
            tile[0][tx][c] = input[idx + c];
        }
    }
    if (threadIdx.y == blockDim.y - 1 && y < height - 1) {
        int idx = ((y + 1) * width + x) * channels;
        for (int c = 0; c < 3; c++) {
            tile[BLOCK_SIZE_Y + 1][tx][c] = input[idx + c];
        }
    }

    __syncthreads();

    if (x >= width || y >= height) return;
    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
        // Border pixels: copy without sharpening
        int idx = (y * width + x) * channels;
        for (int c = 0; c < channels; c++) {
            output[idx + c] = input[idx + c];
        }
        return;
    }

    int outIdx = (y * width + x) * channels;

    // Apply sharpening convolution for each channel
    for (int c = 0; c < 3; c++) {
        float sum = 0.0f;
        int ki = 0;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                sum += tile[ty + ky][tx + kx][c] * c_sharpenKernel[ki++];
            }
        }

        // Blend original with sharpened based on strength
        float original = tile[ty][tx][c];
        float sharpened = original + (sum - original) * strength;
        output[outIdx + c] = clampuc(sharpened);
    }
}

// ============================================================================
// Gaussian Blur Kernel
// ============================================================================

__global__ void gaussianBlurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    int radius,
    float sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int outIdx = (y * width + x) * channels;

    // Calculate sigma if not provided
    if (sigma <= 0.0f) {
        sigma = radius / 2.0f;
    }

    float sigmaSq2 = 2.0f * sigma * sigma;
    float normFactor = 1.0f / (3.14159265f * sigmaSq2);

    // Apply Gaussian blur for each channel
    for (int c = 0; c < channels; c++) {
        float sum = 0.0f;
        float weightSum = 0.0f;

        for (int ky = -radius; ky <= radius; ky++) {
            for (int kx = -radius; kx <= radius; kx++) {
                int nx = clampi(x + kx, 0, width - 1);
                int ny = clampi(y + ky, 0, height - 1);

                float weight = normFactor * expf(-(kx * kx + ky * ky) / sigmaSq2);
                sum += input[(ny * width + nx) * channels + c] * weight;
                weightSum += weight;
            }
        }

        output[outIdx + c] = clampuc(sum / weightSum);
    }
}

// ============================================================================
// Edge Detection Kernel (Sobel)
// ============================================================================

__global__ void edgeDetectionKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels
) {
    // Shared memory for grayscale tile with halo
    __shared__ float tile[BLOCK_SIZE_Y + 2][BLOCK_SIZE_X + 2];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;

    // Convert to grayscale and load to shared memory
    if (x < width && y < height) {
        int idx = (y * width + x) * channels;
        tile[ty][tx] = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    }

    // Load halo (simplified - edge threads load neighbors)
    if (threadIdx.x == 0) {
        int nx = max(x - 1, 0);
        int idx = (y * width + nx) * channels;
        tile[ty][0] = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    }
    if (threadIdx.x == blockDim.x - 1) {
        int nx = min(x + 1, width - 1);
        int idx = (y * width + nx) * channels;
        tile[ty][tx + 1] = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    }
    if (threadIdx.y == 0) {
        int ny = max(y - 1, 0);
        int idx = (ny * width + x) * channels;
        tile[0][tx] = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    }
    if (threadIdx.y == blockDim.y - 1) {
        int ny = min(y + 1, height - 1);
        int idx = (ny * width + x) * channels;
        tile[ty + 1][tx] = 0.299f * input[idx] + 0.587f * input[idx + 1] + 0.114f * input[idx + 2];
    }

    __syncthreads();

    if (x >= width || y >= height) return;

    // Apply Sobel operators
    float gx = 0.0f, gy = 0.0f;
    int ki = 0;
    for (int ky = -1; ky <= 1; ky++) {
        for (int kx = -1; kx <= 1; kx++) {
            float pixel = tile[ty + ky][tx + kx];
            gx += pixel * c_sobelX[ki];
            gy += pixel * c_sobelY[ki];
            ki++;
        }
    }

    // Calculate gradient magnitude
    float magnitude = sqrtf(gx * gx + gy * gy);

    // Write output (grayscale edge map)
    output[y * width + x] = clampuc(magnitude);
}

// ============================================================================
// LUT Color Grading Kernel
// ============================================================================

__global__ void lutColorGradeKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    const float* lut,
    int lutSize
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * 3;

    // Normalize input to LUT space
    float r = input[idx] / 255.0f * (lutSize - 1);
    float g = input[idx + 1] / 255.0f * (lutSize - 1);
    float b = input[idx + 2] / 255.0f * (lutSize - 1);

    // Get integer and fractional parts for trilinear interpolation
    int r0 = (int)r, g0 = (int)g, b0 = (int)b;
    int r1 = min(r0 + 1, lutSize - 1);
    int g1 = min(g0 + 1, lutSize - 1);
    int b1 = min(b0 + 1, lutSize - 1);

    float rf = r - r0, gf = g - g0, bf = b - b0;

    // Trilinear interpolation
    auto lutIdx = [lutSize](int ri, int gi, int bi, int c) {
        return ((bi * lutSize + gi) * lutSize + ri) * 3 + c;
    };

    float outR = 0.0f, outG = 0.0f, outB = 0.0f;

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

        float c0 = c00 * (1 - gf) + c10 * gf;
        float c1 = c01 * (1 - gf) + c11 * gf;

        float result = c0 * (1 - bf) + c1 * bf;

        if (c == 0) outR = result;
        else if (c == 1) outG = result;
        else outB = result;
    }

    output[idx] = clampuc(outR * 255.0f);
    output[idx + 1] = clampuc(outG * 255.0f);
    output[idx + 2] = clampuc(outB * 255.0f);
}

// ============================================================================
// Brightness/Contrast Kernel
// ============================================================================

__global__ void brightnessContrastKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float brightness,
    float contrast
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * channels;

    for (int c = 0; c < channels; c++) {
        float pixel = input[idx + c];
        pixel = (pixel - 128.0f) * contrast + 128.0f + brightness;
        output[idx + c] = clampuc(pixel);
    }
}

// ============================================================================
// Grayscale Kernel
// ============================================================================

__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int inIdx = (y * width + x) * 3;
    int outIdx = y * width + x;

    // Luminosity method for grayscale
    float gray = 0.299f * input[inIdx] + 0.587f * input[inIdx + 1] + 0.114f * input[inIdx + 2];
    output[outIdx] = clampuc(gray);
}

// ============================================================================
// Sepia Kernel
// ============================================================================

__global__ void sepiaKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    float intensity
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * 3;

    float r = input[idx];
    float g = input[idx + 1];
    float b = input[idx + 2];

    // Sepia transformation matrix
    float newR = 0.393f * r + 0.769f * g + 0.189f * b;
    float newG = 0.349f * r + 0.686f * g + 0.168f * b;
    float newB = 0.272f * r + 0.534f * g + 0.131f * b;

    // Blend with original based on intensity
    output[idx] = clampuc(r + (newR - r) * intensity);
    output[idx + 1] = clampuc(g + (newG - g) * intensity);
    output[idx + 2] = clampuc(b + (newB - b) * intensity);
}

// ============================================================================
// Vignette Kernel
// ============================================================================

__global__ void vignetteKernel(
    const unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels,
    float strength,
    float radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * channels;

    // Calculate normalized distance from center
    float cx = width / 2.0f;
    float cy = height / 2.0f;
    float dx = (x - cx) / cx;
    float dy = (y - cy) / cy;
    float dist = sqrtf(dx * dx + dy * dy);

    // Calculate vignette factor
    float vignette = 1.0f - strength * powf(dist / radius, 2.0f);
    vignette = clampf(vignette, 0.0f, 1.0f);

    // Apply vignette
    for (int c = 0; c < channels; c++) {
        output[idx + c] = clampuc(input[idx + c] * vignette);
    }
}

// ============================================================================
// Host Wrapper Functions
// ============================================================================

cudaError_t applyColorGrade(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    const ColorGradeParams& params,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    colorGradeKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, channels, params);

    return cudaGetLastError();
}

cudaError_t applySharpen(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    float strength,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    sharpenKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, channels, strength);

    return cudaGetLastError();
}

cudaError_t applyGaussianBlur(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    int radius,
    float sigma,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    gaussianBlurKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, channels, radius, sigma);

    return cudaGetLastError();
}

cudaError_t applyEdgeDetection(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    edgeDetectionKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, channels);

    return cudaGetLastError();
}

cudaError_t applyLUTColorGrade(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    const float* d_lut,
    int lutSize,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    lutColorGradeKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, d_lut, lutSize);

    return cudaGetLastError();
}

cudaError_t applySepia(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    float intensity,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    sepiaKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, intensity);

    return cudaGetLastError();
}

cudaError_t applyVignette(
    const unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height,
    int channels,
    float strength,
    float radius,
    cudaStream_t stream
) {
    dim3 blockSize(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    vignetteKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, width, height, channels, strength, radius);

    return cudaGetLastError();
}
