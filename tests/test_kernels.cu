#include <iostream>
#include <cmath>
#include <cassert>
#include <vector>
#include <cuda_runtime.h>
#include "kernels.cuh"
#include "utils.cuh"

// Test image dimensions
const int TEST_WIDTH = 256;
const int TEST_HEIGHT = 256;
const int TEST_CHANNELS = 3;
const int TEST_SIZE = TEST_WIDTH * TEST_HEIGHT * TEST_CHANNELS;

// Test result tracking
int testsRun = 0;
int testsPassed = 0;

#define TEST_ASSERT(condition, message) \
    do { \
        testsRun++; \
        if (!(condition)) { \
            std::cerr << "FAILED: " << message << std::endl; \
        } else { \
            testsPassed++; \
            std::cout << "PASSED: " << message << std::endl; \
        } \
    } while(0)

// ============================================================================
// Test Utilities
// ============================================================================

void generateTestImage(unsigned char* data, int width, int height, int channels) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * channels;
            // Create gradient pattern
            data[idx] = static_cast<unsigned char>((x * 255) / width);      // R
            data[idx + 1] = static_cast<unsigned char>((y * 255) / height); // G
            data[idx + 2] = static_cast<unsigned char>(128);                // B
        }
    }
}

void generateSolidImage(unsigned char* data, int size, unsigned char value) {
    for (int i = 0; i < size; i++) {
        data[i] = value;
    }
}

float calculateMSE(const unsigned char* a, const unsigned char* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += diff * diff;
    }
    return static_cast<float>(sum / size);
}

bool imagesAreSimilar(const unsigned char* a, const unsigned char* b, int size, float threshold = 10.0f) {
    float mse = calculateMSE(a, b, size);
    return mse < threshold;
}

// ============================================================================
// Test: Color Grading Kernel
// ============================================================================

void testColorGradeKernel() {
    std::cout << "\n--- Testing Color Grade Kernel ---\n";

    // Allocate host memory
    std::vector<unsigned char> h_input(TEST_SIZE);
    std::vector<unsigned char> h_output(TEST_SIZE);

    // Generate test image
    generateTestImage(h_input.data(), TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);

    // Allocate device memory
    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, TEST_SIZE);

    // Copy input to device
    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test 1: Identity transformation (no change)
    ColorGradeParams identityParams(1.0f, 1.0f, 1.0f, 1.0f);
    cudaError_t err = applyColorGrade(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                                       TEST_CHANNELS, identityParams);
    TEST_ASSERT(err == cudaSuccess, "Color grade kernel launch (identity)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);
    TEST_ASSERT(imagesAreSimilar(h_input.data(), h_output.data(), TEST_SIZE, 1.0f),
                "Identity transformation preserves image");

    // Test 2: Brightness increase
    ColorGradeParams brightParams(1.5f, 1.0f, 1.0f, 1.0f);
    err = applyColorGrade(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                          TEST_CHANNELS, brightParams);
    TEST_ASSERT(err == cudaSuccess, "Color grade kernel launch (brightness)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);

    // Check that brightness increased (average pixel value should be higher)
    double avgInput = 0, avgOutput = 0;
    for (int i = 0; i < TEST_SIZE; i++) {
        avgInput += h_input[i];
        avgOutput += h_output[i];
    }
    TEST_ASSERT(avgOutput > avgInput, "Brightness increase raises average pixel value");

    // Test 3: Zero saturation (grayscale)
    ColorGradeParams grayParams(1.0f, 1.0f, 0.0f, 1.0f);
    err = applyColorGrade(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                          TEST_CHANNELS, grayParams);
    TEST_ASSERT(err == cudaSuccess, "Color grade kernel launch (zero saturation)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);

    // Check that R, G, B are equal (grayscale)
    bool isGrayscale = true;
    for (int i = 0; i < TEST_SIZE; i += 3) {
        if (h_output[i] != h_output[i + 1] || h_output[i + 1] != h_output[i + 2]) {
            // Allow small differences due to floating point
            int maxDiff = std::max({std::abs(h_output[i] - h_output[i + 1]),
                                   std::abs(h_output[i + 1] - h_output[i + 2]),
                                   std::abs(h_output[i] - h_output[i + 2])});
            if (maxDiff > 2) {
                isGrayscale = false;
                break;
            }
        }
    }
    TEST_ASSERT(isGrayscale, "Zero saturation produces grayscale image");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Sharpening Kernel
// ============================================================================

void testSharpenKernel() {
    std::cout << "\n--- Testing Sharpen Kernel ---\n";

    std::vector<unsigned char> h_input(TEST_SIZE);
    std::vector<unsigned char> h_output(TEST_SIZE);

    generateTestImage(h_input.data(), TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);

    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, TEST_SIZE);

    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test 1: Zero strength (no change)
    cudaError_t err = applySharpen(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                                    TEST_CHANNELS, 0.0f);
    TEST_ASSERT(err == cudaSuccess, "Sharpen kernel launch (zero strength)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);
    TEST_ASSERT(imagesAreSimilar(h_input.data(), h_output.data(), TEST_SIZE, 5.0f),
                "Zero strength sharpen preserves image");

    // Test 2: Normal sharpening
    err = applySharpen(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                       TEST_CHANNELS, 0.5f);
    TEST_ASSERT(err == cudaSuccess, "Sharpen kernel launch (normal)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);
    TEST_ASSERT(!imagesAreSimilar(h_input.data(), h_output.data(), TEST_SIZE, 1.0f),
                "Sharpening modifies the image");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Gaussian Blur Kernel
// ============================================================================

void testGaussianBlurKernel() {
    std::cout << "\n--- Testing Gaussian Blur Kernel ---\n";

    std::vector<unsigned char> h_input(TEST_SIZE);
    std::vector<unsigned char> h_output(TEST_SIZE);

    generateTestImage(h_input.data(), TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);

    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, TEST_SIZE);

    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test 1: Small radius blur
    cudaError_t err = applyGaussianBlur(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                                         TEST_CHANNELS, 1, 0.5f);
    TEST_ASSERT(err == cudaSuccess, "Gaussian blur kernel launch (radius 1)");

    // Test 2: Larger radius blur
    err = applyGaussianBlur(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                            TEST_CHANNELS, 5, 2.0f);
    TEST_ASSERT(err == cudaSuccess, "Gaussian blur kernel launch (radius 5)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);

    // Blur should smooth the image (reduce variance)
    double varInput = 0, varOutput = 0;
    double meanInput = 0, meanOutput = 0;

    for (int i = 0; i < TEST_SIZE; i++) {
        meanInput += h_input[i];
        meanOutput += h_output[i];
    }
    meanInput /= TEST_SIZE;
    meanOutput /= TEST_SIZE;

    for (int i = 0; i < TEST_SIZE; i++) {
        varInput += (h_input[i] - meanInput) * (h_input[i] - meanInput);
        varOutput += (h_output[i] - meanOutput) * (h_output[i] - meanOutput);
    }

    TEST_ASSERT(varOutput < varInput, "Blur reduces image variance");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Edge Detection Kernel
// ============================================================================

void testEdgeDetectionKernel() {
    std::cout << "\n--- Testing Edge Detection Kernel ---\n";

    std::vector<unsigned char> h_input(TEST_SIZE);
    int outputSize = TEST_WIDTH * TEST_HEIGHT;
    std::vector<unsigned char> h_output(outputSize);

    generateTestImage(h_input.data(), TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);

    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, outputSize);

    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test edge detection
    cudaError_t err = applyEdgeDetection(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                                          TEST_CHANNELS);
    TEST_ASSERT(err == cudaSuccess, "Edge detection kernel launch");

    cudaMemcpy(h_output.data(), d_output, outputSize, cudaMemcpyDeviceToHost);

    // Output should have edges detected (non-zero values at gradient boundaries)
    int nonZeroPixels = 0;
    for (int i = 0; i < outputSize; i++) {
        if (h_output[i] > 10) nonZeroPixels++;
    }
    TEST_ASSERT(nonZeroPixels > 0, "Edge detection produces non-zero output");

    // Test with solid image (should produce mostly zeros)
    generateSolidImage(h_input.data(), TEST_SIZE, 128);
    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    err = applyEdgeDetection(d_input, d_output, TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);
    TEST_ASSERT(err == cudaSuccess, "Edge detection on solid image");

    cudaMemcpy(h_output.data(), d_output, outputSize, cudaMemcpyDeviceToHost);

    // Solid image should have very few edges
    nonZeroPixels = 0;
    for (int i = 0; i < outputSize; i++) {
        if (h_output[i] > 5) nonZeroPixels++;
    }
    float percentNonZero = (100.0f * nonZeroPixels) / outputSize;
    TEST_ASSERT(percentNonZero < 5.0f, "Solid image has minimal edges");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Sepia Kernel
// ============================================================================

void testSepiaKernel() {
    std::cout << "\n--- Testing Sepia Kernel ---\n";

    std::vector<unsigned char> h_input(TEST_SIZE);
    std::vector<unsigned char> h_output(TEST_SIZE);

    generateTestImage(h_input.data(), TEST_WIDTH, TEST_HEIGHT, TEST_CHANNELS);

    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, TEST_SIZE);

    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test 1: Zero intensity (no change)
    cudaError_t err = applySepia(d_input, d_output, TEST_WIDTH, TEST_HEIGHT, 0.0f);
    TEST_ASSERT(err == cudaSuccess, "Sepia kernel launch (zero intensity)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);
    TEST_ASSERT(imagesAreSimilar(h_input.data(), h_output.data(), TEST_SIZE, 1.0f),
                "Zero intensity sepia preserves image");

    // Test 2: Full intensity sepia
    err = applySepia(d_input, d_output, TEST_WIDTH, TEST_HEIGHT, 1.0f);
    TEST_ASSERT(err == cudaSuccess, "Sepia kernel launch (full intensity)");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);

    // Sepia should have warm tones (R > G > B typically)
    int warmPixels = 0;
    for (int i = 0; i < TEST_SIZE; i += 3) {
        if (h_output[i] >= h_output[i + 2]) warmPixels++;  // R >= B
    }
    float percentWarm = (100.0f * warmPixels) / (TEST_SIZE / 3);
    TEST_ASSERT(percentWarm > 70.0f, "Sepia produces warm tones");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Vignette Kernel
// ============================================================================

void testVignetteKernel() {
    std::cout << "\n--- Testing Vignette Kernel ---\n";

    std::vector<unsigned char> h_input(TEST_SIZE);
    std::vector<unsigned char> h_output(TEST_SIZE);

    // Use solid white image for easier vignette testing
    generateSolidImage(h_input.data(), TEST_SIZE, 255);

    unsigned char* d_input;
    unsigned char* d_output;
    cudaMalloc(&d_input, TEST_SIZE);
    cudaMalloc(&d_output, TEST_SIZE);

    cudaMemcpy(d_input, h_input.data(), TEST_SIZE, cudaMemcpyHostToDevice);

    // Test vignette
    cudaError_t err = applyVignette(d_input, d_output, TEST_WIDTH, TEST_HEIGHT,
                                     TEST_CHANNELS, 0.5f, 1.0f);
    TEST_ASSERT(err == cudaSuccess, "Vignette kernel launch");

    cudaMemcpy(h_output.data(), d_output, TEST_SIZE, cudaMemcpyDeviceToHost);

    // Center should be brighter than corners
    int centerIdx = (TEST_HEIGHT / 2 * TEST_WIDTH + TEST_WIDTH / 2) * TEST_CHANNELS;
    int cornerIdx = 0;

    unsigned char centerBrightness = (h_output[centerIdx] + h_output[centerIdx + 1] + h_output[centerIdx + 2]) / 3;
    unsigned char cornerBrightness = (h_output[cornerIdx] + h_output[cornerIdx + 1] + h_output[cornerIdx + 2]) / 3;

    TEST_ASSERT(centerBrightness > cornerBrightness, "Vignette: center brighter than corner");

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
}

// ============================================================================
// Test: Memory Management
// ============================================================================

void testMemoryManagement() {
    std::cout << "\n--- Testing Memory Management ---\n";

    // Test CUDA memory allocation
    cuda_utils::CudaMemory<unsigned char> deviceMem(TEST_SIZE);
    TEST_ASSERT(deviceMem.get() != nullptr, "CudaMemory allocation");
    TEST_ASSERT(deviceMem.count() == TEST_SIZE, "CudaMemory size correct");

    // Test pinned memory
    cuda_utils::PinnedMemory<unsigned char> pinnedMem(TEST_SIZE);
    TEST_ASSERT(pinnedMem.get() != nullptr, "PinnedMemory allocation");

    // Test data transfer
    std::vector<unsigned char> hostData(TEST_SIZE, 42);
    cudaError_t err = deviceMem.copyFromHost(hostData.data(), TEST_SIZE);
    TEST_ASSERT(err == cudaSuccess, "Copy to device memory");

    std::vector<unsigned char> hostData2(TEST_SIZE, 0);
    err = deviceMem.copyToHost(hostData2.data(), TEST_SIZE);
    cudaDeviceSynchronize();
    TEST_ASSERT(err == cudaSuccess, "Copy from device memory");
    TEST_ASSERT(hostData2[0] == 42, "Data transfer correctness");
}

// ============================================================================
// Test: GPU Timer
// ============================================================================

void testGpuTimer() {
    std::cout << "\n--- Testing GPU Timer ---\n";

    cuda_utils::GpuTimer timer;

    // Allocate some memory and do work to measure
    unsigned char* d_mem;
    cudaMalloc(&d_mem, TEST_SIZE * 10);

    timer.start();

    // Do some GPU work
    cudaMemset(d_mem, 0, TEST_SIZE * 10);
    cudaDeviceSynchronize();

    timer.stop();

    float elapsed = timer.elapsedMs();
    TEST_ASSERT(elapsed >= 0.0f, "GPU timer returns positive value");
    TEST_ASSERT(elapsed < 10000.0f, "GPU timer returns reasonable value");

    cudaFree(d_mem);
}

// ============================================================================
// Test: Utility Functions
// ============================================================================

void testUtilityFunctions() {
    std::cout << "\n--- Testing Utility Functions ---\n";

    // Test device info
    TEST_ASSERT(cuda_utils::isCudaAvailable(), "CUDA is available");
    TEST_ASSERT(cuda_utils::getDeviceCount() > 0, "At least one CUDA device");

    std::string deviceInfo = cuda_utils::getDeviceInfo(0);
    TEST_ASSERT(!deviceInfo.empty(), "Device info not empty");
    TEST_ASSERT(deviceInfo.find("CUDA Device") != std::string::npos, "Device info contains device name");

    // Test memory queries
    size_t totalMem = cuda_utils::getTotalMemory(0);
    size_t freeMem = cuda_utils::getAvailableMemory(0);
    TEST_ASSERT(totalMem > 0, "Total memory > 0");
    TEST_ASSERT(freeMem > 0, "Free memory > 0");
    TEST_ASSERT(freeMem <= totalMem, "Free memory <= total memory");
}

// ============================================================================
// Main Test Runner
// ============================================================================

int main() {
    std::cout << "========================================\n";
    std::cout << "  CUDA Video Pro - Kernel Unit Tests   \n";
    std::cout << "========================================\n";

    // Check CUDA availability
    if (!cuda_utils::isCudaAvailable()) {
        std::cerr << "No CUDA device available. Tests cannot run." << std::endl;
        return 1;
    }

    std::cout << "\nUsing device: ";
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << prop.name << std::endl;

    // Run all tests
    testColorGradeKernel();
    testSharpenKernel();
    testGaussianBlurKernel();
    testEdgeDetectionKernel();
    testSepiaKernel();
    testVignetteKernel();
    testMemoryManagement();
    testGpuTimer();
    testUtilityFunctions();

    // Print summary
    std::cout << "\n========================================\n";
    std::cout << "Test Results: " << testsPassed << "/" << testsRun << " passed\n";
    std::cout << "========================================\n";

    return (testsPassed == testsRun) ? 0 : 1;
}
