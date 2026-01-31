#ifndef UTILS_CUH
#define UTILS_CUH

#include <cuda_runtime.h>
#include <string>
#include <iostream>
#include <vector>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return error; \
        } \
    } while(0)

#define CUDA_CHECK_VOID(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return; \
        } \
    } while(0)

#define CUDA_CHECK_BOOL(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false; \
        } \
    } while(0)

// ============================================================================
// Device Helper Functions
// ============================================================================

/**
 * Clamp a value to the range [minVal, maxVal]
 */
__device__ __host__ inline float clampf(float val, float minVal, float maxVal) {
    return fminf(fmaxf(val, minVal), maxVal);
}

__device__ __host__ inline int clampi(int val, int minVal, int maxVal) {
    return min(max(val, minVal), maxVal);
}

__device__ __host__ inline unsigned char clampuc(float val) {
    return (unsigned char)clampf(val, 0.0f, 255.0f);
}

/**
 * Convert RGB to HSL
 */
__device__ __host__ inline void rgbToHsl(
    unsigned char r, unsigned char g, unsigned char b,
    float& h, float& s, float& l
) {
    float rf = r / 255.0f;
    float gf = g / 255.0f;
    float bf = b / 255.0f;

    float maxVal = fmaxf(rf, fmaxf(gf, bf));
    float minVal = fminf(rf, fminf(gf, bf));
    float delta = maxVal - minVal;

    l = (maxVal + minVal) / 2.0f;

    if (delta < 0.00001f) {
        h = 0.0f;
        s = 0.0f;
    } else {
        s = l > 0.5f ? delta / (2.0f - maxVal - minVal) : delta / (maxVal + minVal);

        if (maxVal == rf) {
            h = (gf - bf) / delta + (gf < bf ? 6.0f : 0.0f);
        } else if (maxVal == gf) {
            h = (bf - rf) / delta + 2.0f;
        } else {
            h = (rf - gf) / delta + 4.0f;
        }
        h /= 6.0f;
    }
}

/**
 * Helper function for HSL to RGB conversion
 */
__device__ __host__ inline float hueToRgb(float p, float q, float t) {
    if (t < 0.0f) t += 1.0f;
    if (t > 1.0f) t -= 1.0f;
    if (t < 1.0f / 6.0f) return p + (q - p) * 6.0f * t;
    if (t < 1.0f / 2.0f) return q;
    if (t < 2.0f / 3.0f) return p + (q - p) * (2.0f / 3.0f - t) * 6.0f;
    return p;
}

/**
 * Convert HSL to RGB
 */
__device__ __host__ inline void hslToRgb(
    float h, float s, float l,
    unsigned char& r, unsigned char& g, unsigned char& b
) {
    float rf, gf, bf;

    if (s < 0.00001f) {
        rf = gf = bf = l;
    } else {
        float q = l < 0.5f ? l * (1.0f + s) : l + s - l * s;
        float p = 2.0f * l - q;
        rf = hueToRgb(p, q, h + 1.0f / 3.0f);
        gf = hueToRgb(p, q, h);
        bf = hueToRgb(p, q, h - 1.0f / 3.0f);
    }

    r = (unsigned char)(rf * 255.0f);
    g = (unsigned char)(gf * 255.0f);
    b = (unsigned char)(bf * 255.0f);
}

/**
 * Calculate 2D Gaussian weight
 */
__device__ __host__ inline float gaussianWeight(int x, int y, float sigma) {
    float sigmaSq = sigma * sigma;
    return expf(-(x * x + y * y) / (2.0f * sigmaSq)) / (2.0f * 3.14159265f * sigmaSq);
}

// ============================================================================
// Host Utility Functions
// ============================================================================

namespace cuda_utils {

/**
 * Get CUDA device properties
 */
std::string getDeviceInfo(int deviceId = 0);

/**
 * Get number of available CUDA devices
 */
int getDeviceCount();

/**
 * Set the current CUDA device
 */
bool setDevice(int deviceId);

/**
 * Get the current CUDA device
 */
int getCurrentDevice();

/**
 * Check if CUDA is available
 */
bool isCudaAvailable();

/**
 * Get available GPU memory
 */
size_t getAvailableMemory(int deviceId = -1);

/**
 * Get total GPU memory
 */
size_t getTotalMemory(int deviceId = -1);

/**
 * Print device info to console
 */
void printDeviceInfo(int deviceId = 0);

/**
 * CUDA event timer for GPU timing
 */
class GpuTimer {
public:
    GpuTimer();
    ~GpuTimer();

    void start(cudaStream_t stream = 0);
    void stop(cudaStream_t stream = 0);
    float elapsedMs();

private:
    cudaEvent_t startEvent_;
    cudaEvent_t stopEvent_;
};

/**
 * RAII wrapper for CUDA memory
 */
template<typename T>
class CudaMemory {
public:
    CudaMemory() : ptr_(nullptr), size_(0) {}

    explicit CudaMemory(size_t count) : ptr_(nullptr), size_(count * sizeof(T)) {
        if (size_ > 0) {
            cudaMalloc(&ptr_, size_);
        }
    }

    ~CudaMemory() {
        free();
    }

    // Move constructor
    CudaMemory(CudaMemory&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    // Move assignment
    CudaMemory& operator=(CudaMemory&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    // Disable copy
    CudaMemory(const CudaMemory&) = delete;
    CudaMemory& operator=(const CudaMemory&) = delete;

    bool allocate(size_t count) {
        free();
        size_ = count * sizeof(T);
        return cudaMalloc(&ptr_, size_) == cudaSuccess;
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t size() const { return size_; }
    size_t count() const { return size_ / sizeof(T); }

    cudaError_t copyFromHost(const T* host, size_t count, cudaStream_t stream = 0) {
        return cudaMemcpyAsync(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    }

    cudaError_t copyToHost(T* host, size_t count, cudaStream_t stream = 0) {
        return cudaMemcpyAsync(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
    }

private:
    T* ptr_;
    size_t size_;
};

/**
 * RAII wrapper for pinned memory
 */
template<typename T>
class PinnedMemory {
public:
    PinnedMemory() : ptr_(nullptr), size_(0) {}

    explicit PinnedMemory(size_t count) : ptr_(nullptr), size_(count * sizeof(T)) {
        if (size_ > 0) {
            cudaMallocHost(&ptr_, size_);
        }
    }

    ~PinnedMemory() {
        free();
    }

    // Move constructor
    PinnedMemory(PinnedMemory&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    // Move assignment
    PinnedMemory& operator=(PinnedMemory&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    // Disable copy
    PinnedMemory(const PinnedMemory&) = delete;
    PinnedMemory& operator=(const PinnedMemory&) = delete;

    bool allocate(size_t count) {
        free();
        size_ = count * sizeof(T);
        return cudaMallocHost(&ptr_, size_) == cudaSuccess;
    }

    void free() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t size() const { return size_; }
    size_t count() const { return size_ / sizeof(T); }

private:
    T* ptr_;
    size_t size_;
};

/**
 * RAII wrapper for CUDA streams
 */
class CudaStream {
public:
    CudaStream() : stream_(nullptr) {
        cudaStreamCreate(&stream_);
    }

    ~CudaStream() {
        if (stream_) {
            cudaStreamDestroy(stream_);
        }
    }

    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
        other.stream_ = nullptr;
    }

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            if (stream_) {
                cudaStreamDestroy(stream_);
            }
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    // Disable copy
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() { return stream_; }
    operator cudaStream_t() { return stream_; }

    void synchronize() {
        cudaStreamSynchronize(stream_);
    }

private:
    cudaStream_t stream_;
};

/**
 * Load .cube LUT file
 * @param filename Path to .cube file
 * @param lutData Output LUT data (RGB floats)
 * @param lutSize Output LUT size per dimension
 * @return true if successful
 */
bool loadCubeLUT(const std::string& filename, std::vector<float>& lutData, int& lutSize);

/**
 * Calculate optimal block/grid size for a kernel
 */
void calculateGridSize(int width, int height, dim3& gridSize, dim3& blockSize);

} // namespace cuda_utils

#endif // UTILS_CUH
