#include "utils.cuh"
#include <fstream>
#include <sstream>
#include <algorithm>

namespace cuda_utils {

std::string getDeviceInfo(int deviceId) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, deviceId);

    if (err != cudaSuccess) {
        return "Failed to get device properties";
    }

    std::stringstream ss;
    ss << "CUDA Device " << deviceId << ": " << prop.name << "\n";
    ss << "  Compute Capability: " << prop.major << "." << prop.minor << "\n";
    ss << "  Total Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
    ss << "  Shared Memory per Block: " << (prop.sharedMemPerBlock / 1024) << " KB\n";
    ss << "  Max Threads per Block: " << prop.maxThreadsPerBlock << "\n";
    ss << "  Max Block Dimensions: [" << prop.maxThreadsDim[0] << ", "
       << prop.maxThreadsDim[1] << ", " << prop.maxThreadsDim[2] << "]\n";
    ss << "  Max Grid Dimensions: [" << prop.maxGridSize[0] << ", "
       << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << "]\n";
    ss << "  Warp Size: " << prop.warpSize << "\n";
    ss << "  Memory Clock Rate: " << (prop.memoryClockRate / 1000) << " MHz\n";
    ss << "  Memory Bus Width: " << prop.memoryBusWidth << " bits\n";
    ss << "  L2 Cache Size: " << (prop.l2CacheSize / 1024) << " KB\n";
    ss << "  Multi-Processor Count: " << prop.multiProcessorCount << "\n";

    return ss.str();
}

int getDeviceCount() {
    int count = 0;
    cudaGetDeviceCount(&count);
    return count;
}

bool setDevice(int deviceId) {
    return cudaSetDevice(deviceId) == cudaSuccess;
}

int getCurrentDevice() {
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    return deviceId;
}

bool isCudaAvailable() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

size_t getAvailableMemory(int deviceId) {
    if (deviceId >= 0) {
        cudaSetDevice(deviceId);
    }

    size_t free, total;
    cudaMemGetInfo(&free, &total);
    return free;
}

size_t getTotalMemory(int deviceId) {
    if (deviceId >= 0) {
        cudaSetDevice(deviceId);
    }

    size_t free, total;
    cudaMemGetInfo(&free, &total);
    return total;
}

void printDeviceInfo(int deviceId) {
    std::cout << getDeviceInfo(deviceId) << std::endl;
}

// ============================================================================
// GpuTimer Implementation
// ============================================================================

GpuTimer::GpuTimer() {
    cudaEventCreate(&startEvent_);
    cudaEventCreate(&stopEvent_);
}

GpuTimer::~GpuTimer() {
    cudaEventDestroy(startEvent_);
    cudaEventDestroy(stopEvent_);
}

void GpuTimer::start(cudaStream_t stream) {
    cudaEventRecord(startEvent_, stream);
}

void GpuTimer::stop(cudaStream_t stream) {
    cudaEventRecord(stopEvent_, stream);
    cudaEventSynchronize(stopEvent_);
}

float GpuTimer::elapsedMs() {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, startEvent_, stopEvent_);
    return ms;
}

// ============================================================================
// LUT Loading
// ============================================================================

bool loadCubeLUT(const std::string& filename, std::vector<float>& lutData, int& lutSize) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open LUT file: " << filename << std::endl;
        return false;
    }

    lutSize = 0;
    std::vector<float> tempData;
    std::string line;

    while (std::getline(file, line)) {
        // Skip empty lines and comments
        if (line.empty() || line[0] == '#') continue;

        // Parse LUT_3D_SIZE
        if (line.find("LUT_3D_SIZE") != std::string::npos) {
            std::istringstream iss(line);
            std::string key;
            iss >> key >> lutSize;
            continue;
        }

        // Skip other metadata lines
        if (line.find("TITLE") != std::string::npos ||
            line.find("DOMAIN") != std::string::npos) {
            continue;
        }

        // Parse RGB values
        std::istringstream iss(line);
        float r, g, b;
        if (iss >> r >> g >> b) {
            tempData.push_back(r);
            tempData.push_back(g);
            tempData.push_back(b);
        }
    }

    file.close();

    if (lutSize == 0) {
        // Try to infer size from data
        int numEntries = tempData.size() / 3;
        lutSize = static_cast<int>(std::cbrt(numEntries) + 0.5);
    }

    int expectedSize = lutSize * lutSize * lutSize * 3;
    if (static_cast<int>(tempData.size()) != expectedSize) {
        std::cerr << "LUT size mismatch. Expected " << expectedSize
                  << " values, got " << tempData.size() << std::endl;
        return false;
    }

    lutData = std::move(tempData);
    return true;
}

// ============================================================================
// Grid/Block Size Calculation
// ============================================================================

void calculateGridSize(int width, int height, dim3& gridSize, dim3& blockSize) {
    blockSize = dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    gridSize = dim3(
        (width + blockSize.x - 1) / blockSize.x,
        (height + blockSize.y - 1) / blockSize.y
    );
}

} // namespace cuda_utils
