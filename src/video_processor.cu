#include "video_processor.h"
#include "utils.cuh"
#include <iostream>
#include <chrono>

// ============================================================================
// VideoProcessor Implementation
// ============================================================================

VideoProcessor::VideoProcessor()
    : width_(0)
    , height_(0)
    , fps_(0.0)
    , totalFrames_(0)
    , channels_(3)
    , deviceId_(0)
    , initialized_(false)
    , numStreams_(2)
    , usePinnedMemory_(true)
    , d_input_(nullptr)
    , d_output_(nullptr)
    , d_temp_(nullptr)
    , bufferSize_(0)
    , h_pinned_(nullptr)
    , d_lut_(nullptr)
    , lutSize_(0)
{
}

VideoProcessor::~VideoProcessor() {
    freeBuffers();
    closeVideo();

    // Destroy CUDA streams
    for (auto& stream : streams_) {
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }
    streams_.clear();

    // Free LUT if loaded
    if (d_lut_) {
        cudaFree(d_lut_);
        d_lut_ = nullptr;
    }
}

bool VideoProcessor::initialize(int deviceId) {
    deviceId_ = deviceId;

    // Check if CUDA is available
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess || deviceCount == 0) {
        std::cerr << "No CUDA devices available" << std::endl;
        return false;
    }

    if (deviceId >= deviceCount) {
        std::cerr << "Invalid device ID: " << deviceId << std::endl;
        return false;
    }

    // Set the device
    CUDA_CHECK_BOOL(cudaSetDevice(deviceId));

    // Create CUDA streams
    streams_.resize(numStreams_);
    for (int i = 0; i < numStreams_; i++) {
        CUDA_CHECK_BOOL(cudaStreamCreate(&streams_[i]));
    }

    // Print device info
    std::cout << cuda_utils::getDeviceInfo(deviceId) << std::endl;

    initialized_ = true;
    return true;
}

bool VideoProcessor::openVideo(const std::string& inputPath) {
    if (!initialized_) {
        std::cerr << "VideoProcessor not initialized" << std::endl;
        return false;
    }

    capture_.open(inputPath);
    if (!capture_.isOpened()) {
        std::cerr << "Failed to open video: " << inputPath << std::endl;
        return false;
    }

    width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
    height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
    fps_ = capture_.get(cv::CAP_PROP_FPS);
    totalFrames_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_COUNT));

    std::cout << "Opened video: " << inputPath << std::endl;
    std::cout << "  Resolution: " << width_ << "x" << height_ << std::endl;
    std::cout << "  FPS: " << fps_ << std::endl;
    std::cout << "  Total frames: " << totalFrames_ << std::endl;

    // Allocate GPU buffers
    if (!allocateBuffers(width_, height_, channels_)) {
        return false;
    }

    return true;
}

void VideoProcessor::closeVideo() {
    if (capture_.isOpened()) {
        capture_.release();
    }
    if (writer_.isOpened()) {
        writer_.release();
    }
}

void VideoProcessor::addFilter(const FilterConfig& config) {
    filters_.push_back(config);
}

void VideoProcessor::clearFilters() {
    filters_.clear();
}

bool VideoProcessor::allocateBuffers(int width, int height, int channels) {
    freeBuffers();

    bufferSize_ = width * height * channels;

    CUDA_CHECK_BOOL(cudaMalloc(&d_input_, bufferSize_));
    CUDA_CHECK_BOOL(cudaMalloc(&d_output_, bufferSize_));
    CUDA_CHECK_BOOL(cudaMalloc(&d_temp_, bufferSize_));

    if (usePinnedMemory_) {
        CUDA_CHECK_BOOL(cudaMallocHost(&h_pinned_, bufferSize_));
    }

    return true;
}

void VideoProcessor::freeBuffers() {
    if (d_input_) { cudaFree(d_input_); d_input_ = nullptr; }
    if (d_output_) { cudaFree(d_output_); d_output_ = nullptr; }
    if (d_temp_) { cudaFree(d_temp_); d_temp_ = nullptr; }
    if (h_pinned_) { cudaFreeHost(h_pinned_); h_pinned_ = nullptr; }
    bufferSize_ = 0;
}

void VideoProcessor::uploadFrame(const cv::Mat& frame, cudaStream_t stream) {
    if (usePinnedMemory_ && h_pinned_) {
        memcpy(h_pinned_, frame.data, bufferSize_);
        cudaMemcpyAsync(d_input_, h_pinned_, bufferSize_, cudaMemcpyHostToDevice, stream);
    } else {
        cudaMemcpyAsync(d_input_, frame.data, bufferSize_, cudaMemcpyHostToDevice, stream);
    }
}

void VideoProcessor::downloadFrame(cv::Mat& frame, cudaStream_t stream) {
    if (usePinnedMemory_ && h_pinned_) {
        cudaMemcpyAsync(h_pinned_, d_output_, bufferSize_, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        memcpy(frame.data, h_pinned_, bufferSize_);
    } else {
        cudaMemcpyAsync(frame.data, d_output_, bufferSize_, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
}

bool VideoProcessor::applyFilters(cudaStream_t stream) {
    if (filters_.empty()) {
        // No filters, just copy input to output
        cudaMemcpyAsync(d_output_, d_input_, bufferSize_, cudaMemcpyDeviceToDevice, stream);
        return true;
    }

    unsigned char* currentInput = d_input_;
    unsigned char* currentOutput = d_output_;

    for (size_t i = 0; i < filters_.size(); i++) {
        const FilterConfig& filter = filters_[i];
        cudaError_t err = cudaSuccess;

        switch (filter.type) {
            case FilterType::COLOR_GRADE:
                err = applyColorGrade(currentInput, currentOutput, width_, height_,
                                     channels_, filter.colorGrade, stream);
                break;

            case FilterType::SHARPEN:
                err = applySharpen(currentInput, currentOutput, width_, height_,
                                  channels_, filter.sharpenStrength, stream);
                break;

            case FilterType::GAUSSIAN_BLUR:
                err = applyGaussianBlur(currentInput, currentOutput, width_, height_,
                                       channels_, filter.blurRadius, filter.blurSigma, stream);
                break;

            case FilterType::EDGE_DETECTION:
                err = applyEdgeDetection(currentInput, currentOutput, width_, height_,
                                        channels_, stream);
                break;

            case FilterType::LUT_COLOR_GRADE:
                if (d_lut_ && lutSize_ > 0) {
                    err = applyLUTColorGrade(currentInput, currentOutput, width_, height_,
                                            d_lut_, lutSize_, stream);
                }
                break;

            case FilterType::SEPIA:
                err = applySepia(currentInput, currentOutput, width_, height_,
                                filter.sepiaIntensity, stream);
                break;

            case FilterType::VIGNETTE:
                err = applyVignette(currentInput, currentOutput, width_, height_,
                                   channels_, filter.vignetteStrength, filter.vignetteRadius, stream);
                break;

            default:
                break;
        }

        if (err != cudaSuccess) {
            std::cerr << "Filter error: " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        // Swap buffers for next filter in chain
        if (i < filters_.size() - 1) {
            std::swap(currentInput, currentOutput);
            if (currentOutput == d_input_) {
                currentOutput = d_temp_;
            }
        }
    }

    // Make sure final output is in d_output_
    if (currentOutput != d_output_) {
        cudaMemcpyAsync(d_output_, currentOutput, bufferSize_, cudaMemcpyDeviceToDevice, stream);
    }

    return true;
}

bool VideoProcessor::processFrame(const cv::Mat& frame, cv::Mat& output) {
    if (!initialized_ || bufferSize_ == 0) {
        return false;
    }

    // Ensure output has correct size
    output.create(frame.rows, frame.cols, frame.type());

    cudaStream_t stream = streams_.empty() ? 0 : streams_[0];

    uploadFrame(frame, stream);
    if (!applyFilters(stream)) {
        return false;
    }
    downloadFrame(output, stream);

    return true;
}

int VideoProcessor::processBatch(const std::vector<cv::Mat>& frames, std::vector<cv::Mat>& outputs) {
    outputs.resize(frames.size());
    int processed = 0;

    for (size_t i = 0; i < frames.size(); i++) {
        if (processFrame(frames[i], outputs[i])) {
            processed++;
        }
    }

    return processed;
}

bool VideoProcessor::processVideo(const std::string& outputPath, ProgressCallback callback) {
    if (!capture_.isOpened()) {
        std::cerr << "No video opened" << std::endl;
        return false;
    }

    // Create video writer
    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    writer_.open(outputPath, fourcc, fps_, cv::Size(width_, height_));
    if (!writer_.isOpened()) {
        std::cerr << "Failed to create output video: " << outputPath << std::endl;
        return false;
    }

    cv::Mat frame, outputFrame;
    int frameCount = 0;
    auto startTime = std::chrono::high_resolution_clock::now();

    // Reset to beginning of video
    capture_.set(cv::CAP_PROP_POS_FRAMES, 0);

    while (capture_.read(frame)) {
        // Convert BGR to RGB if needed (OpenCV uses BGR)
        cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);

        if (!processFrame(frame, outputFrame)) {
            std::cerr << "Failed to process frame " << frameCount << std::endl;
            continue;
        }

        // Convert back to BGR for writing
        cv::cvtColor(outputFrame, outputFrame, cv::COLOR_RGB2BGR);
        writer_.write(outputFrame);

        frameCount++;

        if (callback) {
            callback(frameCount, totalFrames_, "Processing...");
        }

        // Update stats periodically
        if (frameCount % 30 == 0) {
            auto currentTime = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(currentTime - startTime).count();
            stats_.fps = frameCount / elapsed;
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    double totalTime = std::chrono::duration<double>(endTime - startTime).count();

    stats_.framesProcessed = frameCount;
    stats_.gpuTimeMs = totalTime * 1000.0;
    stats_.fps = frameCount / totalTime;

    writer_.release();

    std::cout << "Processing complete:" << std::endl;
    std::cout << "  Frames processed: " << frameCount << std::endl;
    std::cout << "  Total time: " << totalTime << " seconds" << std::endl;
    std::cout << "  Average FPS: " << stats_.fps << std::endl;

    return true;
}

ProcessingStats VideoProcessor::runBenchmark(int numFrames) {
    ProcessingStats benchStats;

    if (!capture_.isOpened()) {
        std::cerr << "No video opened for benchmark" << std::endl;
        return benchStats;
    }

    cv::Mat frame, outputFrame;
    capture_.set(cv::CAP_PROP_POS_FRAMES, 0);

    if (!capture_.read(frame)) {
        std::cerr << "Failed to read frame for benchmark" << std::endl;
        return benchStats;
    }

    cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
    outputFrame.create(frame.rows, frame.cols, frame.type());

    // Warm up
    for (int i = 0; i < 10; i++) {
        processFrame(frame, outputFrame);
    }
    cudaDeviceSynchronize();

    // GPU benchmark
    cuda_utils::GpuTimer gpuTimer;
    gpuTimer.start();

    for (int i = 0; i < numFrames; i++) {
        processFrame(frame, outputFrame);
    }
    cudaDeviceSynchronize();

    gpuTimer.stop();
    benchStats.gpuTimeMs = gpuTimer.elapsedMs();
    benchStats.framesProcessed = numFrames;
    benchStats.fps = numFrames / (benchStats.gpuTimeMs / 1000.0);

    std::cout << "GPU Benchmark Results:" << std::endl;
    std::cout << "  Frames: " << numFrames << std::endl;
    std::cout << "  Total time: " << benchStats.gpuTimeMs << " ms" << std::endl;
    std::cout << "  Per-frame time: " << benchStats.gpuTimeMs / numFrames << " ms" << std::endl;
    std::cout << "  FPS: " << benchStats.fps << std::endl;

    return benchStats;
}

bool VideoProcessor::loadLUT(const std::string& lutPath) {
    std::vector<float> lutData;
    if (!cuda_utils::loadCubeLUT(lutPath, lutData, lutSize_)) {
        std::cerr << "Failed to load LUT: " << lutPath << std::endl;
        return false;
    }

    // Free existing LUT
    if (d_lut_) {
        cudaFree(d_lut_);
    }

    // Allocate and upload LUT to GPU
    size_t lutBytes = lutData.size() * sizeof(float);
    CUDA_CHECK_BOOL(cudaMalloc(&d_lut_, lutBytes));
    CUDA_CHECK_BOOL(cudaMemcpy(d_lut_, lutData.data(), lutBytes, cudaMemcpyHostToDevice));

    std::cout << "Loaded LUT: " << lutPath << " (size: " << lutSize_ << ")" << std::endl;
    return true;
}

std::string VideoProcessor::getDeviceInfo() const {
    return cuda_utils::getDeviceInfo(deviceId_);
}

void VideoProcessor::setNumStreams(int numStreams) {
    if (numStreams < 1) numStreams = 1;
    if (numStreams > 16) numStreams = 16;
    numStreams_ = numStreams;
}

void VideoProcessor::usePinnedMemory(bool enable) {
    usePinnedMemory_ = enable;
}

// ============================================================================
// BatchProcessor Implementation
// ============================================================================

BatchProcessor::BatchProcessor() {
    processor_ = std::make_unique<VideoProcessor>();
}

BatchProcessor::~BatchProcessor() {
}

bool BatchProcessor::initialize(int deviceId) {
    return processor_->initialize(deviceId);
}

void BatchProcessor::addVideo(const std::string& inputPath, const std::string& outputPath) {
    jobs_.push_back({inputPath, outputPath});
}

void BatchProcessor::setFilters(const std::vector<FilterConfig>& filters) {
    filters_ = filters;
}

int BatchProcessor::processAll(ProgressCallback callback) {
    int successCount = 0;
    totalStats_ = ProcessingStats();

    for (size_t i = 0; i < jobs_.size(); i++) {
        const auto& job = jobs_[i];

        std::cout << "Processing video " << (i + 1) << "/" << jobs_.size()
                  << ": " << job.inputPath << std::endl;

        if (!processor_->openVideo(job.inputPath)) {
            std::cerr << "Failed to open: " << job.inputPath << std::endl;
            continue;
        }

        processor_->clearFilters();
        for (const auto& filter : filters_) {
            processor_->addFilter(filter);
        }

        auto videoCallback = [&](int current, int total, const std::string& status) {
            if (callback) {
                callback(current, total, job.inputPath + ": " + status);
            }
        };

        if (processor_->processVideo(job.outputPath, videoCallback)) {
            successCount++;
            const auto& stats = processor_->getStats();
            totalStats_.gpuTimeMs += stats.gpuTimeMs;
            totalStats_.framesProcessed += stats.framesProcessed;
        }

        processor_->closeVideo();
    }

    if (totalStats_.gpuTimeMs > 0) {
        totalStats_.fps = totalStats_.framesProcessed / (totalStats_.gpuTimeMs / 1000.0);
    }

    std::cout << "\nBatch processing complete:" << std::endl;
    std::cout << "  Videos processed: " << successCount << "/" << jobs_.size() << std::endl;
    std::cout << "  Total frames: " << totalStats_.framesProcessed << std::endl;
    std::cout << "  Total time: " << totalStats_.gpuTimeMs / 1000.0 << " seconds" << std::endl;

    return successCount;
}
