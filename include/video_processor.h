#ifndef VIDEO_PROCESSOR_H
#define VIDEO_PROCESSOR_H

#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include "kernels.cuh"

// Filter types enumeration
enum class FilterType {
    NONE,
    COLOR_GRADE,
    SHARPEN,
    GAUSSIAN_BLUR,
    EDGE_DETECTION,
    LUT_COLOR_GRADE,
    GRAYSCALE,
    SEPIA,
    VIGNETTE
};

// Filter configuration structure
struct FilterConfig {
    FilterType type;

    // Color grading parameters
    ColorGradeParams colorGrade;

    // Sharpen parameters
    float sharpenStrength;

    // Blur parameters
    int blurRadius;
    float blurSigma;

    // Sepia parameters
    float sepiaIntensity;

    // Vignette parameters
    float vignetteStrength;
    float vignetteRadius;

    // LUT file path
    std::string lutFile;

    FilterConfig()
        : type(FilterType::NONE)
        , sharpenStrength(0.5f)
        , blurRadius(3)
        , blurSigma(0.0f)
        , sepiaIntensity(1.0f)
        , vignetteStrength(0.5f)
        , vignetteRadius(1.0f)
    {}
};

// Processing statistics
struct ProcessingStats {
    double gpuTimeMs;
    double cpuTimeMs;
    double dataTransferTimeMs;
    int framesProcessed;
    double fps;

    ProcessingStats()
        : gpuTimeMs(0.0)
        , cpuTimeMs(0.0)
        , dataTransferTimeMs(0.0)
        , framesProcessed(0)
        , fps(0.0)
    {}
};

// Progress callback type
using ProgressCallback = std::function<void(int current, int total, const std::string& status)>;

/**
 * GPU-accelerated video processor class
 */
class VideoProcessor {
public:
    VideoProcessor();
    ~VideoProcessor();

    // Disable copy
    VideoProcessor(const VideoProcessor&) = delete;
    VideoProcessor& operator=(const VideoProcessor&) = delete;

    /**
     * Initialize the video processor with device selection
     * @param deviceId CUDA device ID (default 0)
     * @return true if initialization successful
     */
    bool initialize(int deviceId = 0);

    /**
     * Open a video file for processing
     * @param inputPath Path to input video file
     * @return true if video opened successfully
     */
    bool openVideo(const std::string& inputPath);

    /**
     * Close the current video
     */
    void closeVideo();

    /**
     * Get video properties
     */
    int getWidth() const { return width_; }
    int getHeight() const { return height_; }
    double getFps() const { return fps_; }
    int getTotalFrames() const { return totalFrames_; }

    /**
     * Add a filter to the processing pipeline
     * @param config Filter configuration
     */
    void addFilter(const FilterConfig& config);

    /**
     * Clear all filters from the pipeline
     */
    void clearFilters();

    /**
     * Process entire video with configured filters
     * @param outputPath Path for output video
     * @param callback Optional progress callback
     * @return true if processing completed successfully
     */
    bool processVideo(const std::string& outputPath, ProgressCallback callback = nullptr);

    /**
     * Process a single frame
     * @param frame Input frame (CV_8UC3)
     * @param output Output frame
     * @return true if processing successful
     */
    bool processFrame(const cv::Mat& frame, cv::Mat& output);

    /**
     * Process batch of frames
     * @param frames Input frames
     * @param outputs Output frames
     * @return Number of frames processed successfully
     */
    int processBatch(const std::vector<cv::Mat>& frames, std::vector<cv::Mat>& outputs);

    /**
     * Run benchmark comparing GPU vs CPU
     * @param numFrames Number of frames to benchmark
     * @return Processing statistics
     */
    ProcessingStats runBenchmark(int numFrames = 100);

    /**
     * Get last processing statistics
     */
    const ProcessingStats& getStats() const { return stats_; }

    /**
     * Load a 3D LUT file (.cube format)
     * @param lutPath Path to LUT file
     * @return true if LUT loaded successfully
     */
    bool loadLUT(const std::string& lutPath);

    /**
     * Get CUDA device info string
     */
    std::string getDeviceInfo() const;

    /**
     * Set number of CUDA streams for async processing
     */
    void setNumStreams(int numStreams);

    /**
     * Enable/disable pinned memory for faster transfers
     */
    void usePinnedMemory(bool enable);

private:
    // Video capture/writer
    cv::VideoCapture capture_;
    cv::VideoWriter writer_;

    // Video properties
    int width_;
    int height_;
    double fps_;
    int totalFrames_;
    int channels_;

    // CUDA resources
    int deviceId_;
    bool initialized_;
    std::vector<cudaStream_t> streams_;
    int numStreams_;
    bool usePinnedMemory_;

    // GPU memory buffers
    unsigned char* d_input_;
    unsigned char* d_output_;
    unsigned char* d_temp_;
    size_t bufferSize_;

    // Pinned host memory
    unsigned char* h_pinned_;

    // LUT data
    float* d_lut_;
    int lutSize_;

    // Filter pipeline
    std::vector<FilterConfig> filters_;

    // Statistics
    ProcessingStats stats_;

    // Internal methods
    bool allocateBuffers(int width, int height, int channels);
    void freeBuffers();
    bool applyFilters(cudaStream_t stream = 0);
    void uploadFrame(const cv::Mat& frame, cudaStream_t stream = 0);
    void downloadFrame(cv::Mat& frame, cudaStream_t stream = 0);
};

/**
 * Batch processor for multiple video files
 */
class BatchProcessor {
public:
    BatchProcessor();
    ~BatchProcessor();

    /**
     * Initialize batch processor
     * @param deviceId CUDA device ID
     * @return true if initialization successful
     */
    bool initialize(int deviceId = 0);

    /**
     * Add video to batch queue
     * @param inputPath Input video path
     * @param outputPath Output video path
     */
    void addVideo(const std::string& inputPath, const std::string& outputPath);

    /**
     * Set filters for all videos in batch
     */
    void setFilters(const std::vector<FilterConfig>& filters);

    /**
     * Process all videos in batch
     * @param callback Progress callback
     * @return Number of videos processed successfully
     */
    int processAll(ProgressCallback callback = nullptr);

    /**
     * Get total processing statistics
     */
    const ProcessingStats& getTotalStats() const { return totalStats_; }

private:
    struct VideoJob {
        std::string inputPath;
        std::string outputPath;
    };

    std::vector<VideoJob> jobs_;
    std::vector<FilterConfig> filters_;
    ProcessingStats totalStats_;
    std::unique_ptr<VideoProcessor> processor_;
};

#endif // VIDEO_PROCESSOR_H
