#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include "video_processor.h"
#include "cpu_filters.h"
#include "utils.cuh"

namespace fs = std::filesystem;

// ============================================================================
// Command Line Argument Parser
// ============================================================================

struct Arguments {
    std::string inputPath;
    std::string outputPath;
    std::string inputDir;
    std::string outputDir;
    std::string lutFile;

    bool batch = false;
    bool benchmark = false;
    bool compareCpu = false;
    bool showHelp = false;
    bool listDevices = false;

    int deviceId = 0;
    int benchmarkFrames = 100;

    std::vector<FilterConfig> filters;

    // Preset handling
    std::string preset;
};

void printUsage(const char* programName) {
    std::cout << "CUDA Video Pro - GPU-Accelerated Video Processing\n\n";
    std::cout << "Usage: " << programName << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --input, -i <file>      Input video file\n";
    std::cout << "  --output, -o <file>     Output video file\n";
    std::cout << "  --batch                 Batch processing mode\n";
    std::cout << "  --input-dir <dir>       Input directory for batch processing\n";
    std::cout << "  --output-dir <dir>      Output directory for batch processing\n";
    std::cout << "\nFilters:\n";
    std::cout << "  --filter <type>         Add filter (colorgrade, sharpen, blur, edge, sepia, vignette)\n";
    std::cout << "  --brightness <value>    Brightness multiplier (default: 1.0)\n";
    std::cout << "  --contrast <value>      Contrast multiplier (default: 1.0)\n";
    std::cout << "  --saturation <value>    Saturation multiplier (default: 1.0)\n";
    std::cout << "  --gamma <value>         Gamma correction (default: 1.0)\n";
    std::cout << "  --strength <value>      Filter strength for sharpen/sepia (default: 0.5)\n";
    std::cout << "  --radius <value>        Blur radius (default: 3)\n";
    std::cout << "  --lut <file>            LUT file for color grading (.cube)\n";
    std::cout << "\nPresets:\n";
    std::cout << "  --preset <name>         Use preset (cinematic, instagram, tiktok, vintage)\n";
    std::cout << "\nBenchmark:\n";
    std::cout << "  --benchmark             Run performance benchmark\n";
    std::cout << "  --compare-cpu           Compare GPU vs CPU performance\n";
    std::cout << "  --frames <n>            Number of frames for benchmark (default: 100)\n";
    std::cout << "\nDevice:\n";
    std::cout << "  --device <id>           CUDA device ID (default: 0)\n";
    std::cout << "  --list-devices          List available CUDA devices\n";
    std::cout << "\nHelp:\n";
    std::cout << "  --help, -h              Show this help message\n";
    std::cout << "\nExamples:\n";
    std::cout << "  " << programName << " -i input.mp4 -o output.mp4 --filter colorgrade --brightness 1.2\n";
    std::cout << "  " << programName << " -i input.mp4 -o output.mp4 --preset cinematic\n";
    std::cout << "  " << programName << " --batch --input-dir ./videos --output-dir ./processed --filter sharpen\n";
    std::cout << "  " << programName << " -i input.mp4 --benchmark --compare-cpu\n";
}

FilterConfig createColorGradeFilter(float brightness = 1.0f, float contrast = 1.0f,
                                    float saturation = 1.0f, float gamma = 1.0f) {
    FilterConfig config;
    config.type = FilterType::COLOR_GRADE;
    config.colorGrade = ColorGradeParams(brightness, contrast, saturation, gamma);
    return config;
}

FilterConfig createSharpenFilter(float strength = 0.5f) {
    FilterConfig config;
    config.type = FilterType::SHARPEN;
    config.sharpenStrength = strength;
    return config;
}

FilterConfig createBlurFilter(int radius = 3, float sigma = 0.0f) {
    FilterConfig config;
    config.type = FilterType::GAUSSIAN_BLUR;
    config.blurRadius = radius;
    config.blurSigma = sigma;
    return config;
}

FilterConfig createSepiaFilter(float intensity = 1.0f) {
    FilterConfig config;
    config.type = FilterType::SEPIA;
    config.sepiaIntensity = intensity;
    return config;
}

FilterConfig createVignetteFilter(float strength = 0.5f, float radius = 1.0f) {
    FilterConfig config;
    config.type = FilterType::VIGNETTE;
    config.vignetteStrength = strength;
    config.vignetteRadius = radius;
    return config;
}

FilterConfig createEdgeDetectionFilter() {
    FilterConfig config;
    config.type = FilterType::EDGE_DETECTION;
    return config;
}

void applyPreset(Arguments& args) {
    if (args.preset == "cinematic") {
        args.filters.push_back(createColorGradeFilter(0.95f, 1.15f, 0.9f, 1.1f));
        args.filters.push_back(createVignetteFilter(0.3f, 1.2f));
    } else if (args.preset == "instagram") {
        args.filters.push_back(createColorGradeFilter(1.1f, 1.2f, 1.3f, 1.0f));
        args.filters.push_back(createSharpenFilter(0.3f));
    } else if (args.preset == "tiktok") {
        args.filters.push_back(createColorGradeFilter(1.15f, 1.1f, 1.25f, 0.95f));
        args.filters.push_back(createSharpenFilter(0.4f));
    } else if (args.preset == "vintage") {
        args.filters.push_back(createSepiaFilter(0.4f));
        args.filters.push_back(createColorGradeFilter(1.0f, 0.9f, 0.8f, 1.1f));
        args.filters.push_back(createVignetteFilter(0.4f, 1.0f));
    } else {
        std::cerr << "Unknown preset: " << args.preset << std::endl;
    }
}

Arguments parseArguments(int argc, char* argv[]) {
    Arguments args;

    // Current filter being configured
    FilterConfig currentFilter;
    bool hasCurrentFilter = false;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            args.showHelp = true;
        } else if (arg == "--input" || arg == "-i") {
            if (i + 1 < argc) args.inputPath = argv[++i];
        } else if (arg == "--output" || arg == "-o") {
            if (i + 1 < argc) args.outputPath = argv[++i];
        } else if (arg == "--batch") {
            args.batch = true;
        } else if (arg == "--input-dir") {
            if (i + 1 < argc) args.inputDir = argv[++i];
        } else if (arg == "--output-dir") {
            if (i + 1 < argc) args.outputDir = argv[++i];
        } else if (arg == "--benchmark") {
            args.benchmark = true;
        } else if (arg == "--compare-cpu") {
            args.compareCpu = true;
        } else if (arg == "--frames") {
            if (i + 1 < argc) args.benchmarkFrames = std::stoi(argv[++i]);
        } else if (arg == "--device") {
            if (i + 1 < argc) args.deviceId = std::stoi(argv[++i]);
        } else if (arg == "--list-devices") {
            args.listDevices = true;
        } else if (arg == "--preset") {
            if (i + 1 < argc) args.preset = argv[++i];
        } else if (arg == "--lut") {
            if (i + 1 < argc) args.lutFile = argv[++i];
        } else if (arg == "--filter") {
            // Save previous filter if any
            if (hasCurrentFilter) {
                args.filters.push_back(currentFilter);
            }

            if (i + 1 < argc) {
                std::string filterType = argv[++i];
                if (filterType == "colorgrade") {
                    currentFilter = createColorGradeFilter();
                } else if (filterType == "sharpen") {
                    currentFilter = createSharpenFilter();
                } else if (filterType == "blur") {
                    currentFilter = createBlurFilter();
                } else if (filterType == "edge") {
                    currentFilter = createEdgeDetectionFilter();
                } else if (filterType == "sepia") {
                    currentFilter = createSepiaFilter();
                } else if (filterType == "vignette") {
                    currentFilter = createVignetteFilter();
                } else {
                    std::cerr << "Unknown filter type: " << filterType << std::endl;
                    hasCurrentFilter = false;
                    continue;
                }
                hasCurrentFilter = true;
            }
        } else if (arg == "--brightness") {
            if (i + 1 < argc && hasCurrentFilter) {
                currentFilter.colorGrade.brightness = std::stof(argv[++i]);
            }
        } else if (arg == "--contrast") {
            if (i + 1 < argc && hasCurrentFilter) {
                currentFilter.colorGrade.contrast = std::stof(argv[++i]);
            }
        } else if (arg == "--saturation") {
            if (i + 1 < argc && hasCurrentFilter) {
                currentFilter.colorGrade.saturation = std::stof(argv[++i]);
            }
        } else if (arg == "--gamma") {
            if (i + 1 < argc && hasCurrentFilter) {
                currentFilter.colorGrade.gamma = std::stof(argv[++i]);
            }
        } else if (arg == "--strength") {
            if (i + 1 < argc && hasCurrentFilter) {
                float strength = std::stof(argv[++i]);
                currentFilter.sharpenStrength = strength;
                currentFilter.sepiaIntensity = strength;
                currentFilter.vignetteStrength = strength;
            }
        } else if (arg == "--radius") {
            if (i + 1 < argc && hasCurrentFilter) {
                currentFilter.blurRadius = std::stoi(argv[++i]);
            }
        }
    }

    // Add last filter
    if (hasCurrentFilter) {
        args.filters.push_back(currentFilter);
    }

    // Apply preset if specified
    if (!args.preset.empty()) {
        applyPreset(args);
    }

    return args;
}

// ============================================================================
// Benchmark Functions
// ============================================================================

void runBenchmark(VideoProcessor& processor, const Arguments& args) {
    std::cout << "\n=== GPU Benchmark ===\n";
    auto gpuStats = processor.runBenchmark(args.benchmarkFrames);

    if (args.compareCpu) {
        std::cout << "\n=== CPU Benchmark ===\n";

        // Read a frame for CPU benchmark
        cv::VideoCapture cap(args.inputPath);
        cv::Mat frame;
        cap.read(frame);
        cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
        cap.release();

        // Run CPU benchmarks
        double cpuColorGrade = cpu_filters::benchmarkColorGrade(frame, args.benchmarkFrames);
        double cpuSharpen = cpu_filters::benchmarkSharpen(frame, args.benchmarkFrames);
        double cpuBlur = cpu_filters::benchmarkGaussianBlur(frame, args.benchmarkFrames);
        double cpuEdge = cpu_filters::benchmarkEdgeDetection(frame, args.benchmarkFrames);

        std::cout << "CPU Color Grade: " << cpuColorGrade << " ms/frame\n";
        std::cout << "CPU Sharpen: " << cpuSharpen << " ms/frame\n";
        std::cout << "CPU Gaussian Blur: " << cpuBlur << " ms/frame\n";
        std::cout << "CPU Edge Detection: " << cpuEdge << " ms/frame\n";

        // Calculate speedup
        double gpuTimePerFrame = gpuStats.gpuTimeMs / args.benchmarkFrames;
        std::cout << "\n=== Speedup (GPU vs CPU) ===\n";
        std::cout << "Color Grade: " << cpuColorGrade / gpuTimePerFrame << "x\n";
        std::cout << "Sharpen: " << cpuSharpen / gpuTimePerFrame << "x\n";
        std::cout << "Gaussian Blur: " << cpuBlur / gpuTimePerFrame << "x\n";
        std::cout << "Edge Detection: " << cpuEdge / gpuTimePerFrame << "x\n";
    }
}

// ============================================================================
// Batch Processing
// ============================================================================

int processBatch(const Arguments& args) {
    BatchProcessor batch;

    if (!batch.initialize(args.deviceId)) {
        std::cerr << "Failed to initialize batch processor" << std::endl;
        return 1;
    }

    // Find all video files in input directory
    std::vector<std::string> videoExtensions = {".mp4", ".avi", ".mov", ".mkv", ".wmv"};

    for (const auto& entry : fs::directory_iterator(args.inputDir)) {
        if (!entry.is_regular_file()) continue;

        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

        if (std::find(videoExtensions.begin(), videoExtensions.end(), ext) != videoExtensions.end()) {
            std::string inputPath = entry.path().string();
            std::string outputPath = args.outputDir + "/" + entry.path().filename().string();
            batch.addVideo(inputPath, outputPath);
        }
    }

    batch.setFilters(args.filters);

    auto callback = [](int current, int total, const std::string& status) {
        std::cout << "\r[" << current << "/" << total << "] " << status << std::flush;
    };

    int processed = batch.processAll(callback);
    std::cout << std::endl;

    return processed > 0 ? 0 : 1;
}

// ============================================================================
// Main Entry Point
// ============================================================================

int main(int argc, char* argv[]) {
    // Parse command line arguments
    Arguments args = parseArguments(argc, argv);

    // Show help
    if (args.showHelp || argc == 1) {
        printUsage(argv[0]);
        return 0;
    }

    // List CUDA devices
    if (args.listDevices) {
        int deviceCount = cuda_utils::getDeviceCount();
        std::cout << "Found " << deviceCount << " CUDA device(s):\n\n";
        for (int i = 0; i < deviceCount; i++) {
            std::cout << cuda_utils::getDeviceInfo(i) << std::endl;
        }
        return 0;
    }

    // Check CUDA availability
    if (!cuda_utils::isCudaAvailable()) {
        std::cerr << "No CUDA devices available" << std::endl;
        return 1;
    }

    // Batch processing mode
    if (args.batch) {
        if (args.inputDir.empty() || args.outputDir.empty()) {
            std::cerr << "Batch mode requires --input-dir and --output-dir" << std::endl;
            return 1;
        }

        // Create output directory if it doesn't exist
        fs::create_directories(args.outputDir);

        return processBatch(args);
    }

    // Single video processing
    if (args.inputPath.empty()) {
        std::cerr << "Input video required. Use --input or -i" << std::endl;
        return 1;
    }

    // Create video processor
    VideoProcessor processor;

    if (!processor.initialize(args.deviceId)) {
        std::cerr << "Failed to initialize video processor" << std::endl;
        return 1;
    }

    if (!processor.openVideo(args.inputPath)) {
        std::cerr << "Failed to open video: " << args.inputPath << std::endl;
        return 1;
    }

    // Load LUT if specified
    if (!args.lutFile.empty()) {
        if (!processor.loadLUT(args.lutFile)) {
            std::cerr << "Warning: Failed to load LUT file" << std::endl;
        } else {
            FilterConfig lutFilter;
            lutFilter.type = FilterType::LUT_COLOR_GRADE;
            args.filters.insert(args.filters.begin(), lutFilter);
        }
    }

    // Add filters
    for (const auto& filter : args.filters) {
        processor.addFilter(filter);
    }

    // Benchmark mode
    if (args.benchmark) {
        runBenchmark(processor, args);
        return 0;
    }

    // Normal processing mode
    if (args.outputPath.empty()) {
        // Generate output path
        fs::path inputPath(args.inputPath);
        args.outputPath = inputPath.stem().string() + "_processed" + inputPath.extension().string();
    }

    // Progress callback
    auto callback = [](int current, int total, const std::string& status) {
        int progress = (current * 100) / total;
        std::cout << "\rProcessing: " << progress << "% (" << current << "/" << total << " frames)" << std::flush;
    };

    if (!processor.processVideo(args.outputPath, callback)) {
        std::cerr << "\nFailed to process video" << std::endl;
        return 1;
    }

    std::cout << "\nOutput saved to: " << args.outputPath << std::endl;
    return 0;
}
