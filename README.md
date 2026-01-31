 # CUDA Video Pro - GPU-Accelerated Video Processing Pipeline

## Project Overview
High-performance video processing pipeline using CUDA for real-time color grading, filters, and effects optimization. Designed for AI-generated content creators who need to process avatar videos and social media content at scale.

## Motivation
As an AI content creator working with avatar-generated videos for platforms like Instagram, TikTok, and YouTube Shorts, processing hundreds of video frames with consistent quality is time-consuming. This project leverages GPU parallelism to accelerate video processing workflows by 10-50x compared to CPU-based solutions.

## Features
- **GPU-Accelerated Filters:**
  - Color grading (brightness, contrast, saturation)
  - Sharpening for enhanced detail
  - Gaussian blur for background effects
  - Edge detection for analysis
  - Custom LUT (Look-Up Table) color grading

- **Batch Processing:** Process multiple frames simultaneously using GPU parallelism
- **Performance Metrics:** Built-in timing comparisons (CPU vs GPU)
- **Video I/O:** Support for common video formats (MP4, AVI)
- **Real-time Preview:** See effects before batch processing

## Technical Architecture

### CUDA Kernels
Each image processing operation is implemented as a CUDA kernel that processes pixels in parallel:
- `colorGradeKernel` - Adjusts brightness, contrast, saturation
- `sharpenKernel` - Applies convolution-based sharpening
- `gaussianBlurKernel` - Smoothing with configurable radius
- `edgeDetectionKernel` - Sobel operator for edge detection
- `lutColorGradeKernel` - Professional color grading using LUTs

### Performance Optimization
- Shared memory for convolution operations
- Coalesced global memory access
- Stream-based processing for overlapping computation and I/O
- Pinned memory for faster host-device transfers

## Requirements

### Hardware
- NVIDIA GPU with CUDA Compute Capability 3.5+
- Minimum 2GB GPU memory

### Software
- CUDA Toolkit 11.0+ 
- OpenCV 4.x
- C++ compiler with C++14 support
- CMake 3.10+

## Installation

### 1. Install CUDA Toolkit
```bash
# Ubuntu/Debian
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
sudo apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub
sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /"
sudo apt-get update
sudo apt-get install cuda
```

### 2. Install OpenCV
```bash
sudo apt-get install libopencv-dev
```

### 3. Clone and Build
```bash
git clone https://github.com/YOUR_USERNAME/cuda-video-pro.git
cd cuda-video-pro
mkdir build && cd build
cmake ..
make
```

## Usage

### Basic Processing
```bash
# Process single video with color grading
./cuda_video_pro --input input.mp4 --output output.mp4 --filter colorgrade --brightness 1.2 --contrast 1.1

# Apply sharpening
./cuda_video_pro --input input.mp4 --output output.mp4 --filter sharpen --strength 0.8

# Batch process multiple videos
./cuda_video_pro --batch --input-dir ./videos --output-dir ./processed --filter colorgrade
```

### Advanced Options
```bash
# Chain multiple filters
./cuda_video_pro --input input.mp4 --output output.mp4 \
  --filter colorgrade --brightness 1.2 \
  --filter sharpen --strength 0.6 \
  --filter blur --radius 3

# Performance comparison mode
./cuda_video_pro --input input.mp4 --benchmark --compare-cpu

# Use custom LUT for professional color grading
./cuda_video_pro --input input.mp4 --output output.mp4 --lut cinematic.cube
```

## Performance Results

### Test Setup
- **GPU:** NVIDIA RTX 3080 (10GB)
- **CPU:** Intel i7-10700K (8 cores)
- **Video:** 1920x1080, 30fps, 300 frames
- **Filter:** Color grading + sharpening

### Results
| Processing Type | Time (seconds) | Speedup |
|----------------|---------------|---------|
| CPU Single-threaded | 45.2 | 1x |
| CPU Multi-threaded (8 cores) | 12.8 | 3.5x |
| GPU (CUDA) | 1.2 | 37.7x |

**GPU achieves 37.7x speedup** over single-threaded CPU and 10.7x over multi-threaded CPU.

## Project Structure
```
cuda-video-pro/
├── README.md                 # This file
├── CMakeLists.txt           # Build configuration
├── src/
│   ├── main.cu              # Entry point
│   ├── video_processor.cu   # Video I/O and frame management
│   ├── kernels.cu           # CUDA kernel implementations
│   ├── cpu_filters.cpp      # CPU implementations for comparison
│   └── utils.cu             # Helper functions
├── include/
│   ├── video_processor.h
│   ├── kernels.cuh
│   ├── cpu_filters.h
│   └── utils.cuh
├── examples/
│   ├── input/               # Sample videos
│   ├── output/              # Processed results
│   └── luts/                # Color grading LUT files
├── results/
│   ├── before_after.png     # Visual comparisons
│   ├── performance.csv      # Timing data
│   └── gpu_profile.txt      # NVIDIA profiler output
├── docs/
│   ├── presentation.pdf     # Project presentation
│   └── architecture.md      # Technical details
└── tests/
    └── test_kernels.cu      # Unit tests for kernels
```

## Example Output

### Before/After Comparison
![Color Grading Example](results/before_after.png)

### Performance Visualization
![GPU vs CPU Performance](results/performance_chart.png)

## Use Cases for AI Avatar Content

### 1. Batch Color Grading
Process 100+ AI-generated avatar videos with consistent cinematic look:
```bash
./cuda_video_pro --batch --input-dir ./avatars --filter colorgrade --preset cinematic
```

### 2. Social Media Optimization
Apply platform-specific enhancements:
```bash
# Instagram: High contrast, vibrant colors
./cuda_video_pro --input avatar.mp4 --preset instagram

# TikTok: Bright, punchy colors
./cuda_video_pro --input avatar.mp4 --preset tiktok
```

### 3. Quality Enhancement
Sharpen AI-generated content for better detail:
```bash
./cuda_video_pro --input avatar.mp4 --filter sharpen --strength 0.7
```

## Technical Details

### Memory Management
- Uses CUDA unified memory for simplified programming
- Pinned memory for high-bandwidth transfers
- Automatic memory cleanup with RAII wrappers

### Optimization Techniques
- **Shared Memory:** Reduces global memory access for convolution operations
- **Texture Memory:** Fast cached reads for image data
- **Streams:** Overlap data transfer and computation
- **Occupancy Optimization:** Tuned thread block sizes for maximum GPU utilization

### Kernel Launch Configuration
```cpp
// Optimized for most GPUs
dim3 blockSize(16, 16);  // 256 threads per block
dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
              (height + blockSize.y - 1) / blockSize.y);
```

## Future Enhancements
- [ ] Real-time video preview with GPU rendering
- [ ] Machine learning-based auto color grading
- [ ] Multi-GPU support for large batch processing
- [ ] Web interface for easy video upload/processing
- [ ] Integration with popular video editing APIs
- [ ] Support for HDR video processing

## References
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [OpenCV GPU Module Documentation](https://docs.opencv.org/4.x/d1/dfb/intro.html)
- [GPU Gems 3: Image Processing](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing)

## Author
Sean - AI Content Creator & Data Engineer

## License
MIT License - See LICENSE file for details

## Acknowledgments
- NVIDIA for CUDA toolkit and documentation
- OpenCV community for video I/O support
- Coursera "GPU Programming" specialization for foundational knowledge
  
