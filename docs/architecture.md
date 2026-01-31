# CUDA Video Pro - Technical Architecture

## Overview

This document describes the technical architecture of the CUDA Video Pro GPU-accelerated video processing pipeline.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Application Layer                         │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │   CLI Parser    │  │  Batch Manager  │  │ Progress Report │  │
│  └────────┬────────┘  └────────┬────────┘  └────────┬────────┘  │
│           │                    │                    │           │
│           └────────────────────┴────────────────────┘           │
│                               │                                  │
├───────────────────────────────┼──────────────────────────────────┤
│                        Processing Layer                          │
│                               │                                  │
│  ┌────────────────────────────┴────────────────────────────────┐│
│  │                     VideoProcessor                           ││
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       ││
│  │  │ Frame Reader │  │ Filter Chain │  │ Frame Writer │       ││
│  │  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘       ││
│  │         │                 │                 │                ││
│  └─────────┼─────────────────┼─────────────────┼────────────────┘│
│            │                 │                 │                 │
├────────────┼─────────────────┼─────────────────┼─────────────────┤
│            │          GPU Kernel Layer         │                 │
│            │                 │                 │                 │
│  ┌─────────┴─────────────────┴─────────────────┴───────────────┐│
│  │                      CUDA Kernels                            ││
│  │  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌───────────┐ ││
│  │  │ ColorGrade │ │  Sharpen   │ │ GaussBlur  │ │ EdgeDetect│ ││
│  │  └────────────┘ └────────────┘ └────────────┘ └───────────┘ ││
│  │  ┌────────────┐ ┌────────────┐ ┌────────────┐               ││
│  │  │  LUT Grade │ │   Sepia    │ │  Vignette  │               ││
│  │  └────────────┘ └────────────┘ └────────────┘               ││
│  └──────────────────────────────────────────────────────────────┘│
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                        Memory Layer                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  Device Memory  │  │ Pinned Memory   │  │ Shared Memory   │  │
│  │  (GPU Global)   │  │ (Host-Device)   │  │ (Per Block)     │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. VideoProcessor Class

The main orchestrator for video processing operations.

**Responsibilities:**
- Video file I/O using OpenCV
- GPU memory management
- Filter chain execution
- Performance statistics collection

**Key Methods:**
```cpp
bool initialize(int deviceId);      // Initialize CUDA device
bool openVideo(const string& path); // Open video file
bool processFrame(Mat& frame);      // Process single frame
bool processVideo(string output);   // Process entire video
```

### 2. CUDA Kernels

All image processing operations are implemented as CUDA kernels for parallel execution.

#### Color Grade Kernel
```cpp
__global__ void colorGradeKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height, int channels,
    ColorGradeParams params
);
```

**Algorithm:**
1. Each thread processes one pixel
2. Apply brightness: `pixel *= brightness`
3. Apply contrast: `pixel = (pixel - 128) * contrast + 128`
4. Apply saturation: blend with grayscale
5. Apply gamma: `pixel = pow(pixel/255, 1/gamma) * 255`

#### Sharpen Kernel (with Shared Memory)
```cpp
__global__ void sharpenKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height, int channels,
    float strength
);
```

**Optimization:**
- Uses shared memory to cache tile + halo
- Reduces global memory bandwidth
- 3x3 Laplacian sharpening kernel

#### Gaussian Blur Kernel
```cpp
__global__ void gaussianBlurKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height, int channels,
    int radius, float sigma
);
```

**Algorithm:**
- Separable 2D Gaussian filter
- Configurable radius and sigma
- Handles image boundaries with clamping

#### Edge Detection (Sobel)
```cpp
__global__ void edgeDetectionKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height, int channels
);
```

**Algorithm:**
1. Convert to grayscale (luminosity method)
2. Apply Sobel X and Y operators
3. Calculate gradient magnitude: `sqrt(Gx^2 + Gy^2)`

### 3. Memory Management

#### Device Memory
- Frame buffers: `d_input`, `d_output`, `d_temp`
- LUT data: `d_lut`
- Managed with RAII wrappers (`CudaMemory<T>`)

#### Pinned Memory
- Host-side buffer for faster transfers
- Allocated with `cudaMallocHost()`
- Enables async memory copies

#### Shared Memory
- Per-block cache for convolution kernels
- Size: `(BLOCK_SIZE + 2*RADIUS)^2 * channels`
- Reduces global memory traffic by ~9x for 3x3 kernels

### 4. Stream Processing

```cpp
// Multiple streams for overlapping operations
std::vector<cudaStream_t> streams_;

// Async operations
cudaMemcpyAsync(d_input, h_input, size, cudaMemcpyHostToDevice, stream);
colorGradeKernel<<<grid, block, 0, stream>>>(...);
cudaMemcpyAsync(h_output, d_output, size, cudaMemcpyDeviceToHost, stream);
```

## Kernel Launch Configuration

```cpp
// Block size: 16x16 = 256 threads
dim3 blockSize(16, 16);

// Grid size: covers entire image
dim3 gridSize(
    (width + blockSize.x - 1) / blockSize.x,
    (height + blockSize.y - 1) / blockSize.y
);

// Launch kernel
kernel<<<gridSize, blockSize, sharedMemSize, stream>>>(...);
```

### Occupancy Considerations

| GPU Architecture | Max Threads/Block | Shared Mem/Block | Optimal Block Size |
|------------------|-------------------|------------------|-------------------|
| Kepler (3.x)     | 1024              | 48 KB            | 16x16             |
| Maxwell (5.x)    | 1024              | 96 KB            | 16x16             |
| Pascal (6.x)     | 1024              | 96 KB            | 16x16             |
| Volta (7.x)      | 1024              | 96 KB            | 16x16 or 32x8     |
| Ampere (8.x)     | 1024              | 164 KB           | 16x16 or 32x8     |

## Data Flow

### Single Frame Processing

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ Read     │ -> │ Upload   │ -> │ Process  │ -> │ Download │
│ Frame    │    │ to GPU   │    │ Filters  │    │ to Host  │
│ (OpenCV) │    │ (Async)  │    │ (CUDA)   │    │ (Async)  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                                     │
                    ┌────────────────┼────────────────┐
                    │                │                │
               ┌────┴────┐     ┌────┴────┐     ┌────┴────┐
               │ Filter 1│ ->  │ Filter 2│ ->  │ Filter N│
               └─────────┘     └─────────┘     └─────────┘
```

### Filter Chain Execution

1. Input frame in `d_input`
2. For each filter:
   - Apply kernel: `d_input` -> `d_output`
   - Swap buffers: `d_input` <-> `d_output`
3. Final result in `d_output`

## Performance Optimizations

### 1. Coalesced Memory Access
```cpp
// Good: consecutive threads access consecutive memory
int idx = (y * width + x) * channels;
output[idx] = input[idx];

// Bad: strided access
int idx = (x * height + y) * channels;  // Avoid!
```

### 2. Shared Memory Tiling
```cpp
__shared__ unsigned char tile[BLOCK_SIZE_Y + 2][BLOCK_SIZE_X + 2][3];

// Load tile with halo
tile[ty][tx][c] = input[idx + c];

// Load halo pixels (edge threads only)
if (threadIdx.x == 0) tile[ty][0][c] = input[...];

__syncthreads();

// Access shared memory instead of global
float sum = tile[ty-1][tx-1][c] * kernel[0];
```

### 3. Constant Memory for Kernels
```cpp
__constant__ float c_sharpenKernel[9];
__constant__ float c_sobelX[9];
__constant__ float c_sobelY[9];
```

### 4. Pinned Memory Transfers
```cpp
// Allocate pinned memory
cudaMallocHost(&h_pinned, size);

// Async transfer (non-blocking)
cudaMemcpyAsync(d_mem, h_pinned, size, cudaMemcpyHostToDevice, stream);
```

## Error Handling

All CUDA calls are wrapped with error checking:
```cpp
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error); \
            return error; \
        } \
    } while(0)
```

## Testing Strategy

### Unit Tests
- Individual kernel correctness
- Memory management
- Edge cases (boundary pixels, empty images)

### Integration Tests
- Full video processing pipeline
- Filter chain combinations
- Batch processing

### Performance Tests
- GPU vs CPU comparison
- Scaling with image size
- Multiple stream efficiency

## Future Enhancements

1. **Multi-GPU Support**
   - Distribute frames across GPUs
   - Use CUDA-aware MPI for cluster processing

2. **Texture Memory**
   - Use texture cache for read-only image data
   - Hardware interpolation for LUT lookups

3. **Dynamic Parallelism**
   - Nested kernel launches for adaptive processing
   - Variable-size blur based on image regions

4. **Half-Precision (FP16)**
   - Use `__half` for color calculations
   - 2x memory bandwidth improvement
