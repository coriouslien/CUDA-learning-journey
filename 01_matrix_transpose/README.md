<pre>
cmake --build build
[ 50%] Building CUDA object 
CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.755 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded

    
Compilation and Resource Usage
Compilation environment
Component            Specification
GPU                  NVIDIA GeForce RTX 5080
Architecture         Blackwell
Compute capability   12.0 (sm_120)
Language             CUDA C++17
Build system         CMake

Compiler options
target_compile_options(transpose_shared_padded PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-spills>
)


Compiler option              Description
-O3                          Enables high-level host compiler optimization.
--generate-line-info         Generates source line information for profiling.
-Xptxas=-v                   Reports GPU kernel resource utilization.
-Xptxas=-warn-spills         Generates warnings when register spilling occurs.

Compiler resource utilization
The previous PTXAS compilation results reported:
Registers per thread   30
Shared memory per block  4,224 B
Spill stores / loads    0/0
Barriers reported       1


Resource utilization analysis
Resource                Compiler output   Interpretation
Registers               30 per thread     Register allocation affects theoretical occupancy.
Static shared memory    4,224 bytes       Matches the padded shared-memory tile allocation.
Spill stores            0 bytes           No register spill stores reported.
Spill loads             0 bytes           No register spill loads reported.
Stack frame             0 bytes           No per-thread stack frame allocation reported.
Barriers                1                 Consistent with the kernel's block-level
                                          synchronization requirements.

2. Why shared memory is 4,224 bytes
The shared-memory declaration is:
constexpr int TILE_DIM = 32;
__shared__ float tile[TILE_DIM][TILE_DIM + 1];
The shared memory allocation is calculated as:
32 x (32+1) x sizeof(float)
=32 x 33 x 4 ( 1 float 4 bytes
4224 bytes

32 columns, 32 rows. 
32 x 33 padded tile. one extra column
Matrix data: 4096 B, Padding: 128 B.

The additional column consumes only 128 bytes of shared memory and eliminates shared-memory 
bank conflicts for the standard transposed access pattern in the implementation.
Tile configuration      Shared memory      Transposed access pattern
tile[32][32]            4,096 bytes        Potential 32-way bank conflict
tile[32][33]            4,224 bytes        Conflict-free for the standard pattern

This demonstrates an engineering trade-off: a small increase in shared-memory consumption in
exchange for improved memory access efficiency.

3. Why I added the shared-memory bank-index calculation
Unpadded vs. padded shared-memory layout
Eight representative threads from a 32-thread warp accessing column 0.tile[32][32]
T0     Offset 0  -----> Bank 0 
T1     Offset 32 -----> Bank 0 
T2     Offset 64 -----> Bank 0 
T3     Offset 96 -----> Bank 0 
T4     Offset 128-----> Bank 0 
T5     Offset 160-----> Bank 0 
T6     Offset 192-----> Bank 0 
T7     Offset 224-----> Bank 0 
Thread compete for the same bank

T0     Offset 0  -----> Bank 0 
T1     Offset 33 -----> Bank 0 
T2     Offset 66 -----> Bank 0 
T3     Offset 99 -----> Bank 0 
T4     Offset 132-----> Bank 0 
T5     Offset 165-----> Bank 0 
T6     Offset 198-----> Bank 0 
T7     Offset 231-----> Bank 0 
Thread access different Banks

        
4. Compilation and Resource Usage
This section examines the compiler-generated resource usage of the padded shared-memory 
matrix transpose kernel on the NVIDIA Blackwell architecture (`sm_120`).

The objective is to understand the relationship between kernel implementation, GPU resource
allocation, and potential performance limitations

4.1 Compiler Configuration
The following compiler options are configured in `CMakeLists.txt`:
```cmake
target_compile_options(transpose_shared_padded PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-spills>
)
```

| Compiler Option | Description |
|---|---|
| `-O3` | Specifies a high optimization level for host code. |
| `--generate-line-info` | Generates device source-line information for profiling. |
| `-Xptxas=-v` | Reports GPU kernel resource usage and compilation statistics. |
| `-Xptxas=-warn-spills` | Generates warnings when register spilling occurs. |

4.2 PTXAS Compilation Output
Build the project:
cmake --build build
Compilation output:

[ 50%] Building CUDA object 
CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.755 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded

The kernel was successfully compiled for compute capability 12.0 (`sm_120`).

4.3 Resource Utilization Summary

| Resource | Compiler Output | Interpretation |
|---|---:|---|
| Static global memory | 0 bytes | No statically allocated global memory reported for the module. |
| Registers | 30 per thread | Register allocation affects theoretical occupancy. |
| Static shared memory | 4,224 bytes per block | Corresponds to the padded shared-memory tile. |
| Stack frame | 0 bytes | No per-thread stack frame allocation reported. |
| Spill stores | 0 bytes | No register spill stores reported. |
| Spill loads | 0 bytes | No register spill loads reported. |
| Barriers | 1 | Consistent with the kernel's block-level synchronization. |
| PTXAS compilation time | 2.755 ms | Device-code assembly time reported by PTXAS. |

4.4 Detailed Resource Analysis
  4.4.1 Global Memory — 0 Bytes
  ptxas info    : 0 bytes gmem

The `gmem` value represents statically allocated global memory reported for the compiled 
CUDA module.
A value of zero does not mean that the kernel does not access global memory.
The input and output matrices are dynamically allocated at runtime using `cudaMalloc()`. 
These allocations are not included in the PTXAS static global-memory resource report.

Actual global-memory traffic, including L2 cache and DRAM traffic, will be examined in Section 9 — Nsight Compute Performance Analysis.

4.4.2 Register Usage — 30 Registers per Thread
      ptxas info    : Used 30 registers
The compiler allocates 30 registers per thread for the compiled kernel.
Registers are used to hold intermediate values, memory addresses, indices, and other 
thread-local data.

The kernel uses the following thread-block configuration:
constexpr int TILE_DIM   = 32;
constexpr int BLOCK_ROWS = 8;

dim3 block(TILE_DIM, BLOCK_ROWS);

Threads per block:
32 × 8 = 256 threads

Nominal register usage per block:
30 registers/thread × 256 threads
= 7,680 registers

The actual hardware register allocation may be higher because registers are allocated at
architecture-specific granularities.

Register consumption is one of the factors determining how many thread blocks and warps 
can reside concurrently on an SM.
The impact of register usage on occupancy will be examined in Section 9.

4.4.3 Static Shared Memory — 4,224 Bytes
      ptxas info    : 4224 bytes smem
The shared-memory tile is declared as follows:
constexpr int TILE_DIM = 32;
__shared__ float tile[TILE_DIM][TILE_DIM + 1];

The shared-memory allocation per thread block is calculated as:

Shared memory = TILE_DIM × (TILE_DIM + 1) × sizeof(float)
              = 32 × 33 × 4 
              = 4,224 bytes

The tile contains 32 rows and 33 columns, including one padding column.

| Component | Calculation | Size |
|---|---|---:|
| Matrix data | 32 × 32 × 4 | 4,096 bytes |
| Padding column | 32 × 1 × 4 | 128 bytes |
| Total | 32 × 33 × 4 | 4,224 bytes |

The additional column introduces a shared-memory storage overhead of approximately 3.125%.

Shared-Memory Bank Conflict Analysis:
For a shared-memory array containing 32-bit floating-point elements, the conceptual bank 
index is:
bank = (row × stride + column) % 32
For the unpadded tile:
__shared__ float tile[32][32];
During a column-wise access by a warp:
bank = (row × 32 + column) % 32
     = column % 32

All 32 threads accessing distinct elements of the same column map to the same shared-memory
bank, resulting in a 32-way bank conflict.

For the padded tile:
__shared__ float tile[32][33];
The bank index becomes:
bank = (row × 33 + column) % 32
     = (row + column) % 32

Consecutive threads accessing a column map to different shared-memory banks.

| Tile Configuration | Shared Memory | Column-wise Warp Access |
|---|---:|---|
| `tile[32][32]` | 4,096 bytes | 32-way bank conflict |
| `tile[32][33]` | 4,224 bytes | Conflict-free for the standard transpose access pattern |

This demonstrates an engineering trade-off: a small increase in shared-memory consumption 
in exchange for improved shared-memory access efficiency.
The expected reduction in bank conflicts will be evaluated using Nsight Compute.
4.4.4 Stack Frame and Register Spilling — 0 Bytes
0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads

The compiler reports:
- No per-thread stack frame allocation.
- No register spill stores.
- No register spill loads.

Register spilling occurs when the compiler places values that cannot be retained in physical
registers into local memory.

Local memory is backed by device memory, and accesses may be served through the GPU cache
hierarchy. Register spilling can therefore introduce additional memory instructions and 
memory traffic.

The absence of register spilling is a favorable compilation result. However, it does not by
itself establish that the kernel achieves optimal performance.

4.4.5 Barriers — 1
      ptxas info    : used 1 barriers

The kernel contains a block-level synchronization operation:
__syncthreads();

The synchronization separates the two phases of the transpose algorithm:

1. Loading matrix elements from global memory into shared memory.
2. Reading transposed elements from shared memory and storing them into global memory.

The synchronization ensures that participating threads complete their shared-memory writes
before threads begin reading the transposed tile.

The reported barrier resource usage is consistent with this synchronization requirement.

4.5 Performance Implications
The compilation results establish the following resource characteristics:
- 30 registers per thread.
- 256 threads per block.
- 4,224 bytes of static shared memory per block.
- No reported register spilling.
- One barrier resource.
- A padded shared-memory layout designed to avoid bank conflicts.
These results provide a foundation for subsequent performance analysis.
However, compilation statistics alone cannot determine actual kernel execution performance.

The following characteristics require runtime measurement and profiling:
- Theoretical and achieved occupancy.
- Shared-memory bank conflicts.
- Global-memory access efficiency.
- L1 and L2 cache hit rates.
- DRAM traffic.
- Warp eligibility and stall reasons.
- Kernel execution duration.
- Effective memory bandwidth.

These characteristics will be investigated in Section 7 — Performance Benchmarking, 
Section 8 — Cold-Cache vs. Warm-Cache Analysis, and Section 9 — Nsight Compute Performance
Analysis.

5. Correctness Verification
The CUDA matrix transpose implementation is verified against a CPU reference
implementation using multiple matrix dimensions, including rectangular matrices,
small matrices, and dimensions that are not multiples of the tile size.
For detailed verification procedures, test cases, and results, see:

Correctness Verification
        
6. Compute Sanitizer Results
7. Performance Benchmarking
8. Cold-Cache vs. Warm-Cache Analysis
9. Nsight Compute Performance Analysis
10. Nsight Systems Analysis
11. Conclusions and Lessons Learned
        ![Memory Workload Analysis](../profiling/ncu/warm_cache/memory_workload_analysis.png)

</pre>
12. References
- [NVIDIA CUDA Compiler Driver Documentation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html?utm_source=chatgpt.com)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/?utm_source=chatgpt.com)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/?utm_source=chatgpt.com)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html?utm_source=chatgpt.com)
  <pre></pre>
[Back to Project README](../README.md)
