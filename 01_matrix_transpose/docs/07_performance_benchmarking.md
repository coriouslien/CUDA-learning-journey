<pre>
7. Performance Benchmarking
   7.1 Benchmarking Objectives
   7.2 Benchmarking Environment
   7.3 Benchmarking Methodology
       7.3.1 CUDA Event Timing
       7.3.2 Warm-up Iterations
       7.3.3 Benchmark Iterations
       7.3.4 Benchmarking Conditions
   7.4 Effective Memory Bandwidth Calculation
   7.5 Benchmark Matrix Dimensions
   7.6 Benchmark Results
   7.7 Performance Analysis
   7.8 Conclusion


7.1 Benchmarking Objectives
The objective of performance benchmarking is to evaluate the performance characteristics of 
the padded shared-memory matrix transpose kernel across different matrix dimensions.
The primary performance metrics are:
- Average kernel execution time.
- Effective memory bandwidth.
- Performance scalability with increasing matrix dimensions.
- Relationship between matrix working-set size and GPU memory performance.

The benchmark results also establish a performance baseline for subsequent cache analysis 
and GPU profiling.

7.2 Benchmarking Environment
All benchmark experiments were conducted using the following hardware and kernel configurations.
</pre>
| Parameter | Configuration |
|:---|:---|
| GPU | NVIDIA GeForce RTX 5080 |
| GPU architecture | Blackwell |
| Compute capability | SM 12.0 (`sm_120`) |
| Device memory | 16 GB GDDR7 |
| L2 cache capacity | 64 MiB |
| Theoretical DRAM bandwidth | 960 GB/s |
| Programming language | CUDA C++17 |
| Kernel implementation | Padded shared-memory transpose |
| Data type | Single-precision floating point (`float`) |
| `TILE_DIM` | 32 |
| `BLOCK_ROWS` | 8 |
| Thread-block dimensions | 32 × 8 |
| Threads per block | 256 |
| Shared memory per block | 4,224 bytes |
| Registers per thread | 30 |
<pre>
For additional compilation and resource usage information, see Section 4 of the [Project README](../README.md).

7.3 Benchmarking Methodology
    7.3.1 CUDA Event Timing
          CUDA events are used to measure the elapsed time of GPU kernel execution.
          The CUDA event API provides a mechanism for recording timestamps on the GPU 
          and calculating elapsed time between two events.

          The relevant CUDA APIs are:
          - cudaEventCreate()
          - cudaEventRecord()
          - cudaEventSynchronize()
          - cudaEventElapsedTime()
          - cudaEventDestroy()

The benchmark measures kernel execution over repeated iterations to obtain an average 
execution time.

Host-to-device and device-to-host memory transfers, memory allocation, CPU reference
computation, and result verification are excluded from the kernel timing interval.

7.3.2 Warm-up Iterations
      Warm-up iterations are performed before the timed benchmark to reduce the influence 
      of initial kernel execution overhead and transient GPU operating conditions.
      Warm-up iterations are excluded from the benchmark timing measurements.
</pre>
| Parameter | Configuration |
|:---|:---|
| Number of warm-up iterations | TODO: Confirm from source code |
<pre>
Warm-up execution may also populate GPU caches, which can influence the performance of
subsequent kernel executions.

7.3.3 Benchmark Iterations
      The kernel is executed repeatedly to obtain an average kernel execution time.
</pre>
| Parameter | Configuration |
|:---|:---|
| Number of benchmark iterations | TODO: Confirm from source code |
| Timing mechanism | CUDA Events |
| Timing unit | Milliseconds (ms) |
<pre>
The average kernel execution time is calculated as:
T_avg = T_total / N
where:
- $T_avg is the average kernel execution time.
- $T_total is the total elapsed execution time.
- N is the number of timed kernel executions.

7.3.4 Benchmarking Conditions
      Performance measurements are collected during normal application execution without 
      Compute Sanitizer instrumentation or profiler attachment.
      Compute Sanitizer introduces runtime overhead associated with memory access and
      synchronization checking. Therefore, performance measurements obtained under Compute
      Sanitizer are excluded from the primary benchmark results.

      Since the kernel is executed repeatedly, subsequent executions may benefit from GPU 
      cache reuse.

      Detailed investigations of cold-cache and warm-cache behavior are presented 
      in [Cold-Cache vs. Warm-Cache Analysis](08_cache_analysis.md).

7.4 Effective Memory Bandwidth Calculation
    Matrix transpose is a data-movement operation that reads elements from an input matrix 
    and writes them to an output matrix without performing floating-point arithmetic on their
    values.
    Each matrix element requires:
    - One logical global-memory read.
    - One logical global-memory write.

    For a single-precision floating-point matrix, each element occupies four bytes.
    The total logical data volume per kernel execution is calculated as:
    B_total = 2 * W * H * sizeof(float)
    where:
    - W is the matrix width.
    - H is the matrix height.
    - The factor of 2 accounts for input reads and output writes.

    Effective memory bandwidth is calculated as:
    BW_effective =
    2 * W * H * sizeof(float)
    T_avg * 10^9

    where T_avg is expressed in seconds and effective bandwidth is expressed in GB/s.
    When execution time is measured in milliseconds, the equivalent formula is:
    BW_effective =
    2 * W * H \times sizeof(float)}
    / T_avg,ms * 10^6

   Effective memory bandwidth represents the rate at which the kernel processes the required
   logical data volume. It does not necessarily represent the amount of data physically
   transferred between DRAM and the GPU.

   Cache reuse, memory transaction efficiency, and other memory-system characteristics 
   can cause effective bandwidth to differ from measured DRAM bandwidth.

7.5 Benchmark Matrix Dimensions
    The selected benchmark matrices cover multiple working-set sizes to investigate 
    performance scalability and potential cache effects.

    The matrix working-set size is defined here as the combined size of the input and output
    device matrices.
    S_working set =
    2 * W * H * sizeof(float)
</pre>
| Matrix Dimensions (W × H) | Input Matrix | Output Matrix | Total Working Set | Relative to L2 Capacity |
|---|---:|---:|---:|---|
| 1024 × 1024 | 4 MiB | 4 MiB | 8 MiB | Below |
| 2048 × 2048 | 16 MiB | 16 MiB | 32 MiB | Below |
| 4096 × 2048 | 32 MiB | 32 MiB | 64 MiB | Equal |
| 4096 × 4096 | 64 MiB | 64 MiB | 128 MiB | Above |
| 8192 × 4096 | 128 MiB | 128 MiB | 256 MiB | Above |
| 8192 × 8192 | 256 MiB | 256 MiB | 512 MiB | Above |
<pre>
These configurations allow performance comparisons between workloads whose combined input 
and output sizes are below, equal to, and above the nominal L2 cache capacity.
A working set smaller than the L2 cache capacity does not guarantee that all data remains
resident in L2 throughout execution.

7.6 Benchmark Results
    The following table summarizes the measured kernel execution times and calculated effective
    memory bandwidth.
</pre>
| Matrix Dimensions (W × H) | Working Set (MiB) | Average Execution Time (ms) | Effective Bandwidth (GB/s) | Verification |
|---:|---:|---:|---:|---|
| 1024 × 1024 | 8 | 0.00290957 | 2,883.11 | PASS |
| 2048 × 2048 | 32 | 0.00884659 | 3,792.92 | PASS |
| 4096 × 2048 | 64 | 0.0185854 | 3,610.83 | PASS |
| 4096 × 4096 | 128 | 0.164327 | 816.774 | PASS |
| 8192 × 4096 | 256 | 0.336521 | 797.678 | PASS |
| 8192 × 8192 | 512 | 0.689564 | 778.566 | PASS |
<pre>
All six benchmark configurations passed functional verification against the CPU reference
implementation, as reported by the benchmark program.

For detailed functional verification results, see [Correctness Verification]
(05_correctness_verification.md).

7.7 Performance Analysis
    7.7.1 Kernel Execution Time
          The benchmark results show that kernel execution time increases as the matrix 
          working-set size increases.
   
          The smallest benchmark configuration, 1024 × 1024, achieves an average execution 
          time of approximately 2.91 microseconds.

          The largest benchmark configuration, 8192 × 8192, achieves an average execution 
          time of approximately 689.56 microseconds.

          However, execution time does not increase proportionally across all matrix 
          configurations. A particularly significant change is observed when the working set
          increases from 64 MiB to 128 MiB.

7.7.2 Effective Memory Bandwidth
      The highest observed effective memory bandwidth is 3,792.92 GB/s, achieved by the 
      2048 × 2048 matrix.
      For working sets of 8 MiB, 32 MiB, and 64 MiB, the measured effective bandwidth 
      exceeds the theoretical DRAM bandwidth of the RTX 5080.
      This observation suggests that repeated kernel execution may benefit from data 
      reuse within the GPU cache hierarchy.

      However, effective bandwidth exceeding theoretical DRAM bandwidth does not mean that 
      the physical DRAM bandwidth limit has been exceeded.

7.7.3 Working-Set Size and Potential L2 Cache Effects
      A substantial reduction in effective memory bandwidth is observed when the combined 
      input and output working set increases from 64 MiB to 128 MiB.
</pre>
| Matrix Dimensions | Working Set | Effective Bandwidth |
|---:|---:|---:|
| 4096 × 2048 | 64 MiB | 3,610.83 GB/s |
| 4096 × 4096 | 128 MiB | 816.774 GB/s |
<pre>
The 128 MiB working set exceeds the nominal 64 MiB L2 cache capacity of the RTX 5080.
This performance transition suggests that L2 cache capacity and cross-kernel cache reuse 
may significantly influence the measured effective bandwidth.

Further investigation using Nsight Compute is required to determine the contribution of 
L2 cache reuse, cache misses, and DRAM traffic.

7.7.4 Performance of Large Matrices
      For working sets significantly larger than the L2 cache capacity, the measured effective
      bandwidth becomes relatively stable.
</pre>
| Working Set | Effective Bandwidth | Effective Bandwidth / Theoretical DRAM Bandwidth |
|---:|---:|---:|
| 128 MiB | 816.774 GB/s | 85.08% |
| 256 MiB | 797.678 GB/s | 83.09% |
| 512 MiB | 778.566 GB/s | 81.10% |
<pre>
These results suggest that larger matrix configurations are increasingly constrained by 
the performance of the device-memory subsystem.

The percentages represent effective bandwidth relative to theoretical DRAM bandwidth. 
They should not be interpreted as directly measured DRAM utilization.

Detailed hardware-counter measurements are required to determine actual DRAM throughput 
and identify the primary performance bottlenecks.

7.8 Conclusion
    The padded shared-memory matrix transpose kernel was successfully benchmarked across 
    six matrix configurations, with combined input and output working-set sizes ranging 
    from 8 MiB to 512 MiB.

    The main observations are:
    - All benchmark configurations passed functional verification.
    - The highest observed effective bandwidth was 3,792.92 GB/s.
    - A substantial performance transition was observed between the 64 MiB and 128 MiB 
      working sets.
    - Larger matrix configurations achieved effective bandwidth ranging from approximately 
      779 GB/s to 817 GB/s.
    - Cache reuse is a potential contributor to the elevated effective bandwidth observed 
      for smaller working sets.

These benchmark results establish a performance baseline for the current kernel 
implementation and motivate further investigation of GPU memory hierarchy behavior.

Detailed performance analysis is presented in the following documents:

- [Cold-Cache vs. Warm-Cache Analysis](08_cache_analysis.md)
- [Nsight Compute Performance Analysis](09_nsight_compute_analysis.md)
- [Nsight Systems Analysis](10_nsight_systems_analysis.md)

Average kernel execution time:
Execution time in microseconds (µs) — lower is better
   
800 µs
                                                                           512 MiB
                                                                           execution
                                                                           time 689.6µs
600 µs  

   
400 µs                                                   
                                                         256 MiB
                                                         exectuion
                                                         time 336.5 µs
200 µs                                       128 MiB
                                 64 MiB      execution
                    32 MiB       execution   time 164.3µs
        8 MiB       execution    time 18.6µs
  0 µs  ececution   time 8.9 µs
        time 2.9 µs
---------------------------------------------------------------------------------------
         8 MiB        32 MiB       64 MiB        128 MiB         256 MiB        512 MiB

Notice what happens between the 64 MiB and 128 MiB working sets.
Working-set increase 2×               Execution-time increase 8.84×
64 MiB to 128 MiB                     18.59 µs to 164.33 µs

Why does doubling the amount of data result in such a significant increase in execution time?
This is one of the primary questions is investigated in Section 8.

Effective memory bandwidth
   
At or Below L2 Capacity                                 Above L2 Capacity
GB/s
4,000------------------------------|-----------------------------------------------
                -3,793-            |
                           -3,611- |
3,000------------------------------|-----------------------------------------------
       -2,883-                     |
                                   |
2,000------------------------------|------------------------------------------------
                                   |
                                   |
1,000 ===============Theoretical DRAM bandwidth: 960 GB/s==================================
                                   |   -817-      -798-      -779-
                                   |
0----------------------------------|----------------------------------------------------
           8       32         64         128      256        512
                        Working-set size MiB
           Working set ≤ 64 MiB          Working set > 64 MiB
                          
This chart  demonstrates two distinct performance regions in the benchmark results.
Performance characteristic       Smaller working sets   Larger working sets
Working-set size                 8–64 MiB               128–512 MiB
Effective bandwidth              2,883–3,793 GB/s       779–817 GB/s
Potential dominant influence	   Cache reuse            DRAM bandwidth
Further investigation required   Yes                    Yes

   
References:
<a href="[https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html)">NVIDIA CUDA C++ Best Practices Guide</a>


<a href="[https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html)">NVIDIA CUDA C++ Best Practices Guide</a>
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html)
- [NVIDIA GeForce RTX 5080 Specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/)
- [NVIDIA — How to Implement Performance Metrics in CUDA C/C++(https://developer.nvidia.com/blog/how-implement-performance-metrics-cuda-cc/)
</pre>

<pre>
 <a href="[https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-best-practices-guide/index.html)">NVIDIA CUDA C++ Best Practices Guide</a>
</pre>
[Back to Project README](../README.md)

