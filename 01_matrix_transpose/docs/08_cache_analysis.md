<pre>
8. Cold-Cache vs. Warm-Cache Analysis
   8.1 Objective
   8.2 Hardware and L2 Cache Capacity
   8.3 Experimental Methodology
   8.4 Matrix Working-Set Analysis
   8.5 Performance Comparison
   8.6 Detailed Cache Analysis
   8.6.1 Matrix Size: 2048 x 2048
   8.6.2 Matrix Size: 4096 x 2048
   8.6.3 Matrix Size: 4096 x 4096
  8.7 Cross-Size Comparison
  8.8 Key Findings and Conclusions
  8.9 References 

8.1 — Objective
The objective of this experiment is to investigate the impact of cold-cache and warm-cache 
conditions on the performance of the padded shared-memory matrix transpose kernel on an 
NVIDIA GeForce RTX 5080 GPU.

Three matrix sizes are selected to evaluate cache behavior when the combined input and output
working set is smaller than, equal to, and larger than the nominal L2 cache capacity.

The analysis focuses on kernel execution time, effective memory bandwidth, L1 and L2 cache 
hit rates, and DRAM traffic. The experiment aims to determine how L2 cache reuse influences 
the performance of a memory-bound CUDA kernel.

8.2 Hardware and L2 Cache Capacity
This experiment is conducted on an NVIDIA GeForce RTX 5080 GPU based on the Blackwell architecture.
## 8.2 Hardware and L2 Cache Capacity

This experiment is conducted on an NVIDIA GeForce RTX 5080 GPU based on the Blackwell architecture.
</pre>
| Hardware specification | Description |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 |
| Architecture | Blackwell |
| Compute Capability | 12.0 |
| L2 Cache Capacity | 64 MiB |
| Global Memory | 16 GB GDDR7 |
<pre>
Unlike the L1 cache, which is private to each Streaming Multiprocessor (SM), the L2 cache is shared across 
all SMs.

Although cold-cache and warm-cache conditions apply to multiple levels of the GPU cache hierarchy, 
this experiment primarily focuses on L2 cache behavior because L2 can retain data across consecutive 
kernel executions.

Understanding the relationship between the matrix working-set size and L2 cache capacity is essential 
for analyzing cache reuse, DRAM traffic, and kernel performance.
   

Since the transpose kernel uses FP32 (float), each matrix element occupies 4 bytes. 
The combined input and output working-set size is:
Working Set = 2 *  W *  H * 4

Matrix size   Input     Output   Working set    Relative to L2
2048 × 2048   16 MiB    16 MiB   32 MiB         50%
4096 × 2048   32 MiB    32 MiB   64 MiB         100%
4096 × 4096   64 MiB    64 MiB   128 MiB        200%

   
8.3 — Experimental Methodology
The two Nsight Compute profiling configurations.
Configuration     Nsight Compute option       Behavior
Cold-cache        --cache-control all         Flushes GPU caches before each kernel
                                              replay iteration
Warm-cache        --cache-control none        Disables profiler-induced cache flushing

--cache-control none allows cache reuse but does not guarantee a fully warmed cache.

8.4 Matrix Working-Set Analysis
8.4.1 Working-Set Calculation
Since the matrix transpose kernel uses FP32 (float), each matrix element occupies 4 bytes.
Each kernel execution logically reads the input matrix and writes the output matrix.

- Input matrix size = W × H × 4 bytes
- Output matrix size = W × H × 4 bytes

Therefore, the combined input and output working-set size is:
Working Set = 2 × W × H × 4 bytes
Working Set = 8 × W × H bytes
Where:
- W: Matrix width
- H: Matrix height

8.4.2 Working-Set Size Across Matrix Dimensions
</pre>
| Matrix Dimensions | Total Elements | Input | Output | Working Set | Relative to L2 Capacity |
|---:|---:|---:|---:|---:|---:|
| 2048 × 2048 | 4,194,304 | 16 MiB | 16 MiB | 32 MiB | 50% |
| 4096 × 2048 | 8,388,608 | 32 MiB | 32 MiB | 64 MiB | 100% |
| 4096 × 4096 | 16,777,216 | 64 MiB | 64 MiB | 128 MiB | 200% |
<pre>
8.4.3 Working-Set Size Relative to L2 Cache Capacity
Three matrix dimensions are selected to investigate different cache-capacity regimes.
- 2048 × 2048: The combined working set is smaller than the nominal L2 cache capacity.
- 4096 × 2048: The combined working set equals the nominal L2 cache capacity.
- 4096 × 4096: The combined working set exceeds the nominal L2 cache capacity.

Fitting within the nominal L2 cache capacity does not guarantee that all data will remain resident in L2. 
Cache replacement policies, memory access patterns, and other memory traffic may affect cache residency.

Working-set diagram:
Working-set size vs. L2 cache capacity
2048 x 2048           |
-----------  32 MiB   |
                      |
4096 x 2048           |
----------------------| 64 MiB
                      |
4096 x 4096           |
----------------------|---------------------- 128 MiB
 Within normal        | Exceeds Capacity 
 Capacity             |
                64 MiB Capacity

   
8.4.4 Expected Cache Behavior and Performance Characteristics
| Matrix Dimensions | Working Set | Expected Cache Regime | Potential Performance Limitation |
|---:|---:|---|---|
| 2048 × 2048 | 32 MiB | Potentially L2-resident | L2 bandwidth or on-chip data movement |
| 4096 × 2048 | 64 MiB | Capacity-sensitive | Combination of L2 and DRAM traffic |
| 4096 × 4096 | 128 MiB | Capacity-exceeding | Potentially DRAM bandwidth |

These expected performance characteristics are theoretical hypotheses based on the relationship between 
the combined working-set size and the nominal L2 cache capacity.

The hypotheses will be evaluated using the measured kernel duration, effective memory bandwidth, L2 
cache hit rate, and DRAM traffic collected from NVIDIA Nsight Compute.


8.5 — Performance Comparison
The comparison table containing all six profiling results.
Matrix size	Cache condition  Duration (µs)   Effective BW (GB/s)   L2 hit rate (%)
2048 × 2048	Cold	           1768.92         17.9834 GB/s          99.91     
2048 × 2048	Warm             1865.86
4096 × 2048	Cold
4096 × 2048	Warm
4096 × 4096	Cold
4096 × 4096	Warm

Duration: Average kernel execution time


</pre>
