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
In the context of the matrix transpose experiment, we are primarily interested in the L2 cache.

8.3 — Experimental Methodology
The two Nsight Compute profiling configurations.
Configuration     Nsight Compute option       Behavior
Cold-cache        --cache-control all         Flushes GPU caches before each kernel
                                              replay iteration
Warm-cache        --cache-control none        Disables profiler-induced cache flushing

--cache-control none allows cache reuse but does not guarantee a fully warmed cache.

8.5 — Performance Comparison
The comparison table containing all six profiling results.
Matrix size	Cache condition  Duration (µs)   Effective BW (GB/s)   L2 hit rate
2048 × 2048	Cold	           1768.92         17.9834 GB/s
2048 × 2048	Warm             1865.86
4096 × 2048	Cold	—	—	—
4096 × 2048	Warm	—	—	—
4096 × 4096	Cold	—	—	—
4096 × 4096	Warm	—	—	—

Duration: Average kernel execution time
</pre>
