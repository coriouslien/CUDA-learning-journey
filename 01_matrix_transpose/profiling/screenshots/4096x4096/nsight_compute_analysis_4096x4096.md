<pre>
 CUDA Matrix Transpose Performance Analysis — 4096 × 4096
GPU: NVIDIA GeForce RTX 5080 — Blackwell, SM 12.0
Implementation: transpose_shared_padded.cu
Profiling tool: NVIDIA Nsight Compute 2025.2.1
Analysis: Cold cache versus warm cache

You have now submitted 97 screenshots covering both profiling configurations, 
including the performance warnings, hardware characteristics, memory hierarchy, 
occupancy, scheduler behavior, warp stalls, and SASS instruction statistics.

This matrix size is particularly important because it demonstrates what happens 
when the combined input and output memory footprint exceeds the GPU's L2 cache 
capacity.

There is also a very interesting result in your measurements: the warm-cache 
execution is significantly slower than the cold-cache execution. Understanding 
why is one of the most valuable parts of this investigation.

I will explain the foundational concepts again where necessary, so that this 
analysis can serve as a standalone study document for your GitHub project. 

1. Executive summary
Cold-cache duration                         Warm-cache duration
109.22 µs                                   140.86 µs
Effective bandwidth: 1,228.87 GB/s          Effective bandwidth: 952.84 GB/s

Warm-cache runtime increase                 Combined matrix footprint
28.97%                                      128 MiB                                      
Compared with cold cache                    2 × L2 cache capacity
1.1 Overall performance comparison
Performance metric	Cold cache	Warm cache
Kernel duration	109.22 µs	140.86 µs
Elapsed cycles	250,431	322,890
SM frequency	2.29 GHz	2.29 GHz
Compute throughput	22.46%	17.42%
Memory throughput (SOL)	90.64%	87.07%
DRAM throughput (SOL)	90.64%	87.07%
Actual DRAM bandwidth	857.31 GB/s	823.89 GB/s
L1/TEX hit rate	0%	0%
L2 overall hit rate	0.09%	0.05%
Theoretical occupancy	100%	100%
Achieved occupancy	95.42%	93.50%
Active warps per scheduler	11.30	11.51
Eligible warps per scheduler	0.19	0.13
Scheduler issue utilization	13.76%	10.31%
Long scoreboard stall cycles	66.06	86.94
Warp cycles per instruction	82.12	111.61
Executed warp instructions	10,878,976	10,878,976
Registers per thread	30	30
Estimated kernel improvement	9.36%	12.93%

Kernel execution duration:
Microseconds — lower is better
Cold cache             109.22 µs
Warm cache             140.86 µs
1.2 Principal findings
- Your kernel is predominantly DRAM memory-bound, rather than compute-bound.
- Both global memory loads and stores are optimally coalesced.
- Shared memory padding is highly effective at avoiding systematic bank conflicts.
- The combined input and output footprint is twice the L2 cache capacity.
- Repeated execution provides practically no matrix-data L2 cache hits in this 
particular profiling experiment.
- The kernel achieves excellent occupancy, but very few resident warps are eligible 
to issue instructions.
- Long scoreboard stalls are the dominant warp stall reason.
- The warm-cache report records considerably more DRAM write traffic.
- Both executions perform exactly the same number of warp-level instructions.
The key lesson is that high occupancy, coalesced memory access, and effective 
shared memory padding do not necessarily eliminate memory latency or DRAM bandwidth 
bottlenecks.

2. Profiling environment and experimental configuration
2.1 Hardware specifications
The following information comes directly from the Session and Device Attributes 
screenshots.
Hardware characteristic	Value
GPU	NVIDIA GeForce RTX 5080
Architecture	Blackwell
Compute capability	12.0
Host processor	AMD Ryzen 9 9900X
Streaming multiprocessors (SMs)	84
Texture processing clusters (TPCs)	42
Warp schedulers per SM	4
Total warp schedulers	336
Threads per warp	32
Maximum threads per SM	1,536
Maximum warps per SM	48
Maximum warps per scheduler	12
Maximum blocks per SM	24
Maximum threads per block	1,024
Registers per SM	65,536
Maximum registers per thread	255
Maximum shared memory per SM	100 KiB
Default maximum shared memory per block	48 KiB
L2 cache capacity	64 MiB
L2 slices	32
Maximum persisting L2 cache size	40 MiB
Global memory bus width	256 bits
Asynchronous copy engines reported	2
Tensor map access supported	Yes
Cluster launch supported	Yes

These hardware characteristics are worth documenting because they explain many of 
the performance limitations observed later in the analysis.
2.2 Software environment
Component	Configuration
Operating system	Ubuntu 24.04
Host architecture	x86-64
CUDA version reported	13.2
Nsight Compute	2025.2.1
Profiling date	December 3, 2026
Precision	FP32
CUDA architecture target	SM 12.0

The profiling environment reports a Ryzen 9 9900X processor. Use that value when 
documenting this particular experiment.
2.3 Cold-cache versus warm-cache profiling configuration
Your Session screenshots confirm that the cache-control settings are correctly 
assigned.

Cold cache:
ncu --set full \
    --cache-control all \
    --launch-skip 10 \
    --launch-count 1 \
    ...


Warm cache:
ncu --set full \
    --cache-control none \
    --launch-skip 10 \
    --launch-count 1 \
    ...


Option	Meaning
--set full	Collect an extensive set of profiling metrics
--cache-control all	Flush GPU caches before profiling replay iterations
--cache-control none	Disable profiler-controlled cache flushing
--launch-skip 10	Skip the first 10 applicable kernel launches
--launch-count 1	Profile one selected kernel launch

An important distinction about warm-cache profiling
--cache-control none does not guarantee that the data is already resident in L2 cache.

It means only that Nsight Compute does not explicitly flush the caches.

Furthermore, --set full can require multiple profiling passes. With kernel replay, 
Nsight Compute may restore modified GPU memory between passes, which can affect the 
cache state. NVIDIA specifically cautions that disabling cache flushing can 
introduce inconsistencies between replay passes. 



Therefore, the most scientifically precise terminology is:
Report name	Actual experimental condition
Cold cache	Cache flushing enabled
Warm cache	Cache flushing disabled

You can continue using cold cache and warm cache in your documentation, provided 
you define them explicitly.
3. Matrix size and L2 cache capacity analysis
This is one of the most important sections of the entire investigation.
3.1 Number of matrix elements
\[
N=4096\times4096
\]

\[
N=16,777,216
\]

Each element is a float:
\[
\text{sizeof(float)}=4\text{ bytes}
\]

The input matrix requires:
\[
16,777,216\times4=67,108,864\text{ bytes}
\]

Therefore:
\[
\text{Input matrix}=64\text{ MiB}
\]

The output matrix also requires 64 MiB.
\[
\boxed{\text{Combined footprint}=128\text{ MiB}}
\]

3.2 Comparison with the RTX 5080 L2 cache
Your device attributes report:
l2_cache_size = 67108864


This is exactly 64 MiB.
Matrix working set versus L2 cache capacity:
FP32 out-of-place matrix transpose
2048 × 2048                                 32 MiB
============-------------|-------------------------
4096 × 2048                                 64 MiB
=========================|-------------------------
4096 × 4096                                128 MiB
===================================================
= input + output 
| 64 MiB L2 capacity

Matrix dimensions	Input	Output	Combined	Percentage of L2
2048 × 2048	16 MiB	16 MiB	32 MiB	50%
4096 × 2048	32 MiB	32 MiB	64 MiB	100%
4096 × 4096	64 MiB	64 MiB	128 MiB	200%

These are theoretical memory footprints, not measured cache residency percentages.
3.3 Why does the 4096 × 4096 matrix behave differently?
Imagine that the kernel repeatedly executes:
transpose_kernel<<<grid, block>>>(d_in, d_out, width, height);


During each execution, it reads the 64 MiB input matrix and writes the 64 MiB 
output matrix.

The input and output together cannot reside entirely in the 64 MiB L2 cache.
Input matrix          Output matrix
  64 MiB               64MiB
    |                    |
    |                    |
    \                    /
     \                  /
      \               /
          L2 Cache
      Capacity: 64 MiB
             |
             V
  Cache replacement and DRAM 
Conceptual cache-capacity model. The exact replacement order and residency of 
individual sectors are hardware-dependent.
This creates conditions favorable to capacity misses and cache eviction.

During repeated kernel execution, data remaining in L2 from one iteration may 
be displaced before the next iteration can reuse it.
Three types of cache misses you should understand
Cache miss	Explanation
Compulsory miss	Data is accessed for the first time and is not cached
Capacity miss	The working set exceeds the available cache capacity
Conflict miss	Data competes for particular cache sets or locations

Your 4096 × 4096 experiment strongly suggests that cache capacity and replacement 
behavior prevent useful reuse between iterations. However, the screenshots do not 
independently classify every miss into these three categories.
3.4 What happens if you repeat the kernel 1,000 times?
Increasing the number of iterations does not increase L2 cache capacity.
for (int i = 0; i < 1000; ++i)
{
    transpose_kernel<<<grid, block>>>(d_in, d_out, width, height);
}


If useful input data is repeatedly evicted before its next access, even 1,000 
executions may provide almost no meaningful L2 reuse.

Repeated execution creates an opportunity for temporal locality. It does not 
guarantee temporal locality will be successfully captured by the cache.

Your warm-cache L2 results provide evidence of precisely this limitation.

4. GPU Speed of Light Throughput analysis
4.1 Overall hardware utilization
Cold-cache versus warm-cache throughput:
Compute (SM)
Cold cache:22.46%
Warm cache:17.42%
L1/TEX:
Cold cache:24.96%
Warm cache:19.36%
L2 cache:
Cold cache:35.98%
Warm cache:28.01%
DRAM:
Cold cache:90.64%
Warm cache:87.07%

Hardware unit	Cold cache	Warm cache	Interpretation
SM throughput	22.46%	17.42%	Relatively low
L1/TEX throughput	24.96%	19.36%	Not saturated
L2 throughput	35.98%	28.01%	Not saturated
DRAM throughput	90.64%	87.07%	Highly utilized

The dominant hardware resource is DRAM.

The evidence indicates that neither the arithmetic pipelines nor the L1 or L2 
processing units are the primary throughput bottleneck.
4.2 Why is compute throughput so low?
Consider the mathematical operation performed by the kernel:
out[x * height + y] = in[y * width + x];


Your actual implementation uses shared memory as an intermediate staging area, 
but the underlying operation is still data movement.

There are integer calculations for addresses, index calculations, bounds checking, 
and synchronization. There is no meaningful floating-point arithmetic on the 
matrix elements.

A matrix multiplication kernel would perform many floating-point operations per 
element. Your transpose kernel simply changes where each element is stored.

Consequently, low compute utilization is expected.
4.3 Throughput breakdown
The warm-cache report provides the following detailed compute pipeline metrics.
Compute metric	Warm cache	Meaning
LSU instructions executed	17.42%	Load/store instruction pipeline
ADU instructions executed	12.62%	Address-related processing
Instructions executed	10.04%	Overall instruction execution rate
Issue active	10.04%	Instruction issue activity
MIO instructions issued	10.01%	Memory and miscellaneous I/O pipeline activity
FMA-heavy pipeline active	9.75%	Activity in the corresponding execution pipeline
IDC request active	8.74%	Immediate constant-cache request activity
ALU-heavy pipeline active	3.31%	Arithmetic and logic processing
FMA pipeline active	1.87%	Activity in the corresponding pipeline
FP64	0%	No double-precision computation
Tensor Core	0%	No matrix multiply-accumulate operations
TMA	0%	No Tensor Memory Accelerator operations

Pipeline activity should not be confused with floating-point arithmetic counts. 
Some execution pipelines support multiple instruction classes.

The presence of FMA-related pipeline activity does not necessarily mean that your 
kernel is performing FP32 fused multiply-add arithmetic.
4.4 DRAM cycles active versus DRAM sectors
Your throughput breakdown also includes two different DRAM metrics:
Metric	Cold cache	Warm cache
DRAM cycles active	90.64%	87.07%
DRAM sectors	81.28%	78.42%

These metrics are not identical.

The first reflects activity in the DRAM hardware relative to the metric's peak 
definition. The second reflects sector-processing throughput.

Therefore, you should not automatically interpret a 90.64% DRAM Speed of Light 
metric as transferring exactly 90.64% of the advertised theoretical memory 
bandwidth.

This distinction becomes important when comparing measured GB/s against GPU 
specifications.

5. Roofline analysis
Your screenshots contain standard floating-point roofline charts, 
single-precision hierarchical roofline charts, and Tensor Core operation statistics.
5.1 Arithmetic intensity
Arithmetic intensity is defined as:
\[
AI=\frac{\text{Floating-point operations}}
{\text{Bytes transferred}}
\]

For a pure matrix transpose:
\[
\text{Useful floating-point operations}=0
\]

Therefore:
\[
AI=0\text{ FLOP/byte}
\]

Although the input elements have type float, moving a floating-point number is 
not a floating-point arithmetic operation.

For example:
float a = in[index];


This is a memory load.
float b = a * 2.0f;


This performs floating-point arithmetic.

Your matrix transpose is fundamentally the former type of workload.
5.2 Understanding the roofline graph:
```text
  Performance (FLOP/s)
   ▲
   │                                    Compute ceiling
   │                            ●─────────────────────────────
   │                          ╱ ┆
   │      Bandwidth ceiling ╱   ┆
   │                      ╱     ┆
   │                    ╱ ░░░░░ ┆       Compute-bound
   │                  ╱ ░░░░░░░ ┆
   │                ╱ ░░░░░░░░░ ┆
   │              ╱ ░░░░░░░░░░░ ┆
   │            ╱ ░░░░░░░░░░░░░ ┆
   │          ╱  Memory-bound ░ ┆
   │        ╱ ░░░░░░░░░░░░░░░░░ ┆
   │      ╱ ░░░░░░░░░░░░░░░░░░░ ┆
   └────────────────────────────┴─────────────────────────────►
                           Ridge point
                  Arithmetic intensity (FLOP/byte)
Conceptual roofline model. Your transpose has zero useful FLOPs, so it does not 
have an ordinary positive-valued performance point on a logarithmic FLOP-based 
roofline.

Normally, the sloping portion represents the memory bandwidth limit, and the 
horizontal portion represents the compute performance limit.

The intersection is called the ridge point.

For matrix transpose, however, an ordinary floating-point roofline is not 
particularly useful for evaluating performance. You should concentrate on memory 
bandwidth instead.
5.3 Why are all Tensor Core metrics zero?
Your screenshots show zero operations for:
Operation type	Usage
FP16 Tensor Core	None
BF16 Tensor Core	None
TF32 Tensor Core	None
FP8 Tensor Core	None
FP4/FP6 Tensor Core	None
INT8 Tensor Core	None
Sparse Tensor Core operations	None
FP64 computation	None

This is entirely expected.

Do not attempt to increase Tensor Core utilization simply because the profiler 
reports zero. Tensor Cores are not necessary for a conventional matrix transpose.

For your current project, GB/s is a more meaningful performance metric than TFLOPS.

6. Memory Workload Analysis — Summary
This section is more important than the floating-point roofline for your particular 
kernel.
6.1 Memory workload metrics
Metric	Cold cache	Warm cache
Memory throughput	857.31 GB/s	823.89 GB/s
Mem Busy	29.16%	22.77%
Max Bandwidth	90.64%	87.07%
Mem Pipes Busy	22.46%	17.42%
L1/TEX hit rate	0%	0%
L2 hit rate	0.09%	0.05%
L2 compression ratio	0	0

6.2 Mem Busy
Mem Busy describes utilization of the relevant memory-processing hardware units.

In your workload, the values are relatively low:
- Cold cache: 29.16%.
- Warm cache: 22.77%.
The internal memory-processing units have considerable available capacity.
6.3 Max Bandwidth
Max Bandwidth indicates the utilization of the most heavily utilized monitored 
memory communication path.

In your reports, DRAM is the dominant contributor.

The values of 90.64% and 87.07% indicate substantial pressure on the device memory 
subsystem.
6.4 Mem Pipes Busy
This metric concerns the throughput of memory instruction execution pipelines.

Your kernel is not approaching the maximum rate at which the SM can execute memory 
instructions.

This does not mean there is no memory bottleneck. The SM can have available 
instruction-processing capacity while the external memory subsystem is already 
heavily utilized.
6.5 How to interpret these three metrics together
Performance situation	Likely limitation
High Mem Busy	Memory-processing hardware
High Max Bandwidth	Memory communication bandwidth
High Mem Pipes Busy	Memory instruction throughput
Low values in all three, high memory stalls	Potential memory latency limitation
Your workload	DRAM bandwidth pressure accompanied by exposed memory latency

You should learn to distinguish these different types of memory bottlenecks. 
Simply describing every memory-intensive kernel as memory-bound is insufficient 
for detailed performance engineering.
7. Memory Workload Analysis — Memory Chart
Your Memory Chart provides direct evidence of how much data moves through the GPU 
memory hierarchy.
Measured memory traffic
FP32 matrix transpose, 4096 × 4096:

          SM / Registers
        16,777,216 elements
          ^        |
67.11 MB  |        | 67.11 MB
          |        V
            L1/TEX
          Hit rate: 0%
          ^        |
67.16 MB  |        | 26.48 MB
          |        V      
      Device memory (DRAM)
      Total: 93.63 MB

^ Read traffic
V Write traffic
Logical global-memory data path. Shared memory staging and minor auxiliary 
traffic are omitted for clarity. MB denotes decimal megabytes.
7.1 Data transferred between the kernel and memory hierarchy
Both configurations report approximately:
Operation	Cold cache	Warm cache
Global load instructions	524,288	524,288
Global store instructions	524,288	524,288
Total global memory instructions	1,048,576	1,048,576
Shared load instructions	524,288	524,288
Shared store instructions	524,288	524,288
Total shared memory instructions	1,048,576	1,048,576

The numbers are identical because the kernel is performing the same algorithm on 
the same matrix dimensions.
7.2 Memory data movement through shared memory
Your kernel conceptually follows this sequence:
Global input matrix
     | LDG
     V 
Thread registers
     | STS
     V 
Shared memory tile[32][33]
     | LDS
     V 
Thread registers
     | STG
     V 
Global output matrix
There is also a block-level synchronization barrier between the shared memory write phase and the shared memory read phase.
SASS instruction	Meaning
LDG	Load from global memory
STS	Store to shared memory
BAR	Barrier synchronization
LDS	Load from shared memory
STG	Store to global memory

This is the conventional register-mediated tiled matrix transpose.

The LDG instruction produces a value in a register. The STS instruction consumes that register value. This creates a data dependency that will become important in the Long Scoreboard analysis.
7.3 Unused memory paths
Your screenshots report no meaningful activity for the following paths.
Memory path	Usage	Reason
Local memory loads	0	No observed local memory load traffic
Local memory stores	0	No observed local memory store traffic
Texture memory	0	Not used
Surface memory	0	Not used
Global-to-shared asynchronous copy	0	Conventional loads and stores used
TMA	0	Not implemented
Distributed shared memory	0	No cluster-based data sharing
Global atomics	0	Not required
Shared atomics	0	Not required
System memory	0 in the illustrated data path	Matrices reside in device memory
Peer GPU memory	0	Single-GPU workload

The zero local memory traffic is particularly encouraging. It is consistent with your earlier compiler resource report showing no register spills.
7.4 Constant caches
The Memory Chart also contains cache structures that are not directly associated with your matrix data.
Cache	General purpose
ICC	Instruction constant cache
DCC	Data constant cache
IDC	Immediate constant cache
GCC	Global constant cache

Your warm-cache report shows approximately 98.96% DCC hit rate, 99.62% IDC hit rate, and 84.56% GCC hit rate.

These high hit rates do not contradict the near-zero L1 and L2 matrix-data hit rates.

CUDA kernels use constants for parameters, addresses, descriptors, and other instruction-related information. Such information may be reused heavily even when the matrix elements themselves are not reused.

Always identify which cache and which population of requests a hit-rate metric describes.
8. Shared Memory Analysis
This is where you can verify whether your padded shared memory implementation achieves its intended purpose.
8.1 Shared memory performance statistics
Metric	Cold cache	Warm cache
Shared load instructions	524,288	524,288
Shared load requests	524,288	524,288
Shared load wavefronts	525,231	524,888
Shared load bank conflicts	632	512
Shared load % Peak	2.50%	1.94%
Shared store instructions	524,288	524,288
Shared store requests	524,288	524,288
Shared store wavefronts	524,288	524,288
Shared store bank conflicts	0	0
Shared store % Peak	2.50%	1.94%
Other wavefronts	278,611	278,421
Other bank conflicts	459	24
Total bank conflicts	1,091	536
Total shared memory % Peak	6.32%	4.90%

8.2 What is a shared memory bank?
Shared memory is organized into 32 banks for the ordinary 32-bit access pattern under consideration.

For a float array, a simplified bank mapping is:
\[
\text{Bank ID}=
\left(\frac{\text{Byte address}}{4}\right)\bmod32
\]

Consecutive 32-bit words map to consecutive banks.

If the threads of a warp access different addresses belonging to the same bank, those accesses may need to be serviced in multiple steps. This is called a shared memory bank conflict.
8.3 Why does padding work?
Without padding:
__shared__ float tile[32][32];


With padding:
__shared__ float tile[32][33];


When reading a column, the stride changes from 32 elements to 33 elements.
Shared memory bank mapping
Column access by the 32 lanes of one warp
Unpadded [32][32]Padded [32][33]
      
Warp lanes:
0   1   2   3   4   5   6   7   8   9   10   11   12   13   14   15
16  17  18  19  20  21  22  23  24  25  26   27   28   29   30   31
             Stride = 33 words
                 |
                 |
                 V
Bank accessed by each lane
0   1   2   3   4   5   6   7   8   9   10   11   12   13   14   15
16  17  18  19  20  21  22  23  24  25  26   27   28   29   30   31     
         32 different banks
        \[
(33\times lane)\bmod32=lane
\]
All lanes access different banks for this column.
For another column, the bank IDs rotate accordingly, but the same conflict-avoidance principle applies.

The additional shared memory cost is very small.
\[
32\times32\times4=4096\text{ bytes}
\]

\[
32\times33\times4=4224\text{ bytes}
\]

The padding consumes only:
\[
4224-4096=128\text{ bytes}
\]

That is a 3.125% increase in shared memory allocation.
8.4 What is a wavefront?
You should distinguish four terms.
Term	Meaning
Instruction	An executed machine instruction
Request	A memory operation submitted to the memory subsystem
Sector	A 32-byte unit used in cache and global memory accounting
Wavefront	A unit of work processed by the L1/TEX or shared memory hardware

A request may require multiple wavefronts. These wavefronts represent work that must be serviced separately. 
NsightCompute+1


For your ordinary conflict-free 32-bit shared memory access, the desired behavior is approximately one wavefront per request.
8.5 Calculate the shared load wavefront overhead
Cold cache:
\[
\frac{525231}{524288}\approx1.00180
\]

Warm cache:
\[
\frac{524888}{524288}\approx1.00114
\]

Metric	Cold cache	Warm cache
Shared load wavefronts per request	1.00180	1.00114
Excess over one wavefront per request	0.180%	0.114%
Shared store wavefronts per request	1.00000	1.00000

These numbers are excellent.
8.6 Why are bank conflicts not exactly zero?
You may reasonably ask:
I used padding to eliminate shared memory bank conflicts. Why does Nsight Compute still report 632 or 512 shared load bank conflicts?

The mathematical bank mapping eliminates the systematic column-access conflict associated with a stride of 32 words.

However, the observed hardware counters are not necessarily limited to that simple address-mapping model. Hardware arbitration, counter definitions, and other shared-memory subsystem activity may contribute.

The screenshots do not establish the exact source of the residual counts.

You should therefore avoid claiming that every measured bank conflict has been eliminated.

A more accurate conclusion is:

The padded shared memory layout successfully avoids systematic bank conflicts, with measured shared load wavefront overhead below 0.2% and zero recorded shared store bank conflicts.

I would not spend significant time trying to eliminate these small residual counts in your current implementation. Shared memory is clearly not your primary bottleneck.

9. L1/TEX Cache Analysis
9.1 Global memory load and store statistics
The following values are identical in both reports.
Metric	Global load	Global store
Instructions	524,288	524,288
Requests	524,288	524,288
Sectors	2,097,152	2,097,152
Sectors per request	4	4
Bytes	67,108,864	67,108,864
Hit rate	0%	0%
Sector misses to L2	2,097,152	2,097,152

9.2 Why are there 524,288 global load instructions?
Each warp contains 32 threads.

For a scalar FP32 load, a fully participating warp loads:
\[
32\times4=128\text{ bytes}
\]

The entire input matrix contains 16,777,216 elements.

Therefore:
\[
\frac{16,777,216}{32}=524,288
\]

This precisely matches the profiler's global load instruction count.

The same calculation applies to the global store instruction count.
9.3 Why are four sectors per request ideal?
One sector is 32 bytes.

Each warp loads 128 bytes:
\[
\frac{128}{32}=4\text{ sectors}
\]

Fully coalesced FP32 warp access:
32 threads x 4 bytes = 128 bytes
= = = = = = = =  - - - - - - - -  = = = = = = = =  - - - - - - - - 
      |                 |               |               |
   Sector 0          Sector 1       Sector 2         Sector 3 
   32 B              32 B           32 B             32 B
  One aligned warp request -> four sectors
Your profiler confirms:
Global Load  Sectors/Request = 4
Global Store Sectors/Request = 4


For aligned, fully participating scalar FP32 warps, this is the optimal result.
9.4 Verify the total sector count
\[
524,288\times4=2,097,152
\]

Convert the sectors to bytes:
\[
2,097,152\times32=67,108,864
\]

This exactly equals the size of one matrix.

You have now mathematically verified the following relationship:
Measurement	Value
Elements	16,777,216
Warp-level global load instructions	524,288
Global load sectors	2,097,152
Global load bytes	67,108,864

There is no evident excess sector traffic in the matrix's global loads and stores.
9.5 Why is the L1 hit rate zero despite perfect coalescing?
This is an essential distinction.

Coalescing describes how efficiently threads within a warp combine their memory accesses.

Cache reuse describes whether requested data is already resident in cache.

A warp can load 32 adjacent floating-point elements perfectly while requesting data that has never been accessed before.

The resulting transaction is fully coalesced but still produces cache misses.
Property	Your kernel
Spatial access efficiency	Excellent
Temporal reuse of matrix data	Very low
L1 hit rate	0%
Global sectors per request	Optimal

A cache hit rate of zero does not imply that your global memory access pattern is inefficient.

For a streaming workload such as a large matrix transpose, every input element is typically read once and every output element is written once per execution.

Consequently, there is little intrinsic opportunity for reuse within the same kernel invocation.

10. L2 Cache Analysis
10.1 L2 matrix-data statistics
Metric	Cold cache	Warm cache
L1/TEX load requests to L2	524,288	524,288
L1/TEX load sectors	2,097,152	2,097,152
L1/TEX load hit rate	0%	0%
L1/TEX store requests to L2	524,288	524,288
L1/TEX store sectors	2,097,152	2,097,152
L1/TEX store hit rate	0%	0%
Total L1/TEX bytes at L2	134,217,728	134,217,728
L1/TEX total hit rate	0%	0%

This is one of your most significant observations.

The matrix-related requests show no measured L2 hits in either profiling configuration.
10.2 Overall L2 GPU statistics
Metric	Cold cache	Warm cache
GPU total requests	1,051,643	1,051,436
GPU total sectors	4,198,100	4,212,687
GPU total bytes	134,339,200	134,805,984
GPU total throughput	1,230.03 GB/s	956.99 GB/s
GPU total hit rate	0.09%	0.05%
L1/TEX total throughput	1,228.92 GB/s	952.82 GB/s

The L2 GPU Total row includes a broader population of memory requests than the L1/TEX matrix load and store rows.

Therefore, the small nonzero overall L2 hit rates do not prove that your matrix elements benefited from cache reuse.

The more relevant measurements for your question are:
L1/TEX Load Hit Rate  = 0%
L1/TEX Store Hit Rate = 0%


10.3 Why does the warm-cache report have a lower L2 hit rate?
One might expect:
Warm-cache hit rate > Cold-cache hit rate


However, your measurement is:
Cold-cache overall L2 hit rate = 0.09%
Warm-cache overall L2 hit rate = 0.05%


Both values are effectively near zero.

I would not interpret the 0.04 percentage-point difference as evidence that cold cache provides superior matrix-data reuse.

The relevant matrix-data hit rates are zero in both cases. The small difference in the GPU Total row can arise from differences in auxiliary traffic and profiling conditions.
10.4 L2 cache eviction policies
Your screenshots also show the following eviction policies.
Policy	General purpose
First	Give data relatively low retention priority
Last	Give data relatively high retention priority
Normal	Use ordinary eviction priority
Normal Demote	Allow data to be demoted in retention priority

Your matrix load and store sectors overwhelmingly use the Normal policy.

There is no evidence in these screenshots that your kernel explicitly applies a persisting L2 cache policy to the input matrix.

Your GPU reports a maximum persisting L2 cache size of 40 MiB. The input matrix alone is 64 MiB.

Therefore, a persistence strategy would not allow the entire input matrix to fit within that maximum persisting allocation. You could investigate retaining selected regions later, but that is an advanced experiment rather than a necessary correction to your current kernel.

11. Device Memory — DRAM Traffic Analysis
This is probably the most important quantitative finding in your entire 4096 × 4096 investigation.
11.1 Exact DRAM measurements
Metric	Cold cache	Warm cache
DRAM read sectors	2,098,632	2,112,464
DRAM write sectors	827,352	1,514,304
Total DRAM sectors	2,925,984	3,626,768
DRAM read bytes	67,156,224	67,598,848
DRAM write bytes	26,475,264	48,457,728
Total DRAM bytes	93,631,488	116,056,576
Read throughput	614.89 GB/s	479.89 GB/s
Write throughput	242.41 GB/s	344.00 GB/s
Total throughput	857.31 GB/s	823.89 GB/s

Actual DRAM traffic
Decimal MB transferred during the profiled execution:
Cold cache:                   93.63 MB
==============67.16================----------26.48---------
Warm cache: 116.06 MB
==============67.60================-------------48.46-------------
= Reads
- Writes
      
Increase in DRAM writes        Increase in total DRAM traffic
83.03%                         23.95%

11.2 What actually changed?
The cold-cache and warm-cache configurations execute exactly the same algorithm.

Nevertheless:
Change from cold to warm	Difference
Additional DRAM read bytes	442,624
Additional DRAM write bytes	21,982,464
Additional total DRAM bytes	22,425,088
DRAM read traffic increase	0.66%
DRAM write traffic increase	83.03%
Total DRAM traffic increase	23.95%
Kernel duration increase	28.97%

The vast majority of the additional measured DRAM traffic comes from writes, not reads.

This observation gives us a much stronger explanation for the runtime difference than simply stating that the L2 cache is too small.
11.3 Why are DRAM write bytes smaller than global store bytes?
Both configurations report:
Global Store Bytes = 67,108,864


But the device memory table reports:
Cold DRAM Store Bytes = 26,475,264
Warm DRAM Store Bytes = 48,457,728


Why does the GPU execute 64 MiB of logical global stores without recording 64 MiB of DRAM writes?

The important distinction is between:
- A store issued by the kernel.
- A store processed by the L2 cache.
- A physical write sent from the memory subsystem to DRAM.
These events do not necessarily occur at the same moment.
11.4 Understanding dirty cache lines and write-back
A clean cache line contains data consistent with its backing memory.

A dirty cache line contains modified data that has not yet been fully written back to its backing memory.

1. Kernel writes an output value
L2 cache                DRAM
Value = 10            Value = 10
      
2. Modified cache line is dirty
L2 cache - dirty        DRAM
Value = 25            Value = 10
      
3. Cache write-back occurs
L2 cache   ---->       DRAM
Value = 25            Value = 25
Simplified write-back cache model. This illustrates the principle, not the exact cache-line state captured in your reports.

A dirty cache line may be written back when it is evicted or when other hardware mechanisms require the data to be propagated.

Consequently, the amount of physical DRAM write traffic recorded during a kernel's measurement interval can differ from the logical store volume.
11.5 Does the difference mean that exactly 40.63 MB remains in L2?
For cold cache:
\[
67,108,864-26,475,264=40,633,600
\]

For warm cache:
\[
67,108,864-48,457,728=18,651,136
\]

These are differences between the logical store volume and the measured physical DRAM write volume.

Do not interpret these differences as exact measurements of how much dirty output data remains in L2.

Reasons include cache write-back timing, pre-existing dirty lines, auxiliary traffic, and profiling replay behavior.

The screenshots provide traffic counters, not a complete inventory of individual cache lines.
11.6 Why might warm-cache execution produce more DRAM writes?
A plausible explanation is that the warm-cache experiment starts with a different cache state, potentially containing dirty output data or other resident data from preceding work or profiler replay.

As the next transpose executes, it places additional pressure on the already occupied cache. This may cause more write-backs during the measured interval.

The cold-cache configuration, by contrast, begins its profiling passes with flushed caches, potentially moving some write-back work outside the measured interval.

This is a strong hypothesis consistent with your measurements, but it is not conclusively established by the screenshots alone.

Because you used --set full, profiling replay must also be considered.

12. Why is the warm-cache kernel slower?
Now we can connect the evidence.

The warm-cache report records:
- 23.95% more DRAM traffic.
- 31.61% more long scoreboard stall cycles per issued instruction.
- Approximately 3.90% lower measured DRAM bandwidth.
- 28.97% longer kernel duration.
There is a particularly useful mathematical relationship.
12.1 Runtime relationship
For a memory-intensive workload:
\[
T\approx\frac{\text{DRAM traffic}}{\text{DRAM bandwidth}}
\]

For cold cache:
\[
T_c\approx\frac{93,631,488}{857.31\times10^9}
\]

\[
T_c\approx109.22\ \mu s
\]

For warm cache:
\[
T_w\approx\frac{116,056,576}{823.89\times10^9}
\]

\[
T_w\approx140.86\ \mu s
\]

The runtime ratio becomes:
\[
\frac{T_w}{T_c}
=
\frac{116,056,576}{93,631,488}
\times
\frac{857.31}{823.89}
\]

\[
\approx1.2395\times1.0406
\]

\[
\boxed{\frac{T_w}{T_c}\approx1.2897}
\]

This matches the measured runtime increase of approximately 28.97%.

This calculation is a decomposition of the measured runtime, not independent proof of causality, because the reported bandwidth is itself calculated using traffic and duration.

Nevertheless, it demonstrates quantitatively that the increased measured traffic is a major difference between the two profiling conditions.
12.2 Probable performance relationship
128 MiB matrix footprint
64 MiB L2 capacity
        |
        V
Limited cache reuse and replacement pressure
Potential explanation supported by the hit rates
        |
        V
Additional measured DRAM traffic
93.63 MB -> 116.06 MB
        |
        V
Increased memory dependency stalls
66.06 -> 86.94 cycles per instruction
        |
        V
Fewer eligible warps
0.19 → 0.13 per scheduler
        |
        V
Longer execution duration
109.22 → 140.86 µs
Proposed explanation of the observed performance differences. The exact cache write-back and replay contributions still require controlled experiments.
This is much more useful than simply saying that warm cache is slower because the matrix does not fit in L2.

13. Effective Memory Bandwidth versus Actual DRAM Bandwidth
You should fully understand this distinction before documenting your performance results.
13.1 Effective memory bandwidth
Effective bandwidth measures the amount of useful algorithmic data movement divided by execution time.

For an out-of-place transpose:
\[
BW_{\text{effective}}=
\frac{2\times W\times H\times\text{sizeof(float)}}{T}
\]

The factor of two represents reading the input and writing the output.
Cold cache
\[
BW_{\text{effective}}=
\frac{134,217,728}{109.22\times10^{-6}}
\]

\[
\boxed{BW_{\text{effective}}\approx1228.88\ GB/s}
\]

Warm cache
\[
BW_{\text{effective}}=
\frac{134,217,728}{140.86\times10^{-6}}
\]

\[
\boxed{BW_{\text{effective}}\approx952.84\ GB/s}
\]

13.2 Actual DRAM bandwidth
Actual DRAM bandwidth uses the physical device-memory traffic reported by the performance counters.
\[
BW_{\text{DRAM}}=
\frac{\text{DRAM read bytes}+\text{DRAM write bytes}}{T}
\]

Effective bandwidth versus DRAM bandwidth
GB/s
= Effect  
- DRAM
Cold cache
==================================================== 1228.88
-----------------------------------------             857.31
Warm cache
========================================             952.84
---------------------------------                    823.89
Bandwidth	Cold cache	Warm cache
Effective bandwidth	1,228.88 GB/s	952.84 GB/s
Actual DRAM bandwidth	857.31 GB/s	823.89 GB/s

13.3 Can effective bandwidth exceed physical memory bandwidth?
Yes.

Effective bandwidth accounts for the algorithm's useful reads and writes. Physical DRAM bandwidth accounts for the data actually transferred to and from device memory during the measurement.

Cache servicing, deferred write-back, and other memory hierarchy effects can cause these values to differ.

In your cold-cache experiment, the high effective bandwidth does not indicate that the GPU physically transferred 1,228.88 GB/s through its DRAM interface.

You should always label the two bandwidth measurements separately in your GitHub documentation.
13.4 Interactive bandwidth calculator
You can use this calculator to study the relationship among matrix dimensions, cache capacity, execution time, and effective bandwidth.
??
14. Launch Statistics
14.1 Kernel launch configuration
Metric	Value
Grid dimensions	(128, 128, 1)
Block dimensions	(32, 8, 1)
Total blocks	16,384
Threads per block	256
Total launched threads	4,194,304
Registers per thread	30
Static shared memory	4,224 bytes/block
Dynamic shared memory	0
Driver shared memory	1,024 bytes/block
Shared memory configuration	65,536 bytes
Number of SMs	84
Waves per SM	32.51
Cluster size	0

14.2 Verify the grid dimensions
Your tile dimensions are:
constexpr int TILE_DIM = 32;
constexpr int BLOCK_ROWS = 8;


Therefore:
\[
Grid_X=\frac{4096}{32}=128
\]

\[
Grid_Y=\frac{4096}{32}=128
\]

\[
\text{Total blocks}=128\times128=16,384
\]

14.3 Number of elements processed by each thread
Each block contains:
\[
32\times8=256\text{ threads}
\]

Each block processes:
\[
32\times32=1024\text{ elements}
\]

Therefore:
\[
\frac{1024}{256}=4\text{ elements/thread}
\]

This is thread coarsening.

Rather than launching 1,024 threads for each tile, you launch 256 threads and let each thread process four matrix elements.
14.4 Total number of warps
Each block contains:
\[
\frac{256}{32}=8\text{ warps}
\]

The complete grid contains:
\[
16,384\times8=131,072\text{ warps}
\]

This number will become important when analyzing SASS instructions.
14.5 What are waves per SM?
Your GPU supports a maximum of 48 resident warps per SM.

Each block contains eight warps.

Therefore:
\[
\frac{48}{8}=6\text{ resident blocks/SM}
\]

Across the entire GPU:
\[
84\times6=504\text{ resident blocks}
\]

The grid contains 16,384 blocks.
\[
\text{Waves}=
\frac{16,384}{504}
\]

\[
\boxed{\text{Waves per SM}=32.51}
\]

This matches Nsight Compute precisely.
Conceptual grid execution waves:
1   2   3   4   5   6   7   8   9   10   11
12  13  14  15  16  17  18  19  20  21   22
23  24  25  26  27  28  29  30  31  32   <strong>33</strong> <== 33 partial
32 full-capacity waves + a partial final wave
Capacity-based model, not a literal synchronized schedule. Blocks can be scheduled as resources become available.


You have a sufficiently large grid to keep all 84 SMs occupied with substantial work.

This is not a small-grid utilization problem.

15. Occupancy Analysis
15.1 Occupancy measurements
Metric	Cold cache	Warm cache
Theoretical occupancy	100%	100%
Achieved occupancy	95.42%	93.50%
Theoretical active warps per SM	48	48
Achieved active warps per SM	45.80	44.88

These are excellent occupancy results.

However, as we will see, excellent occupancy does not guarantee excellent instruction issue efficiency.
15.2 Occupancy resource limits
Both reports provide the following block limits.
Resource	Maximum blocks per SM
Registers	8
Shared memory	12
Warps	6
Hardware block limit	24
Barriers	24

The actual residency limit is the minimum of these values.
\[
\min(8,12,6,24,24)=6
\]

Therefore, the determining resource is the maximum resident warp capacity.
Maximum resident blocks by resource:
Register              8
Shared Memory         12
Warps                 6
SM block limit        24
Barriers              24
The six-block warp limit determines maximum residency for the current launch configuration.
15.3 Register usage
You use 30 registers per thread.

A simplified calculation gives:
\[
30\times256=7680\text{ registers/block}
\]

Actual register allocation must also account for hardware allocation granularity.

The profiler determines that registers permit eight resident blocks per SM.

Because the maximum warp capacity permits only six blocks, registers are not currently limiting theoretical occupancy.
Should you reduce register usage from 30 to 20?
Not simply to increase occupancy.

You already have 100% theoretical occupancy.

Reducing registers unnecessarily might cause spilling or reduce instruction-level parallelism.

The objective is not the lowest possible register count. It is the best kernel performance while maintaining sufficient occupancy and avoiding undesirable resource pressure.
15.4 Impact of varying register count
Your occupancy chart shows approximately:
Registers per thread	Theoretical occupancy
Up to 40	100%
41–48	83.33%
49–64	66.67%
65–80	50%
81–128	33.33%
Above 128	16.67%

These values apply to the current block configuration and the occupancy model displayed by Nsight Compute.

The step-shaped curve results from discrete resource allocation: an additional register can eventually prevent an entire block from fitting on an SM.
15.5 Impact of varying block size
Your chart demonstrates that increasing block size does not monotonically increase occupancy.
??
This explains why a 1,024-thread block is not necessarily better than a 256-thread block.

For your matrix transpose, 256 threads is a reasonable configuration.
15.6 Impact of varying shared memory usage
Your kernel uses:
Static shared memory = 4,224 bytes
Driver shared memory = 1,024 bytes
Configured shared memory = 65,536 bytes


Your current allocation is well within the amount required to maintain six resident blocks.

The occupancy chart shows that increasing shared memory allocation eventually decreases the number of resident blocks.

This will become relevant when implementing double-buffered or multistage asynchronous memory transfer.
15.7 Impact of varying block barriers
Your barrier graph shows 100% theoretical occupancy at the current barrier resource usage.

Although a barrier can cause execution stalls, the current number of allocated barrier resources does not limit resident blocks.

These are two different concepts:
Concept	Meaning
Barrier resource limitation	Hardware barrier allocation prevents additional resident blocks
Barrier execution stall	Warps wait for other threads or warps to reach synchronization

Your kernel experiences barrier stalls without being limited by barrier resource allocation.
15.8 Cluster occupancy
The cluster-related fields report zero, and the cluster occupancy chart is empty.

Your kernel is not launched using explicit thread block clusters.

This does not mean the GPU has zero occupancy or that your GPU cannot support clusters.

The achieved SM occupancy values of 95.42% and 93.50% are the relevant measurements for your conventional kernel.

16. Compute Workload Analysis
16.1 Understanding IPC
IPC stands for instructions per cycle.
Metric	Cold cache	Warm cache
Executed IPC, elapsed	0.52	0.40
Executed IPC, active	0.55	0.41
Issued IPC, active	0.55	0.41
SM Busy	13.75%	10.17%
Issue Slots Busy	13.75%	10.17%

Your GPU contains four warp schedulers per SM.

The maximum aggregate issue capacity reported is:
\[
4\text{ warp instructions/SM/cycle}
\]

Cold cache:
\[
\frac{0.55}{4}\times100\approx13.75\%
\]

Warm cache:
\[
\frac{0.41}{4}\times100\approx10.25\%
\]

The latter is close to the reported 10.17%, with the difference resulting from rounding and metric details.
16.2 Active cycles versus elapsed cycles
Elapsed cycles represent the measurement period in the relevant clock domain.

Active cycles represent cycles during which the measured hardware unit is considered active.

A hardware unit can be active without issuing an instruction in every cycle.

For example, an SM can contain resident warps waiting for global memory.

This explains why SM active-cycle counts may be high while instruction issue utilization is low.

17. Scheduler Statistics
This is another section you should study thoroughly.
17.1 Scheduler comparison
Metric	Cold cache	Warm cache
Maximum warps per scheduler	12	12
Theoretical warps per scheduler	12	12
Active warps per scheduler	11.30	11.51
Eligible warps per scheduler	0.19	0.13
Issued warps per scheduler	0.14	0.10
No eligible warp	86.24%	89.69%
One or more eligible warps	13.76%	10.31%
Issue activity	0.137639	0.103129
Cycles between scheduler issues	7.3	9.7

Warp availability per scheduler:
Maximum warps: 
Cold cache:
Warm cache:
Active warps:
Cold cache:
Warm cache:
Eligible warps:
Cold cache:
Warm cache:
Issued warps:
Cold cache:
Warm cache:




  



  

  
</pre>
