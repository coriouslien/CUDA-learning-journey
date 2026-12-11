<pre>
CUDA Matrix Transpose Performance Analysis
4096 × 2048 — Padded Shared Memory, Cold Cache vs. Warm Cache
NVIDIA GeForce RTX 5080 — Blackwell Architecture (SM 12.0)
Profiling tool: NVIDIA Nsight Compute 2025.2.1
Kernel: transpose_shared_padded.cu

You have finished submitting all 93 screenshots: 46 cold-cache screenshots and 47 warm-cache screenshots.

I will approach this as a comprehensive GPU performance engineering study, rather than simply reporting which configuration is faster. The objective is to understand why the GPU behaves the way it does, how the different hardware resources interact, how to identify performance bottlenecks, and how to determine whether further optimization is worthwhile.

I will also explain foundational concepts again, even if we covered them in the 2048 × 2048 matrix analysis.

One small correction: your messages say 4094 × 2048, but your report filenames, launch configuration, and measured global-memory traffic confirm that the actual matrix is 4096 × 2048. I will use that dimension throughout this analysis.
1. Executive summary
Cold-cache execution                   Warm-cache execution
40.70 µs                               35.01 µs
92,903 elapsed cycles                  13.98% lower execution time

Cold-cache effective bandwidth         Warm-cache effective bandwidth
1,648.87 GB/s                          1,916.85 GB/s

Kernel execution duration
Cold cache  40.70 µs
Warm cache  35.01 µs
Lower execution duration is better.
1.1 Major performance metrics
Metric	Cold cache	Warm cache
Kernel duration	40.70 µs	35.01 µs
Elapsed cycles	92,903	79,845
SM frequency	2.28 GHz	2.28 GHz
Compute throughput	30.29%	35.26%
Memory throughput	94.15%	88.77%
L1/TEX throughput	33.66%	41.50%
L2 throughput	49.04%	54.97%
DRAM throughput	94.15%	88.77%
L1/TEX hit rate	0%	0%
L2 hit rate (summary)	0.17%	59.21%
DRAM bandwidth	889.21 GB/s	838.36 GB/s
Registers per thread	30	30
Theoretical occupancy	100%	100%
Achieved occupancy	91.63%	102.65%*
Active warps per scheduler	11.04	9.23
Eligible warps per scheduler	0.30	0.36
Scheduler issue utilization	18.95%	19.74%
Long scoreboard stall cycles	45.10	28.20
Executed warp instructions	5,439,488	5,439,488
Estimated optimization opportunity	5.85%	11.23%

\* The reported warm-cache occupancy of 102.65% is physically impossible under the documented 48-warps-per-SM limit. This is a measurement inconsistency, not evidence that the GPU exceeded its hardware capacity. We will investigate it separately.
1.2 Initial conclusions
The screenshots support six important observations.
- Your kernel is predominantly memory-bound, with DRAM being the most highly utilized memory resource in both reports.
- Your global-memory loads and stores are efficiently coalesced.
- Shared-memory padding is working as intended at the algorithmic level, and reported shared-memory conflicts are very small relative to the workload.
- L2 cache reuse is associated with a reduction in execution duration and long scoreboard stalls.
- High occupancy does not necessarily produce high instruction-issue utilization.
- Some warm-cache metrics are internally inconsistent and should not be accepted without validation.
The last observation is especially important. A CUDA/HPC software engineer needs to know not only how to read profiler results, but also when not to trust them.

2. Hardware and software configuration
Before analyzing performance, you should understand the hardware resources available to the kernel.

The Session and Device Attributes screenshots provide the following information.
2.1 Hardware specifications
Hardware attribute	Value
GPU	NVIDIA GeForce RTX 5080
Architecture	Blackwell
Compute capability	12.0
Streaming multiprocessors (SMs)	84
Texture processing clusters (TPCs)	42
Warp schedulers per SM	4
Total warp schedulers	336
Threads per warp	32
Maximum resident warps per SM	48
Maximum resident warps per scheduler	12
Maximum resident threads per SM	1,536
Maximum threads per block	1,024
Maximum resident blocks per SM	24
Registers per SM	65,536
Maximum shared memory per SM	100 KiB
L2 cache capacity	64 MiB
L2 cache slices	32
Memory bus width	256 bits
Nominal memory bandwidth	Approximately 960 GB/s
Maximum reported GPU frequency	2.64 GHz
Profiled SM frequency	2.28 GHz
Asynchronous copy engines	2
Tensor map access supported	Yes
Cluster launch supported	Yes

NVIDIA's Blackwell Tuning Guide confirms that compute capability 12.0 supports a maximum of 48 concurrent warps per SM, whereas compute capability 10.0 supports 64. 
Blackwell Tuning Guide 13.5 documentation+1


This distinction is important because Blackwell data-center GPUs and Blackwell GeForce GPUs do not have identical resource limits.
2.2 SM organization
One RTX 5080 Streaming Multiprocessor
SMSP 0           SMSP 1           SMSP 2           SMSP 3
Warp             Warp             Warp             Warp
Scheduler        Scheduler        Scheduler        Scheduler
= = = =          = = = =          = = = =          = = = =
= = = =          = = = =          = = = =          = = = =
= = = =          = = = =          = = = =          = = = =
= = = =          = = = =          = = = =          = = = =
12 Warps slots   12 Warps slots   12 Warps slots   12 Warps slots
Execution units  Execution units  Execution units  Execution units
          65,536 register across the SM
      L1/TEX catch and shared-memory resources
      Shared memory: up to 100 KiB per SM
Conceptual organization showing scheduler and resident-warp capacity, not a physical chip floor plan.

An SM is divided into four SM subpartitions (SMSPs). Each has a warp scheduler capable of managing up to 12 resident warps.

Therefore:
\[
4\times12=48\text{ warps per SM}
\]

\[
48\times32=1,536\text{ threads per SM}
\]

Across all 84 SMs:
\[
84\times48=4,032\text{ resident warps}
\]

\[
4,032\times32=129,024\text{ resident threads}
\]

These are hardware capacity limits, not the number of warps or threads necessarily executing instructions simultaneously.
2.3 Software environment
Attribute	Reported value
Host processor	AMD Ryzen 9 9900X, 12 cores
Host architecture	x86-64
Operating system	Ubuntu 24.04 series
CUDA version reported in session	13.2
Nsight Compute	2025.2.1.0
Profiling date	December 3, 2026
Application	transpose_shared_padded
Cold-cache report	padded_4096x2048_cold.ncu-rep
Warm-cache report	padded_4096x2048_warm.ncu-rep

For your GitHub documentation, use the hardware information from these actual profiling sessions.

Privacy consideration: Your Session screenshots expose your hostname, local IP addresses, IPv6 addresses, and home-directory path. I recommend redacting these before making the screenshots publicly available on GitHub.

3. Profiling methodology
Your Session screenshots confirm that the cold and warm configurations use the correct cache-control options.
3.1 Cold-cache configuration
--set full
--cache-control all
--launch-skip 10
--launch-count 1


--cache-control all instructs Nsight Compute to flush GPU caches before each kernel replay pass.

The purpose is to reduce the influence of data cached by previous kernel executions and improve reproducibility.
3.2 Warm-cache configuration
--set full
--cache-control none
--launch-skip 10
--launch-count 1


--cache-control none prevents Nsight Compute from explicitly flushing the GPU caches.

This permits cache reuse, but it does not guarantee that all matrix data is cached.
Option	Meaning
--set full	Collect an extensive set of profiling sections
--cache-control all	Flush GPU caches between replay passes
--cache-control none	Do not explicitly flush caches
--launch-skip 10	Skip the first 10 eligible kernel launches
--launch-count 1	Profile one subsequent eligible kernel launch

3.3 Understanding kernel replay
This is one of the most important subjects in your current analysis.

Nsight Compute cannot collect every hardware performance counter in one execution. It may therefore execute the selected kernel multiple times, collecting different counter groups in different passes.
Kernel replay and cache control:
Flush caches       Flush caches       Flush caches
   |                   |                  |
   V                   V                  V
Replay 1    -->    Replay 2  -->      Replay 3
Counter group 1    Counter group 2    Counter group 3

Warm cache - cache-control none
Cache state 1        Cache state 2        Cache state 3
    |                     |                   |
    V                     V                   V
Replay 1    -->      Replay 2  -->        Replay 3
Counter group 1      Counter group 2      Counter group 3
With cache flushing disabled, cache contents can change between replay passes.

Nsight Compute can preserve and restore relevant device-memory contents during kernel replay, but it cannot equivalently restore hardware cache contents. This means that metrics collected in different warm-cache replay passes may reflect different cache states. 
NsightCompute+1


This is particularly relevant because your warm-cache report contains multiple inconsistent metrics.

You should document these conditions as:
- Cold-cache profiling: profiler-controlled cache flushing enabled.
- Warm-cache profiling: profiler-controlled cache flushing disabled.
The second does not necessarily mean a fully warmed cache.

4. Mathematical analysis of the workload
You should always calculate the theoretical workload before interpreting the profiler. This allows you to cross-check hardware counters independently.
4.1 Matrix size
width  = 4096;
height = 2048;

TILE_DIM   = 32;
BLOCK_ROWS = 8;


Total number of matrix elements:
\[
N=4096\times2048
\]

\[
N=8,388,608
\]

Each float occupies four bytes.
\[
8,388,608\times4
=33,554,432\text{ bytes}
\]

Buffer	Size in bytes	Binary size
Input matrix	33,554,432	32 MiB
Output matrix	33,554,432	32 MiB
Total	67,108,864	64 MiB

4.2 Relationship between matrix size and L2 capacity
This is what makes the 4096 × 2048 experiment particularly interesting.

The RTX 5080 reports:
l2_cache_size = 67,108,864 bytes


Therefore, the combined input and output matrix sizes equal the nominal L2 cache capacity exactly.
Matrix working set vs. L2 cache capacity
RTX 5080 L2 capacity: 64 MiB
1024 × 1024   8 MiB · 12.5%
---Within normal capacity--
2048 × 2048   32 MiB · 50% 
------  --Within normal capacity------
4096 × 2048   64 MiB · 100%
-------------Within normal capacity -------------
4096 × 4096  128 MiB · 200%
-------------Within normal capacity -------------======Beyond capacity=============

For the previous 2048 × 2048 experiment, the combined working set occupied only 50% of L2 capacity.

In this experiment, it occupies 100%.

However, a 64 MiB working set fitting into a 64 MiB cache on paper does not guarantee 100% cache hits.

Other factors include cache associativity, address mapping, replacement behavior, output write allocation, other cached data, and cache activity caused by profiling.

The input matrix alone is 32 MiB, but the output stores also interact with L2. Consequently, the two buffers can compete for cache resources.

This makes the experiment a useful investigation of the L2 cache capacity boundary.
4.3 Effective bandwidth
A matrix transpose reads every input element and writes every output element once.

The minimum useful global-memory traffic is therefore:
\[
B_{\text{useful}}=2WH\times sizeof(float)
\]

\[
B_{\text{useful}}=67,108,864\text{ bytes}
\]

Effective bandwidth is defined as:
\[
BW_{\text{effective}}=
\frac{B_{\text{useful}}}{t}
\]

Cold cache
\[
BW_{\text{cold}}=
\frac{67,108,864}{40.70\times10^{-6}}
\]

\[
\boxed{BW_{\text{cold}}\approx1,648.87\text{ GB/s}}
\]

Warm cache
\[
BW_{\text{warm}}=
\frac{67,108,864}{35.01\times10^{-6}}
\]

\[
\boxed{BW_{\text{warm}}\approx1,916.85\text{ GB/s}}
\]

Performance improvement
\[
\text{Speedup}=\frac{40.70}{35.01}
=1.1625
\]

Measurement	Improvement
Execution time saved	5.69 µs
Execution time reduction	13.98%
Effective bandwidth increase	16.25%
Speedup factor	1.1625×

Notice that execution-time reduction and bandwidth improvement use different denominators. They are related but not numerically identical.
4.4 Why effective bandwidth exceeds physical DRAM bandwidth
The nominal physical DRAM bandwidth is approximately 960 GB/s. Nevertheless, your effective bandwidth reaches 1,916.85 GB/s.

There is no contradiction.

Effective bandwidth counts the useful bytes logically read and written by the kernel. Physical DRAM bandwidth counts bytes actually crossing the device-memory interface.

Some reads can be supplied by L2, and some writes can remain in L2 during the measured interval.
Effective bandwidth vs. measured DRAM bandwidth:
old — effective  1,648.87 GB/s
Cold — DRAM      889.21 GB/s
Warm — effective 1,916.85 GB/s
Warm — DRAM  838.36 GB/s
Nominal DRAM peak  960 GB/s
Effective bandwidth and physical DRAM bandwidth measure different quantities.

Your GPU is not exceeding its physical memory interface speed. Rather, the algorithm's effective data-processing rate benefits from the memory hierarchy.

5. GPU Speed of Light (SOL) Throughput
The GPU Speed of Light section is generally the first section you should examine when opening an unfamiliar Nsight Compute report.

Its purpose is to identify which major hardware resources are approaching their maximum sustainable throughput.
5.1 Cold-cache and warm-cache comparison
Compute (SM):  
cold cache  30.29%
warm cache  35.26%
Memory:
cold cache  94.15%
warm cache  88.77%
L1/TEX cache:
cold cache  33.66%
warm cache  41.50%
L2 cache:
cold cache  49.04%
warm cache  54.97%
DRAM:
cold cache  94.15%
warm cache  88.77%
Percentage of peak sustained throughput. Each resource has its own peak and normalization.
Both configurations show substantially higher memory throughput than compute throughput.
Resource	Cold	Warm	Change
Compute	30.29%	35.26%	+4.97 pp
L1/TEX	33.66%	41.50%	+7.84 pp
L2	49.04%	54.97%	+5.93 pp
DRAM	94.15%	88.77%	−5.38 pp

Here, pp means percentage points.
5.2 Why does compute throughput increase with warm cache?
Your warm-cache kernel executes exactly the same number of instructions as the cold-cache kernel.

However, it completes those instructions in less time.

This can result in higher instruction throughput and greater utilization of the execution pipelines.

For example:
Cold cache:
5,439,488 instructions / 40.70 µs

Warm cache:
5,439,488 instructions / 35.01 µs


The warm-cache kernel is not performing additional calculations. It is completing the same workload more quickly.
5.3 Why does DRAM throughput decrease while performance improves?
This is another important concept.

The goal of CUDA optimization is not necessarily to maximize DRAM utilization. The goal is to minimize execution time while producing correct results.

If the L2 cache supplies data that would otherwise have to be fetched from DRAM, then:
Less DRAM traffic
        ↓
Less memory dependency waiting
        ↓
Potentially faster instruction execution
        ↓
Shorter kernel duration


A lower DRAM utilization percentage can therefore accompany better kernel performance.
5.4 DRAM cycles active vs. DRAM sectors
Your throughput-breakdown screenshots contain two different DRAM metrics.
Metric	Cold	Warm
DRAM cycles active	94.15%	88.77%
DRAM sectors	84.80%	79.98%

These metrics are not interchangeable.

DRAM cycles active describes how active the DRAM subsystem is relative to its normalized peak.

DRAM sectors describes the rate of sector transfers relative to its normalized peak.

The DRAM can be active without transferring the maximum possible number of useful bytes during every cycle.

This is also why you should not automatically interpret 94.15% DRAM throughput as meaning that exactly 94.15% of every memory cycle carries useful matrix data.
5.5 Is your kernel memory-bound?
The evidence strongly supports this classification.

Your kernel has:
- DRAM throughput close to its sustained peak.
- Much lower compute throughput.
- A high proportion of memory-dependency stalls.
- No meaningful floating-point arithmetic.
- Efficient global-memory access patterns.
The primary optimization target is consequently data movement, rather than FP32 or Tensor Core arithmetic.

6. Roofline analysis
Your screenshots include floating-point roofline charts, hierarchical single-precision roofline charts, and arithmetic intensity tables.
6.1 What is arithmetic intensity?
Arithmetic intensity describes how much numerical computation an algorithm performs for each byte transferred.
\[
AI=\frac{\text{Floating-point operations}}
{\text{Bytes transferred}}
\]

Its usual unit is FLOP/byte.

For example:
Algorithm	General arithmetic intensity
Memory copy	Zero or nearly zero
Matrix transpose	Zero or nearly zero
Vector addition	Low
Matrix-vector multiplication	Generally low
Tiled matrix multiplication	Potentially high

6.2 Matrix transpose arithmetic intensity
Consider:
out[x * height + y] = in[y * width + x];


Although the elements are floating-point values, this operation does not perform floating-point arithmetic on them.

The indexing expressions perform integer arithmetic.

Therefore:
\[
AI_{\text{FP32}}=
\frac{0}{67,108,864}
=0
\]

The kernel is rearranging floating-point data, not performing floating-point calculations.
6.3 Understanding the roofline chart
```text
  Performance (FLOP/s)
   ▲
   │                                    Compute ceiling
   │                            ┌─────────────────────────────
   │                          ╱ ┆
   │      Memory bandwidth  ╱   ┆
   │           ceiling    ╱     ┆
   │                    ╱       ┆       Compute-bound
   │                  ╱         ┆
   │                ╱           ┆
   │              ╱             ┆
   │            ╱               ┆
   │          ╱  Memory-bound   ┆
   │        ╱                   ┆
   │      ╱                     ┆
   └────────────────────────────┴─────────────────────────────►
                           Ridge point
                  Arithmetic intensity (FLOP/byte)
Conceptual roofline model, not measured data points from your report. Zero arithmetic intensity cannot be plotted directly on a logarithmic axis.
The sloped portion represents the performance limit imposed by memory bandwidth.

The horizontal portion represents the maximum floating-point computation rate.

The intersection is called the ridge point.
\[
AI_{\text{ridge}}=
\frac{P_{\text{peak}}}{BW_{\text{peak}}}
\]

Your warm-cache roofline screenshot reports a peak memory traffic rate of approximately 944.44 GB/s and a double-precision peak of approximately 764.59 GFLOP/s.

The squares at the intersections of the roofline ceilings should not be mistaken for measured transpose performance points.
6.4 Why FP32 and FP64 utilization are zero
Your profiling warning reports:
FP32 peak performance achieved: 0%
FP64 peak performance achieved: 0%


This is expected.

You should not try to increase floating-point utilization simply because it is zero.

For your current transpose kernel, the following measurements are more meaningful:
Metric	Importance
Kernel duration	Very high
Effective bandwidth	Very high
DRAM bytes transferred	Very high
L2 hit rate	High
Global-memory sectors per request	High
Shared-memory wavefronts	High
Instruction count	High
FP32 FLOP/s	Low
FP64 FLOP/s	Low
Tensor Core utilization	Not applicable

When you later implement GEMM, the floating-point and Tensor Core roofline charts will become much more important.

7. Compute Workload Analysis
7.1 Instructions per cycle (IPC)
Metric	Cold	Warm
Executed IPC elapsed	0.70	0.81
Executed IPC active	0.75	0.96
Issued IPC active	0.75	0.96
SM busy	18.76%	23.92%
Issue slots busy	18.76%	23.92%

Executed IPC elapsed
This measures the average number of executed warp instructions per SM clock cycle, including elapsed cycles when the SM may be inactive.

Conceptually:
\[
IPC_{\text{elapsed}}=
\frac{\text{Executed instructions}}
{\text{Elapsed SM cycles}}
\]

For the cold-cache report:
\[
\frac{5,439,488}{7,788,108}
\approx0.6984
\]

This agrees with the reported 0.70 IPC.

For the warm-cache report:
\[
\frac{5,439,488}{6,691,728}
\approx0.8129
\]

This agrees with the reported 0.81 IPC.
Executed IPC active
This metric uses active SM cycles instead of all elapsed SM cycles.

Cold cache:
\[
\frac{5,439,488}{7,247,881}
\approx0.7505
\]

Warm cache:
\[
\frac{5,439,488}{5,685,060}
\approx0.9568
\]

These agree with the corresponding Compute Workload Analysis values.

This cross-check provides confidence that those particular metrics are arithmetically consistent within their respective counter groups.
7.2 What is the maximum IPC?
Your device attributes report:
max_ipc_per_multiprocessor = 4
max_ipc_per_scheduler      = 1


Because there are four schedulers per SM, the theoretical maximum aggregate warp instruction issue rate is four instructions per SM cycle.

Your cold-cache active IPC is approximately 0.75.
\[
\frac{0.75}{4}\times100
=18.75\%
\]

Your warm-cache active IPC is approximately 0.96.
\[
\frac{0.96}{4}\times100
=24\%
\]

These closely match the reported SM busy percentages.

However, the warm-cache Scheduler Statistics section reports a lower issue utilization of 19.74%. This additional discrepancy should be considered when validating the warm-cache report.
7.3 Execution pipelines
The GPU contains multiple execution pipelines designed for different instruction classes.
Pipeline	General purpose
LSU	Load/store operations
ADU	Address and related integer operations
ALU	Arithmetic and logical operations
FMA	Arithmetic pipeline supporting FMA and other instructions
CBU	Control-flow operations
Uniform	Warp-uniform operations
MIO	Selected memory and miscellaneous input/output operations
FP64	Double-precision arithmetic
Tensor	Matrix multiply-accumulate operations
TMA	Hardware-assisted multidimensional data transfers
TEX	Texture operations
XU	Selected special execution operations

7.4 Compute throughput breakdown
Selected metrics from your screenshots:
Metric	Cold	Warm
LSU instructions executed	30.29%	35.26%
ADU instructions executed	21.96%	25.61%
SM instructions executed	17.46%	20.32%
SM issue active	17.46%	20.32%
MIO instructions issued	17.42%	20.29%
FMA-heavy pipeline cycles	16.90%	19.62%
IDC request cycles	15.22%	17.77%
MIO PQ write cycles	6.73%	7.83%
MIO PQ read cycles	6.73%	7.83%
ALU-heavy pipeline cycles	5.82%	6.83%
MIO-to-register writeback	4.42%	5.14%
FMA pipeline cycles	3.26%	3.79%
CBU	0.84%	0.98%
Uniform pipeline	0.21%	0.24%
FP64	0%	0%
Tensor	0%	0%
TMA	0%	0%

The suffixes of low-level metrics can depend on the GPU architecture and profiler version. For undocumented internal names, use the Metric Details tooltip rather than assuming their exact hardware implementation.
Important observation: LSU and ADU dominate
This makes sense because your kernel spends most of its work:
1. Calculating input and output addresses.
2. Loading data from global memory.
3. Storing data into shared memory.
4. Loading data from shared memory.
5. Storing data into global memory.
There is little reason for Tensor Core or FP64 utilization.

Also, nonzero utilization of an FMA-related hardware pipeline does not necessarily mean that your program performs floating-point fused multiply-add operations. Execution pipelines can support other instruction types.
7.5 Why low compute utilization is not necessarily a problem
Your profiler reports the following warning:
Warning	Cold	Warm
Low Utilization — Estimated Local Speedup	94.80%	93.37%

You should not interpret this as a prediction that you can reduce the total kernel execution time by 93–95%.

The local estimate describes a specific resource-utilization opportunity. It is not the same as the estimated whole-kernel improvement.

Since your transpose performs data rearrangement rather than heavy computation, low arithmetic-pipeline utilization is natural.

Adding unnecessary arithmetic instructions would increase compute utilization but could make the kernel slower.

Your optimization objective is to reduce useful-data movement time, not maximize every hardware utilization metric.

8. Memory Workload Analysis — Summary
This is arguably the most important section for your matrix transpose project.
Metric	Cold cache	Warm cache
Memory throughput	889.21 GB/s	838.36 GB/s
Memory busy	39.39%	45.78%
Maximum bandwidth	94.15%	88.77%
Memory pipes busy	30.29%	35.26%
L1/TEX hit rate	0%	0%
L2 hit rate	0.17%	59.21%
L2 compression ratio	0	0

8.1 Memory Busy
This metric summarizes utilization of the participating memory hardware resources.

The value increases from 39.39% to 45.78% with warm cache.

This is consistent with the kernel doing the same useful work over a shorter duration and relying more on the on-chip memory hierarchy.
8.2 Maximum Bandwidth
This metric reflects the most highly utilized relevant memory communication resource.

Your reports identify DRAM as the leading resource.
8.3 Memory Pipes Busy
This metric reflects utilization associated with issuing memory instructions.

Your warm-cache configuration increases this value from 30.29% to 35.26%, indicating a higher normalized memory instruction rate.
8.4 L1 cache hit rate
Both reports show:
L1/TEX Hit Rate = 0%


This does not automatically indicate inefficient memory accesses.

Your kernel uses a streaming access pattern. Each input matrix element is read once and each output matrix element is written once during a transpose.

The 0% L1 hit rate is consistent with a lack of useful L1 data-cache reuse for the measured access population. Cache policy can also influence this result.

Furthermore, shared-memory accesses are not ordinary L1 data-cache hits.

You can therefore have:
L1 hit rate:              0%
Global load coalescing:   Ideal
Shared-memory efficiency: High
DRAM throughput:          High


All four can occur simultaneously.
8.5 L2 cache hit rate
Cold cache  0.17%
Warm cache  59.21%
Reported aggregate summary hit rates. Warm-cache values require replay-consistency validation.

This substantial increase is consistent with the observed decrease in DRAM reads and execution duration.

However, a 59.21% aggregate L2 hit rate does not necessarily mean that 59.21% of the input matrix bytes were retrieved from L2.

The aggregate may include both load and store accesses and other contributing traffic. In addition, your warm-cache tables contain inconsistent counters.

We will examine those differences below.
8.6 L2 compression ratio
The device supports generic memory compression according to its attributes.

However, the reported compression ratio is zero.

Do not interpret this as meaning that the data size became zero. It indicates that the compression metric does not show a useful compression result for this workload.

Compression is not an optimization priority for your current kernel.

9. Memory Workload Analysis — Memory Chart
The Memory Chart helps you understand how the kernel moves data through the GPU memory hierarchy.

This is where we connect your CUDA C++ source code to the actual hardware behavior.
9.1 Data movement in your padded transpose kernel
The following is a conceptual representation of the data movement performed by your kernel.
Device memory (GDDR7)
  off-chip DRAM
read|       ^ write
    V       |
  L2 cahce
64 MiB . shared across SMs
   |        ^
   V        |
  L1/TEX subsystem
  Global-memory access path
 LDG|        ^ STG
    V        |
 Thread registers
Temporary data and addresses
STS| Block   ^ LDS
   V barrier |
  Shared memory
  Padded tile[32][33]
  Conceptual load and store paths
  
  | load phase
  V

  ^ Store phase
  |

The four principal data-movement instructions are:
SASS instruction	Operation
LDG	Load from global memory into registers
STS	Store register data into shared memory
LDS	Load from shared memory into registers
STG	Store register data into global memory

The shared-memory tile allows you to reorganize the data so that both global-memory reads and writes are coalesced.

The diagram is a logical representation; shared memory does not require data to be fetched from DRAM for each shared-memory instruction.
9.2 Measured data traffic
Your Memory Chart and Device Memory tables report the following values.
Transfer	Cold cache	Warm cache
L2 → SM memory-access path	33.55 MB	33.55 MB
SM memory-access path → L2	33.55 MB	33.55 MB
DRAM → L2	33.56 MB	17.30 MB
L2 → DRAM	2.63 MB	12.05 MB
Total DRAM traffic	36.19 MB	29.35 MB

Cold-cache memory traffic:
      SM / L1TEX                     L2 cache                        DRAM
┌────────────────────┐         ┌────────────────────┐         ┌────────────────────┐
│                    │         │                    │         │                    │
│      33.55 MB      │◄════════│                    │◄════════│      33.56 MB      │
│                    │         │                    │         │                    │
│                    │         │    L2 hit rate     │         │                    │
│                    │         │       0.17%        │         │                    │
│                    │         │                    │         │                    │
│      33.55 MB      │════════►│                    │────────►│      2.63 MB       │
│                    │         │                    │         │                    │
└────────────────────┘         └────────────────────┘         └────────────────────┘

                             Total DRAM traffic: 36.19 MB


Warm-cache memory traffic:  
      SM / L1TEX                     L2 cache                        DRAM
┌────────────────────┐         ┌────────────────────┐         ┌────────────────────┐
│                    │         │                    │         │                    │
│      33.55 MB      │◄════════│                    │◄────────│      17.30 MB      │
│                    │         │                    │         │                    │
│                    │         │    L2 hit rate     │         │                    │
│                    │         │       59.21%       │         │                    │
│                    │         │                    │         │                    │
│      33.55 MB      │════════►│                    │────────►│      12.05 MB      │
│                    │         │                    │         │                    │
└────────────────────┘         └────────────────────┘         └────────────────────┘

                             Total DRAM traffic: 29.35 MB
Data transfers reported by Nsight Compute. The warm-cache values may represent different replay-pass conditions.

9.3 Why is DRAM write traffic smaller than the output matrix?
This deserves particular attention.

Your output matrix occupies 33,554,432 bytes. However, the cold-cache report shows that only 2,634,752 bytes were written to DRAM during the measured interval.

Where did the remaining data go?

A likely explanation is that global-memory stores are absorbed by the L2 cache, with some modified cache sectors remaining resident after the kernel finishes.

A write-back cache does not necessarily transfer every modified byte immediately to DRAM.

Consider this simplified example:
DRAM                          L2 cache
Old data 0                    New data 0 . dirty
Old data 1                    New data 1 . dirty
Old data 2                    New data 2 . dirty
Old data 3                    New data 3 . dirty
The new data is present in L2. A later write-back can update the physical DRAM contents.

A dirty cache sector contains modified data that may still need to be written back to its backing memory.

Kernel completion does not imply that every output byte has physically reached the DRAM chips. CUDA memory visibility is maintained through the memory hierarchy and the applicable synchronization semantics.

This also explains why your cold-cache effective bandwidth exceeds the nominal DRAM bandwidth, even though the cold-cache L2 hit rate is almost zero.

Cold cache describes the initial cache condition, not an instruction to bypass L2 or prevent it from accepting output stores.
9.4 Why does warm-cache DRAM write traffic increase?
Metric	Cold	Warm
DRAM write bytes	2,634,752	12,054,016
Percentage of output size	7.85%	35.92%

The warm-cache report records approximately 4.58 times more DRAM write traffic.

Possible explanations include eviction of previously modified cache sectors, competition between input and output data, the cache state before kernel execution, and device-memory restoration during kernel replay.

These are plausible explanations, not individually proven causes.

The screenshots do not contain enough information to establish exactly which previous or current kernel writes produced every measured DRAM transaction.

10. Global-memory access efficiency
This section provides strong evidence that your padded matrix transpose implementation is performing well.
10.1 Understanding a memory request
For your kernel, a warp contains 32 threads.

Each thread loads one four-byte float per scalar load instruction.
\[
32\times4=128\text{ bytes}
\]

Nsight Compute counts memory traffic in 32-byte sectors at the relevant cache interfaces.

Therefore, an aligned and fully coalesced warp load requires:
\[
\frac{128}{32}=4\text{ sectors}
\]

10.2 Coalesced global-memory access
```text
                             32 threads accessing 32 consecutive floats
┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
│0│1│2│3│4│5│6│7│8│9│10│11│12│13│14│15│16│17│18│19│20│21│22│23│24│25│26│27│28│29│30│31│
└─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
 │ │ │ │ │ │ │ │ │ │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │
 ▼ ▼ ▼ ▼ ▼ ▼ ▼ ▼ ▼ ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼
┌───────────────┬─────────────────────┬──────────────────────┬───────────────────────┐
│4B × 8 threads=│4B × 8 threads = 32B │ 4B × 8 threads = 32B │  4B × 8 threads = 32B │
  32B
└───────────────┴─────────────────────┴──────────────────────┴───────────────────────┘
  Sector 0          Sector 1              Sector 2                Sector 3
  32 bytes          32 bytes              32 bytes                32 bytes

└────────────────────────────────────────────────────────────────────────────────────┘
                                     128 bytes = 4 sectors
                                 All transferred bytes are useful
This is the access pattern you want for aligned, consecutive FP32 elements.

10.3 Measured L1/TEX Cache table
The following values are identical in your cold- and warm-cache reports.
Metric	Global loads	Global stores
Warp instructions	262,144	262,144
Requests	262,144	262,144
Sectors	1,048,576	1,048,576
Sectors per request	4	4
Bytes	33,554,432	33,554,432
L1/TEX hit rate	0%	0%

You can independently derive every major traffic count.
Number of warp memory requests
\[
\frac{8,388,608\text{ elements}}
{32\text{ elements per warp}}
=262,144
\]

Number of sectors
\[
262,144\times4=1,048,576
\]

Number of transferred bytes
\[
1,048,576\times32
=33,554,432
\]

All three calculations agree exactly with your screenshots.

This is excellent evidence for the correctness of your understanding of the memory transactions.
10.4 Effective sector utilization
For this particular aligned, full-tile workload:
\[
\text{Sector utilization}=
\frac{128\text{ useful bytes}}
{4\times32\text{ transferred bytes}}
\]

\[
\boxed{\text{Sector utilization}=100\%}
\]

There is no evidence of excessive sector traffic from the global-load or global-store access patterns.
10.5 What would happen in a naïve transpose?
Imagine that the 32 threads in a warp store their results using a large stride.

In the worst case, every thread accesses a different sector.
Aligned coalesced vs. highly strided access
Coalesced — 4 sectors
Metric	Coalesced	Highly strided example
Useful bytes	128	128
Sectors	4	32
Sector bytes	128	1,024
Sector utilization	100%	12.5%

Actual DRAM traffic can differ because of caching and other hardware behavior.

Nevertheless, this example demonstrates why coalescing is one of the most important CUDA memory optimization techniques.

For your current aligned workload, I would not spend additional time trying to improve basic global-memory coalescing. You have already achieved the expected four sectors per request.

11. Shared-memory analysis
11.1 Measured shared-memory statistics
Metric	Cold	Warm
Shared-load instructions	262,144	262,144
Shared-store instructions	262,144	262,144
Shared-load requests	262,144	262,144
Shared-store requests	262,144	262,144
Shared-load wavefronts	262,833	262,949
Shared-store wavefronts	262,144	262,144
Shared-load bank conflicts	411	280
Shared-store bank conflicts	0	0
Other bank conflicts	289	320
Total reported bank conflicts	700	600
Total wavefronts	664,210	664,117
Shared-memory throughput (% peak)	8.53%	9.92%

11.2 Why do you need shared-memory padding?
Your kernel uses:
__shared__ float tile[32][33];


Without padding:
__shared__ float tile[32][32];


The GPU organizes shared memory into 32 banks for the conventional four-byte-word mapping.

For a scalar float access, the bank index is:
\[
\text{Bank index}=
\left(\frac{\text{Byte address}}{4}\right)
\bmod32
\]

For a row-major shared-memory array:
\[
\text{Bank}(r,c)=(rS+c)\bmod32
\]

where \(S\) is the row stride in elements.
Without padding
\[
S=32
\]

\[
\text{Bank}(r,c)=(32r+c)\bmod32=c
\]

Every element in the same column maps to the same bank.

A warp accessing a column can therefore encounter a 32-way bank conflict.
With padding
\[
S=33
\]

\[
\text{Bank}(r,c)=(33r+c)\bmod32
\]

Since:
\[
33\bmod32=1
\]

we obtain:
\[
\text{Bank}(r,c)=(r+c)\bmod32
\]

Consecutive rows now map to consecutive banks.

NVIDIA's CUDA Best Practices Guide describes this same padding technique for eliminating the systematic bank conflict in a transposed shared-memory access pattern. 
NVIDIA Docs+1

11.3 Interactive shared-memory bank mapping
Use the following diagram to study the difference yourself. Change the row stride and the selected column.

11.4 Why do your screenshots still show bank conflicts?
You may wonder:
If padding eliminates bank conflicts mathematically, why does Nsight Compute report 700 cold-cache conflicts and 600 warm-cache conflicts?

This is an important distinction between analyzing an address-access pattern and interpreting aggregate hardware counters.

The shared-load address pattern in your padded implementation eliminates the systematic 32-way conflict.

However, aggregate counters can reflect additional hardware activity, arbitration effects, other requests, and measurement conditions. The profiler also reports a separate Other category.

We should not automatically attribute all reported conflicts to your transposed tile access.

More importantly, examine the wavefront overhead.
Cold-cache shared loads
\[
262,833-262,144=689
\]

\[
\frac{689}{262,144}\times100
=0.263\%
\]

Warm-cache shared loads
\[
262,949-262,144=805
\]

\[
\frac{805}{262,144}\times100
=0.307\%
\]

Metric	Cold	Warm
Wavefronts per shared-load request	1.00263	1.00307
Excess above one wavefront/request	0.263%	0.307%

These values are extremely close to one wavefront per shared-load request.
11.5 What is a wavefront?
Do not confuse a wavefront with a warp.
Term	Meaning
Warp	A group of 32 CUDA threads
Memory request	A memory operation submitted to a memory unit
Sector	A 32-byte unit of cache traffic
Wavefront	A portion of a request that the memory hardware can process together

A memory request may be divided into multiple wavefronts when the hardware cannot process the entire request together.

Bank conflicts are one reason additional shared-memory wavefronts can occur.
11.6 Is shared memory a bottleneck?
The measured evidence does not suggest that shared memory is the primary bottleneck.

The shared-memory throughput is below 10% of peak in both configurations. Shared-load wavefront overhead is below 0.31%, and shared-store accesses require exactly one wavefront per request.

I recommend documenting your implementation as:

The padded tile eliminates the systematic shared-memory column-access conflict. Small nonzero aggregate bank-conflict counts were observed, but the measured shared-memory request efficiency remained close to ideal.

This is more technically accurate than claiming that the profiler reported absolutely zero bank conflicts.

12. L2 cache analysis
This is one of the most interesting and challenging parts of your 4096 × 2048 experiment.
12.1 L2 Cache table
Metric	Cold	Warm
L1/TEX load requests	262,144	262,144
L1/TEX store requests	262,144	262,144
Load sectors	1,048,576	1,048,576
Store sectors	1,048,576	1,048,576
L1/TEX load hit rate	0%	33.67%
L1/TEX store hit rate	0%	73.20%
L1/TEX total hit rate	0%	61.87%
GPU total hit rate	0.17%	63.92%
Memory summary L2 hit rate	0.17%	59.21%
L1/TEX total bytes	67,108,864	67,108,864
L1/TEX-to-L2 aggregate throughput	1,648.70 GB/s	1,916.96 GB/s

The slight differences between the throughput values in this table and the earlier calculated effective bandwidth arise from using the profiler's underlying timing precision rather than the rounded duration displayed in the interface.
12.2 Read hit versus write hit
An L2 read hit means that the requested data can be serviced by L2 instead of requiring a DRAM fetch.

An L2 write hit generally indicates that the store targets a sector already present in L2, under the relevant metric definition.

These do not have identical effects on performance.

A read hit can avoid a relatively long memory dependency, whereas a write hit affects how the store is handled by the cache and its backing memory.

Consequently, you must distinguish:
Metric	What you are investigating
Load hit rate	Whether requested input data is available in L2
Store hit rate	Whether output-store accesses hit resident cache sectors
Overall hit rate	Aggregate cache-access behavior
DRAM read bytes	Actual read traffic reaching device memory
DRAM write bytes	Actual write traffic reaching device memory

12.3 Important inconsistency in the warm-cache report
The Memory Workload Analysis summary reports:
L2 hit rate = 59.21%


The detailed L2 table reports:
L1/TEX Load hit rate  = 33.67%
L1/TEX Store hit rate = 73.20%
L1/TEX Total hit rate = 61.87%
GPU Total hit rate    = 63.92%


The summary and GPU total may use different metric populations or collection methods. However, there is an additional arithmetic inconsistency inside the table itself.

Your load and store sector counts are equal:
Load sectors  = 1,048,576
Store sectors = 1,048,576


If the two reported hit rates describe those exact sector populations from the same execution, their combined hit rate should be:
\[
H=
\frac{1,048,576(0.3367)+1,048,576(0.7320)}
{2,097,152}
\]

\[
H=53.435\%
\]

But the displayed total is 61.87%.
Measurement	Hit rate
Calculated weighted hit rate	53.44%
Reported L1/TEX total	61.87%
Reported GPU total	63.92%
Reported summary	59.21%

These should not be forced into a single internally consistent interpretation.

The warm-cache table also reports 1,047,976 load-sector misses to DRAM, a value very close to the total load-sector count, despite displaying a 33.67% load hit rate. Those numbers likewise require investigation of the underlying metric definitions and replay conditions.

My assessment: The qualitative evidence supports substantial L2 reuse, but the exact warm-cache hit percentages should be treated as provisional until you perform a more controlled profiling experiment.

This is not a problem you need to solve by modifying the transpose kernel immediately. It is first a profiling-methodology issue.
12.4 L2 eviction policies
Your reports also contain an L2 Cache Eviction Policies table.
Policy	General meaning
Evict First	Prefer earlier eviction under cache pressure
Normal	Ordinary replacement priority
Evict Last	Prefer retaining data longer
Normal Demote	An access policy that can reduce the priority of retained data

The following are selected reported values:
L2 policy metric	Cold	Warm
L1/TEX load, Normal	1,048,576	1,044,552
Normal load hit rate	0%	50.92%
L1/TEX store, Normal	1,048,576	952,536
Normal store hit rate	0%	73.20%
GPU total, Evict First	1,240	10,108

Your matrix operations primarily use normal eviction behavior according to these counters.

The different warm-cache load hit rates in this table and the earlier table reinforce the need for controlled metric collection.
12.5 Other cache components in the Memory Chart
The Memory Chart also shows GCC, ICC, DCC, and IDC components.
Component	General role
GCC	Global constant cache
ICC	Immediate constant cache
DCC	Data constant cache
IDC	Indexed constant cache

For example, the warm-cache chart reports:
Metric	Value
GCC hit rate	79.31%
DCC hit rate	95.87%
IDC hit rate	99.19%
ICC hit rate	0%

These constant-cache structures are relevant to instruction operands, constants, and kernel parameters. They should not be confused with the L2 data-cache hit rate of your matrix elements.

Your kernel receives values such as:
const float* in;
float* out;
int width;
int height;


Some kernel parameters and constants can be accessed through constant-related hardware mechanisms.

The significant point is that the GPU has several specialized cache structures, rather than only a simple L1/L2 hierarchy.

At this stage, I would study their general purposes but would not spend several days trying to optimize constant-cache traffic in this particular project.

13. Device Memory — DRAM analysis
13.1 Exact measured data
Metric	Cold cache	Warm cache
DRAM load sectors	1,048,744	540,480
DRAM store sectors	82,336	376,688
Total DRAM sectors	1,131,080	917,168
DRAM load bytes	33,559,808	17,295,360
DRAM store bytes	2,634,752	12,054,016
Total DRAM bytes	36,194,560	29,349,376
Load bandwidth	824.48 GB/s	494.04 GB/s
Store bandwidth	64.73 GB/s	344.32 GB/s
Total bandwidth	889.21 GB/s	838.36 GB/s

Reported DRAM traffic by direction:
Cold cache      36.19 MB
------------------33.56---------------------===2.63===
Warm cache       29.35 MB
------------17.30-----------========12.05=======
- DRAM reads
= DRAM write

13.2 DRAM read reduction
\[
\frac{33,559,808-17,295,360}
{33,559,808}\times100
\]

\[
\boxed{48.46\%\text{ reduction}}
\]

13.3 Total DRAM traffic reduction
\[
\frac{36,194,560-29,349,376}
{36,194,560}\times100
\]

\[
\boxed{18.91\%\text{ reduction}}
\]

DRAM reads reduced by48.46%


Total DRAM traffic reduced by18.91%



This provides independent supporting evidence of a warm-cache benefit, although the exact magnitude should still be validated across repeat profiling runs.
13.4 How much of the input matrix was potentially supplied by L2?
The useful input size is 33,554,432 bytes.

The warm-cache report shows 17,295,360 DRAM read bytes.

A rough traffic-based estimate is:
\[
1-\frac{17,295,360}{33,554,432}
\]

\[
\approx48.46\%
\]

This suggests that approximately half the input-sized read traffic did not need to come from DRAM during the measured interval.

However, this is not an exact L2 load hit rate. It assumes that the relevant DRAM reads can be attributed to the matrix input, while the counters can also include additional memory activity.

For now, report it as a reduction in observed DRAM read traffic, rather than asserting that exactly 48.46% of input elements were L2 hits.

14. Launch Statistics
14.1 Kernel launch configuration
Metric	Cold and warm
Grid dimensions	(128, 64, 1)
Block dimensions	(32, 8, 1)
Total blocks	8,192
Threads per block	256
Total launched threads	2,097,152
Registers per thread	30
Static shared memory per block	4,224 bytes
Dynamic shared memory per block	0 bytes
Driver shared memory per block	1,024 bytes
Shared-memory configuration	65,536 bytes
Waves per SM	16.25
Cluster size	0
Enabled SMs	84
Function cache configuration	CachePreferNone

14.2 Grid size calculation
Each block processes a 32 × 32 tile.
\[
Grid_X=\frac{4096}{32}=128
\]

\[
Grid_Y=\frac{2048}{32}=64
\]

\[
N_{\text{blocks}}=128\times64=8192
\]

Your screenshots confirm the result.
14.3 Why does a 256-thread block process 1,024 elements?
You use:
TILE_DIM   = 32;
BLOCK_ROWS = 8;


Therefore:
\[
32\times8=256\text{ threads}
\]

But the tile contains:
\[
32\times32=1024\text{ elements}
\]

Each thread processes:
\[
\frac{1024}{256}=4\text{ elements}
\]

Consider a thread with:
threadIdx.x = 3;
threadIdx.y = 2;


It processes tile positions:
tile[ 2][3];
tile[10][3];
tile[18][3];
tile[26][3];

```text
                        32 × 32 logical tile
      col 0  3                                       31
        ┌────┬────────────────────────────────────────┐
 row  0 │    │                                        │
 row  2 │   [■]┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┼┄┄► 2
 row  7 │    │                                        │
        ├────┼────────────────────────────────────────┤
 row  8 │    │                                        │
 row 10 │   [■]┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┼┄┄► 10
 row 15 │    │                                        │
        ├────┼────────────────────────────────────────┤
 row 16 │    │                                        │
 row 18 │   [■]┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┼┄┄► 18
 row 23 │    │                                        │
        ├────┼────────────────────────────────────────┤
 row 24 │    │                                        │
 row 26 │   [■]┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┼┄┄► 26
 row 31 │    │                                        │
        └────┴────────────────────────────────────────┘

                 One thread processes four elements
                        threadIdx = (3, 2)

This technique is called thread coarsening: each thread performs more than one unit of useful work.

It can reduce the relative cost of thread setup and provide opportunities for instruction-level parallelism.
14.4 Total launched warps
\[
\frac{256}{32}=8\text{ warps per block}
\]

\[
8192\times8=65,536\text{ launched warps}
\]

This number will become particularly useful when analyzing your SASS instruction counts.
14.5 Shared-memory resource usage
Your declared array uses:
\[
32\times33\times4=4224\text{ bytes}
\]

The profiler reports this as 4.22 KB.

Notice the distinction:
Quantity	Value
Unpadded tile	4,096 bytes
Padded tile	4,224 bytes
Additional padding	128 bytes
Padding overhead	3.125%
Driver-reserved shared memory	1,024 bytes/block

The additional 128 bytes are a small cost for avoiding the systematic 32-way bank conflict.
14.6 Understanding waves per SM
Your kernel can theoretically support six resident blocks per SM, as calculated in the next section.

Across 84 SMs:
\[
84\times6=504\text{ resident blocks}
\]

Your kernel launches 8,192 blocks.
\[
\text{Waves per SM}=
\frac{8192}{504}
=16.254
\]

This agrees with the reported 16.25 waves.

A wave represents a theoretical device-wide capacity of resident blocks. It does not mean that all 504 blocks complete at exactly the same time or that GPU block scheduling occurs in perfectly synchronized waves.

You have enough blocks to distribute work across the GPU repeatedly.

15. Occupancy analysis
15.1 Theoretical occupancy
Occupancy is the ratio of resident warps to the maximum supported resident warps.
\[
\text{Occupancy}=
\frac{\text{Resident warps per SM}}
{\text{Maximum warps per SM}}
\]

The RTX 5080 supports 48 resident warps per SM.

Your block contains eight warps.

Therefore:
\[
\frac{48}{8}=6\text{ blocks per SM}
\]

\[
\frac{6\times8}{48}\times100=100\%
\]

15.2 Which resource limits occupancy?
Your Occupancy screenshots report:
Resource constraint	Maximum blocks per SM
Registers	8
Shared memory	12
Warps	6
Architectural block limit	24
Barriers	24

Occupancy resource constraints:
Register       8
Shared memory 12
Warps    6
SM block capacity 24
Barriers  24
The smallest resource limit determines the maximum resident block count: six blocks per SM.
Register limit
Your kernel uses 30 registers per thread.

Ignoring allocation granularity:
\[
30\times256=7680\text{ registers per block}
\]

\[
\left\lfloor\frac{65536}{7680}\right\rfloor=8
\]

The actual hardware allocation follows granularity and partition rules, but the reported block limit is also eight.

Registers do not restrict your kernel to fewer than six blocks per SM.
Shared-memory limit
The configured shared-memory capacity is 65,536 bytes.

Including the reported driver allocation:
\[
4224+1024=5248\text{ bytes per block}
\]

\[
\left\lfloor\frac{65536}{5248}\right\rfloor=12
\]

This agrees with the profiler's shared-memory limit, although the actual allocator may round resource allocations.
Warp limit
\[
\frac{48}{8}=6
\]

This is the binding occupancy constraint.

You do not currently have a register-pressure or shared-memory-capacity bottleneck restricting theoretical occupancy.
15.3 Achieved occupancy
Metric	Cold	Warm
Theoretical occupancy	100%	100%
Theoretical warps per SM	48	48
Achieved occupancy	91.63%	102.65%
Achieved active warps per SM	43.98	49.27

Cold-cache result
\[
\frac{43.98}{48}\times100
=91.625\%
\]

This agrees with the reported 91.63%.

The cold-cache achieved occupancy is very high.
Warm-cache result — invalid physical interpretation
\[
\frac{49.27}{48}\times100
=102.65\%
\]

Although the arithmetic is correct, the underlying active-warp measurement is not physically plausible for this hardware.
Reported occupancy vs. hardware capacity:
Theoretical capacity  100.00%
Cold achieved  91.63%
Warm achieved (reported)  102.65%
The dashed line marks the 100% physical residency limit.
Furthermore, your warm-cache Scheduler Statistics section reports:
Active warps per scheduler = 9.23


Across four schedulers, this implies:
\[
9.23\times4=36.92\text{ warps per SM}
\]

\[
\frac{36.92}{48}\times100
=76.92\%
\]

This does not agree with the Occupancy section's 102.65%.

Therefore, do not publish 102.65% as a valid achieved occupancy result. Retain it in the raw report, flag it as anomalous, and remeasure.
15.4 Why 100% occupancy does not mean 100% performance
A warp can be resident on an SM while waiting for memory.

Imagine 12 warps assigned to a scheduler:
Warp 0  : Waiting for global memory
Warp 1  : Waiting for global memory
Warp 2  : Waiting for global memory
...
Warp 11 : Waiting for global memory


Occupancy is high because all 12 warp slots are occupied.

However, no warp is ready to issue an instruction.

Therefore:
Occupancy:               100%
Eligible warps:          0
Instruction issue rate:  0


This is why occupancy and scheduler efficiency must be analyzed separately.
15.5 Impact of varying register count
Your occupancy graph shows that, under the modeled configuration, theoretical occupancy remains at 100% until approximately 40 registers per thread.
Theoretical occupancy vs. registers per thread:
```text
 100% ───●────┐
         │    │
  75% ─ ─│─ ─ ╰──┐─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
       Current:  │
         30      ╰───┐
  50% ─ ─ ─ ─ ─ ─ ─ ─╰───┐─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
                         │
                         ╰─────────────┐
  25% ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─│─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
                                       ╰───────────────────────────
   0% ───┬───────┬───────┬───────┬───────┬───────┬───────┬───────┬─
         0      32      64      96      128     160     192     224  256
                            Registers per thread
Approximate reconstruction of your Nsight Compute occupancy graph.
You currently use 30 registers.

Reducing the register count to 24 or 20 would not automatically improve theoretical occupancy.

In fact, forcing too few registers can cause spilling into local memory or introduce additional instructions.

You should not use --maxrregcount simply to obtain a smaller register number.
15.6 Impact of varying block size
Your occupancy graph illustrates that the relationship between block size and occupancy is not linear.

For example, based on the 1,536-thread limit and your current resource usage:
Block size	Theoretical resident blocks	Resident warps	Occupancy
64	12	24	50%
128	12	48	100%
256	6	48	100%
512	3	48	100%
768	2	48	100%
1,024	1	32	66.67%

These are modeled values assuming other resource requirements remain compatible. Recompiling with a different block configuration can change register usage and instruction count.

Multiple block sizes achieve 100% theoretical occupancy, but they may perform differently.
15.7 Impact of varying shared-memory usage
Your current shared-memory requirement is well within the range that permits 100% occupancy.

Six resident blocks require approximately:
\[
6\times5248=31,488\text{ bytes}
\]

Compared with the configured 65,536 bytes, there is substantial capacity remaining.

This is useful to remember when you later investigate asynchronous copies, double buffering, and more advanced tile layouts.
15.8 Block barriers and cluster occupancy
Your kernel uses a block-level synchronization barrier:
__syncthreads();


The barrier resource limit is 24 blocks per SM, so it is not limiting theoretical occupancy.

Nevertheless, the time that warps spend waiting at that barrier can still affect performance.

The cluster occupancy graph is empty because this kernel does not use thread-block clusters.
Cluster size = 0
Max active clusters = 0
Cluster occupancy = 0


The GPU supports cluster launches, but support for a feature does not mean the kernel is using it.

There is no need to introduce thread-block clusters into the current implementation merely to populate that graph.

16. Scheduler Statistics
This is perhaps the second most important section after Memory Workload Analysis.

It explains why the GPU's execution pipelines can remain underutilized even when occupancy is high.
16.1 Cold-cache vs. warm-cache scheduler metrics
Metric	Cold	Warm
Maximum warps per scheduler	12	12
Theoretical warps per scheduler	12	12
Active warps per scheduler	11.04	9.23
Eligible warps per scheduler	0.30	0.36
Issued warps per scheduler	0.19	0.20
No eligible warp	81.05%	80.26%
One or more eligible warps	18.95%	19.74%

Warps per scheduler:
Theoretical warps:
Cold cache: 12.00
Warm cache: 12.00
Active warps:
Cold cache: 11.04
Warm cache: 9.23
Eligible warps:
Cold cache: 0.30
Warm cache: 0.36
Issued warps:
Cold cache: 0.19
Warm cache: 0.20
The biggest observation is the difference between active warps and eligible warps.
16.2 Active warp
An active warp is a resident warp that has been allocated resources on an SM and has not yet completed.

It may be executing instructions, ready to execute, or waiting for dependencies.
16.3 Eligible warp
An eligible warp is an active warp that is ready to issue its next instruction.

Its necessary dependencies and relevant scheduling conditions must be satisfied.
16.4 Issued warp
An issued warp is a warp selected by the scheduler to issue an instruction during a cycle.

The relationship is:
Theoretical warp capacity
          ↓
Active warps
          ↓
Eligible warps
          ↓
Selected / issued warp


16.5 Interactive warp-scheduler example ??
Try moving the slider to zero. All warp slots remain occupied, but the scheduler cannot issue an instruction.

That is the essential concept behind your profiling results.
16.6 Instruction issue interval
The cold-cache report gives the exact metric:
smsp__issue_active.avg.per_cycle_active
= 0.189549


Therefore:
\[
\frac{1}{0.189549}=5.276
\]

On average, each scheduler issues an instruction approximately every 5.3 active cycles.

The warm-cache report gives:
smsp__issue_active.avg.per_cycle_active
= 0.197412


\[
\frac{1}{0.197412}=5.066
\]

Approximately one instruction every 5.1 active cycles.
16.7 Why does the scheduler have so few eligible warps?
Both reports indicate that around 80% of measured scheduler cycles have no eligible warp.
Cold cache:
===================81.05%===============================-----18.95%---------
Warm cache:
===================80.26%=============================--------19.74%--------
= Not eligible warp
- Eligible warp available
The warps are primarily waiting for memory-related dependencies.

There are enough resident warps, but there are not enough ready-to-issue warps.

This leads us directly to the Warp State Statistics section.

17. Warp State Statistics
17.1 Principal measurements
Metric	Cold	Warm
Warp cycles per issued instruction	58.26	46.78
Warp cycles per executed instruction	58.26	46.78
Long scoreboard cycles	45.1041	28.2048
Long scoreboard share	77.4%	60.3%
Average active threads per warp	32	32
Average non-predicated-off threads	31.61	31.61

17.2 Warp cycles per instruction
This metric describes the average number of active warp cycles per issued instruction.

In the cold-cache report:
58.26 warp cycles per issued instruction


In the warm-cache report:
46.78 warp cycles per issued instruction


The warm-cache reduction is:
\[
\frac{58.26-46.78}{58.26}\times100
\]

\[
=19.70\%
\]

Do not confuse warp cycles per instruction with scheduler cycles per instruction.

There can be many resident warps simultaneously contributing warp cycles while the scheduler issues instructions from only one of them.

A useful relationship is:
\[
\text{Warp cycles per instruction}
\approx
\frac{\text{Active warps per scheduler}}
{\text{Instructions issued per scheduler cycle}}
\]

Cold cache:
\[
\frac{11.04}{0.189549}=58.24
\]

Warm cache:
\[
\frac{9.23}{0.197412}=46.76
\]

Both results closely match the corresponding Warp State Statistics.

This is an excellent mathematical cross-check connecting scheduler metrics to warp-state metrics.
17.3 What is a scoreboard?
A scoreboard is a hardware mechanism that tracks dependencies between instructions.

Consider the following conceptual SASS sequence:
LDG R4, [R2]
IADD3 R7, R8, R9, RZ
STS [R10], R4


The first instruction loads global-memory data into register R4.

The second instruction is independent of R4, so it may be able to execute while the load is outstanding.

The third instruction consumes R4. It cannot proceed until the required loaded value is ready.
LDG R4, [R2]                     IADD3
Produce R4                       Independent operation
  |                                    
  |
R4 not ready                     Independent work
Outstanding load                 Can help hide
  |Dependency wait               memory latency.
  |
STS [R10], R4
Consumes R4
Illustrative instructions, not an extracted SASS sequence from your source report.
When the next instruction requires the result of an unfinished memory operation, the warp can experience a scoreboard stall.
17.4 Long scoreboard stalls
Long scoreboard stalls relate to dependencies on operations serviced through the L1TEX subsystem, including global-memory loads. 
NsightCompute+1


Your kernel's global-memory load path makes LDG dependencies a strong candidate for the dominant stall reason.

However, the exact producer and consumer instructions should be identified using the Nsight Compute Source view.
Metric	Cold	Warm
Long scoreboard cycles per issued instruction	45.1041	28.2048
Percentage of total warp cycles	77.4%	60.3%

Long scoreboard stall comparison:
Cold cache  45.10 cycles
Warm cache 28.20 cycles
37.47% reduction
Average long-scoreboard warp cycles per issued instruction.
This is one of the most compelling results in your experiment.

Disabling cache flushing is associated with:
Reduced DRAM read traffic
            ↓
Reduced long-scoreboard waiting
            ↓
Reduced warp cycles per instruction
            ↓
Reduced kernel execution duration


The observations are consistent with this explanation, although a controlled replay experiment is needed to establish the precise magnitude.

Also, 45.10 cycles per issued instruction is not the same as saying that the DRAM latency of an individual load is 45.10 cycles. The metric is averaged across instructions and warp states.
17.5 Warp stall categories
Your screenshots contain many different stall categories. You should learn what each one means, but prioritize them according to the measured workload.
Warp state	Meaning	Priority here
Long Scoreboard	Waiting for L1TEX-related dependencies	Very high
Barrier	Waiting at synchronization	High
Short Scoreboard	Waiting for selected MIO-related dependencies, including shared-memory operations	Medium
Wait	Waiting for fixed-latency execution dependencies	Medium
MIO Throttle	MIO instruction queue or pipeline pressure	Medium
Selected	Warp selected to issue an instruction	Not a stall
Drain	Waiting for outstanding operations around warp completion	Low
Not Selected	Eligible warp not selected by scheduler	Low
Math Pipe Throttle	Required arithmetic pipeline is oversubscribed	Low
LG Throttle	Local/global memory instruction queue pressure	Low
Dispatch Stall	Instruction dispatch resources unavailable	Low
Branch Resolving	Waiting for control-flow resolution	Low
No Instruction	Next instruction is not yet available	Low
Membar	Waiting for memory-barrier requirements	Low
Sleeping	Warp is in a sleep state	Not significant here
Misc	Other classified scheduling conditions	Low

17.6 Comparing the dominant stalls
The following chart uses the exact reported long-scoreboard values and approximate visual readings for the smaller bars.
Long scoreboard:
Cold cache: 45.1
Warm cache: 28.2
Barrier:
Cold cache: 5.6
Warm cache: 7.8
Short scoreboard:
Cold cache: 2.1
Warm cache: 2.0
Wait:
Cold cache: 1.9
Warm cache: 1.9
MIO throttle:
Cold cache: 0.8
Warm cache: 1.8
Selected:
Cold cache: 1.0
Warm cache: 1.0
Cycles per issued warp instruction. Smaller values are approximate readings from the graphs.
Notice that the barrier stall becomes more prominent in the warm-cache configuration.

That does not necessarily mean your barrier implementation became worse. Other waiting times decreased, and warps may reach the barrier at different times as cache behavior changes.
17.7 Why barrier stalls occur
Your kernel follows this logical structure:
for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    tile[threadIdx.y + j][threadIdx.x] =
        in[(y + j) * width + x];
}

__syncthreads();

for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    out[(y + j) * height + x] =
        tile[threadIdx.x][threadIdx.y + j];
}


The synchronization ensures that every participating thread has completed its shared-memory writes before other threads read the transposed tile.
Why warps wait at a block barrier:








</pre>
