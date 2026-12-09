<pre>
Matrix 2048 x 2048 configuration, cold-cache vs. warm-cache
1. Executive summary  
Cold-cache duration    Warm-cache duration
20.48 µs               11.14 µs
Execution speedup      Runtime reduction
1.84×                  45.61%
          
Kernel execution duration — shorter is better
Cold cache ----------------------------------------  20.48 µs
Warm cache ---------------------                     11.14 µs

Performance metric              Cold cache      Warm cache
Kernel duration                 20.48 µs        11.14 µs
Elapsed cycles                  46,802          25,316
SM frequency                    2.28 GHz        2.26 GHz
Compute throughput              30.05%          55.69%
Memory throughput (SOL)         86.94%          84.64%
Executed warp instructions      2,719,744       2,719,744
Registers per thread            30              30
Theoretical occupancy           100%            100%
Active warps per scheduler      10.92           10.04
Eligible warps per scheduler    0.30            0.98
Issue slot utilization          18.74%          37.76%
Long scoreboard stall cycles    44.4918         10.224
Average active threads per warp 32              32

The most significant finding is that the exact same kernel executes approximately 
1.84 times as fast under warm-cache conditions, without reducing its instruction 
count or changing its launch configuration.
This demonstrates the importance of memory hierarchy, memory latency, cache residency, 
and warp scheduling in GPU performance.

The evidence also indicates a change in the principal memory-system limitation:
Cold-cache execution               Warm-cache execution
SM/Register                        SM/Register
  |                                   |
  V                                   V
L1/TEX                             L1/TEX
  |                                   |
  V                                   V
L2 Cache                           L2 Cache
  <strong>|</strong>                                   |
  <strong>V</strong>                                   V
<strong>DRAM</strong>                                DRAM
Primary pressure: off-chip         Primary pressure: on-chip L2
device memory.                     memory system.   

This transition from DRAM-dominated execution to L2-dominated execution.
2. Hardware and software environment
The Session(see screenshot in Profiling_Warnings_information.md) tab establishes 
the environment in which the performance measurements were collected.

2.1 Hardware configuration
The following information comes from the Nsight Compute Session and Device Attributes
screenshots.
Hardware attribute                        Value
GPU                                       NVIDIA GeForce RTX 5080
Architecture                              Blackwell
Compute capability                        12.0
Compilation target                        sm_120
Streaming Multiprocessors (SMs)           84
Texture Processing Clusters (TPCs)        42
Warp schedulers per SM                    4
Total warp schedulers                     336
Warp size                                 32 threads
Maximum threads per block                 1,024
Maximum resident threads per SM           1,536
Maximum resident warps per SM             48
Maximum warps per scheduler               12
Maximum resident blocks per SM            24
Registers per SM                          65,536
Maximum registers per thread              255
Maximum shared memory per SM              100 KiB
Default maximum shared memory per block	  48 KiB
Opt-in maximum shared memory per block	  99 KiB
Driver-reserved shared memory per block	  1 KiB
L2 cache capacity                         64 MiB
Maximum persisting L2 cache size          40 MiB
L2 slices                                 32
Framebuffer partitions                    4
Global memory bus width                   256 bits
Maximum reported GPU clock                2.64 GHz
Asynchronous copy engines                 2
Tensor map access supported               Yes
Thread block cluster launch supported     Yes

2.2 Understanding the RTX 5080 execution hierarchy
RTX 5080 - 84 SMs
<strong><ins>=</ins></strong> = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
Total 84 SMs

<strong><ins>=</ins></strong>, One Streaming Multiprocessor
SMSP 0      SMSP 1      SMSP 2      SMSP 3
Scheduler   Scheduler   Scheduler   Scheduler
= = = =     = = = =     = = = =     = = = =
= = = =     = = = =     = = = =     = = = =
= = = =     = = = =     = = = =     = = = =
= = = =     = = = =     = = = =     = = = =
12 Warps    12 Warps    12 Warps    12 Warps

Shared memory/L1 resources
Conceptual execution hierarchy. This is not a physical chip floor plan.
336                    4,032                      129,024
Warp schedulers        Maximum resident warps     Maximum resident threads

84 SMs * 4 warp schedule per SM =336 schedulers

84 SMs 48 Warp per SM = 4,032 warps

4,032 warp * 32 threads = 129,024 threads

Resident threads are not necessarily executing threads. A resident warp can be waiting 
for memory, synchronization, an execution pipeline, or an instruction dependency.
This distinction will become particularly important when we analyze Scheduler Statistics.

2.3 Software configuration
Software attribute                         Value
Operating system                           Ubuntu 24.04 Linux
Host architecture                          x86-64
Host CPU reported by profiler              AMD Ryzen 9 9900X
Reported CUDA version                      13.2
Nsight Compute                             2025.2.1.0
PerfWorks                                  0.1.0
Programming language                       CUDA C++
Profiling date                             December 3, 2026

3. Experimental methodology — cold cache and warm cache
The Session screenshots confirm that the two reports were collected with the correct 
cache-control settings.
3.1 Cold-cache profiling
The visible portion of your command line is equivalent to:
ncu --set full \
    --cache-control all \
    --launch-skip 10 \
    --launch-count 1 \
...
Report:
padded_2048x2048_cold.ncu-rep
3.2 Warm-cache profiling
ncu --set full \
    --cache-control none \
    --launch-skip 10 \
    --launch-count 1 \
...
Report:
padded_2048x2048_warm.ncu-rep

3.3 Explanation of each profiling option
Option                  Purpose
--set full              Collects an extensive set of profiling sections and metrics
--cache-control all     Flushes GPU caches before profiling replay iterations
--cache-control none    Disables profiler-controlled cache flushing
--launch-skip 10        Skips the first ten applicable kernel launches
--launch-count 1        Limits profiling to one applicable kernel launch

Nsight Compute may execute a kernel multiple times internally to collect counters 
that cannot be measured simultaneously. This process is known as kernel replay. 
Therefore, --launch-count 1 does not necessarily mean that the GPU executes the 
kernel only once during the entire profiling session.
3.4 What exactly is cold cache?
Cold cache means that the relevant data is not already resident in cache at the beginning of the measured operation, or that cache flushing is used to establish such a condition.

In the experiment:
--cache-control all
The profiler flushes the caches before the relevant replay passes.
Consequently, when the kernel requests the input matrix, most of the input data must 
be fetched from device DRAM.
3.5 What exactly is warm cache?
Warm cache means that previously accessed data remains available in the cache hierarchy
when it is accessed again.
--cache-control none
This setting does not actively warm up the cache. It simply prevents Nsight Compute 
from deliberately flushing it.
Previous kernel executions and profiling replay passes can leave data resident in 
cache.

The measured L2 hit rate of 99.91% and the extremely small amount of DRAM traffic 
confirm that the warm-cache report represents a highly cache-resident workload.

Important: --cache-control is a profiler option, not a CUDA compiler option. It 
belongs in the ncu command line, not in CMakeLists.txt.
3.6 What remains unchanged between the experiments?
Property                       Same in both reports?
Matrix dimensions              Yes
Kernel implementation          Yes
Thread block dimensions        Yes
Grid dimensions                Yes
Registers per thread           Yes
Shared memory allocation       Yes
Executed instruction count     Yes
Logical global memory accesses Yes
Cache-control setting          No
Actual memory traffic to DRAM  No
Execution duration             No

This is a useful controlled experiment because it isolates the effects of cache 
behavior reasonably well.

It is not perfectly controlled: GPU frequencies differ slightly, and replay can affect
cache contents and individual counter measurements. T

4. Understanding the kernel's computational workload
4.1 Matrix size
The matrix contains:
2048 * 2048=4,194,304

Each element is a single-precision float:
sizeof(float) = 4 bytes

The input matrix occupies:
4,194,304 * 4 = 16,777,216 bytes
          
The output matrix occupies the same amount.
Allocation          Bytes         Decimal MB         Binary MiB
Input matrix        16,777,216    16.777216          16
Output matrix       16,777,216    16.777216          16
Total               33,554,432    33.554432          32
MB and MiB are different units:
MB=1,000,000 bytes
MiB=1,048,576 bytes
This explains why the Nsight Compute Memory Chart displays approximately 16.78 MB, 
even though the matrix occupies exactly 16 MiB.
4.2 Why the entire working set can fit in L2
The GPU has 64 MiB of L2 cache, while the combined matrix allocations occupy 32 MiB.
          
L2 cache capacity ----------------------------------- 64 MiB
Input 16MiB      Output 16MiB       32 MiB Remaining Capacity
Nominal capacity comparison; this does not imply that CUDA reserves these exact 
regions of L2.
The working-set-to-cache-capacity ratio is:
(32 / 64) * 100 = 50%

This means that the input and output matrices can theoretically coexist in L2 
without requiring the entire cache capacity.

However, fitting into L2 does not guarantee a 100% hit rate. Cache associativity,
replacement behavior, other GPU activity, and access patterns can still affect 
residency.

The actual warm-cache measurements provide the evidence that the working set is 
largely resident.
4.3 Kernel launch configuration
The kernel uses:
constexpr int TILE_DIM   = 32;
constexpr int BLOCK_ROWS = 8;

dim3 block(TILE_DIM, BLOCK_ROWS);
dim3 grid(64, 64);
Launch property                   Value
Matrix                            2048 × 2048
Tile dimensions                   32 × 32
Block dimensions                  32 × 8 × 1
Grid dimensions                   64 × 64 × 1
Threads per block                 256
Warps per block                   8
Elements processed per block      1,024
Elements processed per thread     4
Total thread blocks               4,096
Total launched threads            1,048,576
Total launched warps              32,768
Why does each thread process four elements?
We use only 256 threads to process a 1,024-element tile.
(32 * 32) / (32 * 8) = 4

Each thread therefore processes four matrix elements.
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = <strong><ins>=</ins></strong> = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =  j= 0
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = <strong><ins>=</ins></strong> = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = j = 8
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = <strong><ins>=</ins></strong> = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = j = 16
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = <strong><ins>=</ins></strong> = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = j = 14
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =
          32 x 32 elements
The four <strong><ins>=</ins></strong> represent elements handled by thread (5, 2) at 
rows 2, 10, 18 and 26 of a single tile.
for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
{
    if (x < width && y + j < height)
    {
        tile[threadIdx.y + j][threadIdx.x] =
            input[(y + j) * width + x];
    }
}
This technique is a form of thread coarsening: increasing the amount of work assigned 
to each thread.

Thread coarsening can amortize thread-level setup and indexing work, but it can 
also increase register usage or reduce the number of independent threads available. 
It is an optimization trade-off, not automatically beneficial in every kernel.
5. GPU Speed of Light Throughput analysis
This is one of the first sections, examine the profiling CUDA kernel.
5.1 What is Speed of Light (SOL)?
Speed of Light is Nsight Compute terminology for normalized hardware throughput 
relative to a modeled peak sustainable performance level.

It helps answer questions such as:
- Is the workload primarily constrained by computation or memory?
- Which hardware subsystem is under the most pressure?
- Is the DRAM interface approaching its sustainable limit?
- Is the L2 cache subsystem becoming the principal limitation?
It does not mean that a percentage describes how much of the entire GPU is being used.
5.2 Measured results
Compute (SM) throughput:
Cold Cache                30.03%
Warm Cache                55.69%
Memory throughput:
Cold Cache                86.94%
Warm Cache                84.64%
L1/TEX cache throughput:
Cold Cache                33.40%
Warm Cache                65.57%
L2 cache throughput:          
Cold Cache                48.71%
Warm Cache                84.64%
DRAM throughput:
Cold Cache                86.94%
Warm Cache                0.04%       
Each one is normalized against its respective hardware throughput limit, 
not a common absolute bandwidth.
Metric                      Cold        Warm
Compute throughput          30.05%      55.69%
Memory throughput           86.94%      84.64%
L1/TEX throughput           33.40%      65.57%
L2 throughput               48.71%      84.64%
DRAM throughput             86.94%      0.04%
Average SM active cycles    43,066.69   21,418.30
DRAM frequency              14.74 GHz   14.77 GHz
5.3 Cold-cache interpretation
The cold-cache report contains:
Compute Throughput: 30.05%
Memory Throughput:  86.94%
DRAM Throughput:    86.94%
Notice that Memory Throughput and DRAM Throughput have the same value.
The most highly utilized memory subsystem is DRAM.
Furthermore, the cold-cache L2 hit rate is only 0.26%, indicating that the required 
data generally cannot be serviced by an existing L2 cache entry.
Conclusion: The cold-cache transpose is predominantly constrained by off-chip 
memory traffic and associated memory dependencies.
5.4 Warm-cache interpretation
The warm-cache report contains:
Compute Throughput: 55.69%
Memory Throughput:  84.64%
L2 Throughput:      84.64%
DRAM Throughput:     0.04%
Now the overall memory throughput matches L2 throughput rather than DRAM throughput.
The kernel remains memory-intensive, but most of its global-memory accesses are 
serviced by on-chip cache.

This is an example of a bottleneck shift.
Cache condition     Principal memory pressure
Cold cache          DRAM
Warm cache          L2 subsystem and its communication paths
The algorithm has not changed. The hardware subsystem limiting its performance 
has changed.
5.5 Why does compute throughput increase without changing the computation?
The executed instruction count is identical:
I_cold = I_warm =2,719,744
          
However, the warm-cache execution completes in substantially less time.
Instructions are therefore executed at a higher rate. Execution resources, 
particularly the load/store and address-related pipelines, become more heavily utilized.

This is why Compute Throughput increases from 30.05% to 55.69%.
<b>The GPU is not performing more computational work. It is performing the 
same work more rapidly.</b>
5.6 Why are Memory Throughput and DRAM Throughput different?
The high-level Memory Throughput metric considers multiple memory subsystem 
throughput metrics. It is not simply DRAM bandwidth utilization.
This is particularly important in the warm-cache report.

There are two differently expressed metrics:
GPU Speed of Light Memory Throughput: 84.64%
Memory Workload Analysis Memory Throughput: 344.83 MB/s
They are not contradictory.
The first is a normalized throughput metric that reflects the heavily utilized 
L2 subsystem. The second reports physical device-memory traffic per unit of time.

We can have almost no DRAM traffic while the L2 subsystem is working near its 
sustainable throughput limit.
6. Compute and memory throughput breakdown
The throughput breakdown helps us identify which individual hardware activities 
contribute to the high-level SOL values.
6.1 Compute throughput breakdown
Hardware metric                   Cold      Warm
LSU instructions executed         30.05%     55.69%
ADU instructions executed         21.87%     40.67%
Instructions executed             17.32%     32.10%
Issue active                      17.32%     32.10%
MIO instructions issued           17.31%     32.12%
FMA-heavy pipeline active         16.76%     30.93%
IDC request cycles active         15.19%     28.30%
MIO PQ write cycles active        6.68%      12.38%
MIO PQ read cycles active         6.68%      12.38%
ALU-heavy pipeline active         5.78%      10.84%
MIO-to-register-file writeback    4.38%      8.12%
FMA pipeline active               3.23%      5.95%
FP64 pipeline                     0%         0%
Tensor pipeline                   0%         0%
TMA pipeline                      0%         0%
          
Important hardware terminology:
Abbreviation   Meaning and purpose
LSU            Load/store unit; handles memory instructions
ADU            Address divergence unit; 
               services address-related and certain other instruction operations
ALU            Arithmetic logic unit
FMA            Fused multiply-add pipeline; 
               may also service certain integer operations depending on architecture
MIO            Memory input/output instruction path
IDC            Indexed constant cache
RF             Register file
CBU            Control-flow and branch-related execution unit
TMA            Tensor Memory Accelerator
Tensor         Matrix arithmetic execution resources
XU             Special-function execution pipeline

The exact division of instructions among physical pipelines is architecture-dependent. 
Do not assume that every integer opcode executes exclusively on a unit labeled ALU.
Why is LSU utilization the highest?
The kernel primarily performs data movement:
tile[ty + j][tx] = input[index];
and:
output[index] = tile[tx][ty + j];
These operations require global loads, shared-memory stores, shared-memory loads, 
and global stores.
Consequently, the LSU is naturally one of the most heavily utilized execution 
resources.
          
Why is the ADU also heavily utilized?
Even though matrix transpose does not perform floating-point arithmetic on the 
matrix values, it must compute memory addresses.
For example:
(y + j) * width + x
and:
(y + j) * height + x
These indexing expressions require integer arithmetic and address generation.
Later, in the SASS analysis, we will see that integer instructions account for 
a substantial fraction of the executed instruction mix.
6.2 Memory throughput breakdown
Hardware metric                         Cold     Warm
DRAM cycles active                      86.94%   0.04%
DRAM sectors                            78.17%   0.03%
L2 crossbar-to-L2-slice active cycles	48.71%	84.64%
L2 T sectors                            39.15%    71.73%
L2 D sectors                            29.32%    35.83%
L2 tag requests                         19.60%    35.95%
L2-slice-to-crossbar active cycles      19.65%    35.93%
L1 LSU input requests                   30.05%    55.69%
L1 data-pipeline LSU wavefronts         16.22%    31.14%
L1 data bank writes                     5.01%     9.28%
L1 data bank reads                      5.01%     9.28%
L2 sectors filled from device memory    39.05%    0.01%
L2: Xbar2lts Cycles Active
This is the most significant memory-throughput breakdown metric for the warm-cache
configuration.
L2: Xbar2lts Cycles Active = 84.64%
The names indicate traffic activity from the interconnect or crossbar toward the L2 slices.
Conceptually:
SM0       SM1       SM2       SM3       SM4       SM...
 |         |         |         |         |         |
----------On-Chip interconnect / crossbar------------
 |         |         |         |         |         |
 V         V         V         V         V         V
L2 slice  L2 slice  L2 slice  L2 slice  L2 slice  L2 slice
0         1         2         3         4         ...
          32 L2 slices reported by the device
          
The GPU contains many SMs that must send memory requests through an on-chip 
communication network.

Even if all requested data is resident in L2, those requests still consume 
interconnect bandwidth, cache lookup resources, and data-transfer capacity.

This explains why a high L2 hit rate does not make memory access instantaneous.

The warm-cache Xbar2lts metric suggests strong pressure on this path. 
It does not establish that the physical L2 data-array bandwidth alone is 
saturated.

The T and D metric families describe internal tag/data-related activity. 
I would not attempt to reverse-engineer their exact Blackwell implementation 
from these abbreviated names alone; their metric descriptions in the Raw or 
Metric Details view are the appropriate source for finer architectural 
interpretation.
7. Roofline analysis
7.1 What is the Roofline Model?
The Roofline Model relates arithmetic performance to arithmetic intensity and 
memory bandwidth.

Arithmetic intensity is commonly defined as:
AI=Floating-point operations / Bytes transferred
The classical performance model is:
P = min(P_peak,BW x AI)
Where:
Symbol    Definition
P         Attainable floating-point performance
P_peak    Peak floating-point compute performance
BW        Memory bandwidth
AI        Arithmetic intensity
Inline math: $\text{ref}[x \times \text{height} + y] = \text{in}[y \times \text{width} + x]$

Display block:
$$
\text{gridDim} = \left( \left\lceil \frac{\text{width}}{\text{TILE\_DIM}} \right\rceil,\; \left\lceil \frac{\text{height}}{\text{TILE\_DIM}} \right\rceil,\; 1 \right)
$$
</pre> 
