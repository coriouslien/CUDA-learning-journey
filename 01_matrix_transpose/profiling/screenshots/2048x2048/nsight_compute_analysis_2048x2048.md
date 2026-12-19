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

ADU instruction throughput increased from 21.87% under cold-cache conditions to 40.67% under
warm-cache conditions, representing an increase of approximately 85.96%. This increase does 
not necessarily indicate greater address divergence. Since both configurations execute the 
same kernel with identical matrix dimensions, the increase may be associated with a higher
instruction execution rate over fewer clock cycles. Further examination of raw ADU instruction
counts and the corresponding cycle normalization is necessary to confirm this hypothesis.

The ALU-heavy pipeline utilization increased from 5.78% under cold-cache conditions to 10.84%
under warm-cache conditions, representing an increase of approximately 87.54%. Although matrix
transpose does not perform floating-point arithmetic on matrix elements, integer arithmetic and
logical operations are required for thread indexing, address generation, boundary checking, and
loop control. The increased pipeline utilization may be associated with reduced memory 
dependency stalls and more frequent instruction execution. Further investigation of raw 
pipeline activity counters and cycle normalization is required to confirm this hypothesis.

The L1 data-pipeline LSU wavefront throughput increased from 16.22% under cold-cache 
conditions to 31.14% under warm-cache conditions, representing an increase of approximately
91.99%. This metric measures the normalized processing rate of LSU-related wavefronts,
including global and shared-memory operations. Since both configurations execute the same
matrix transpose kernel, the higher throughput may result from similar amounts of memory-
processing work being completed over fewer elapsed cycles rather than an increase in the 
number of wavefronts. Further analysis of raw wavefront counts, elapsed L1/TEX cycles, 
and shared-memory bank conflicts is necessary to confirm this explanation.

A wavefront is a unit of memory-processing work that can be handled together by a particular
L1/TEX pipeline stage in one processing cycle. A memory request may require multiple 
wavefronts when its processing requirements exceed the hardware's capacity for a single
wavefront. Excessive wavefronts can introduce additional processing overhead and reduce 
memory access efficiency.
In general, a greater number of wavefronts required to process the same amount of useful 
data can degrade performance because of additional pipeline processing overhead.
          
          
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

The DRAM sector throughput decreased dramatically from 78.17% under cold-cache conditions 
to 0.03% under warm-cache conditions, representing a relative reduction of approximately
99.96%. Since the combined input and output working set of 32 MiB is smaller than the 
RTX 5080's 64 MiB L2 cache capacity, this observation is consistent with substantial L2 cache
reuse. Despite the significant reduction in DRAM sector throughput, overall memory throughput
remained relatively high, suggesting that other resources within the GPU memory hierarchy
continued to be heavily utilized. Further examination of L2 hit rates and actual DRAM
read/write traffic is required to confirm this explanation.

The L1 data bank read and write throughput increased from 5.01% under cold-cache conditions 
to 9.28% under warm-cache conditions, representing an increase of approximately 85.23%. The
identical reported read and write percentages are consistent with the balanced data movement
characteristics of the shared-memory matrix transpose algorithm. The higher throughput under
warm-cache conditions may result from similar amounts of bank-access work being processed over
fewer elapsed cycles. Further examination of raw bank-access counts and elapsed L1/TEX cycles
is required to confirm this hypothesis.

The L2 sector fill throughput from device memory decreased from 39.05% under cold-cache
conditions to 0.01% under warm-cache conditions. This substantial reduction is consistent 
with effective L2 cache reuse, which reduces the need to retrieve data from DRAM. The result 
also correlates with the significant reduction in DRAM sector throughput observed under 
warm-cache conditions. Raw sector counts and L2 hit rates should be examined to confirm the
extent of cache reuse.
          
Sector, cache line, request, and wavefront four concepts separately:
Terminology      What it represents
Request          A command requesting memory work
Sector           An aligned 32-byte memory region
Cache line       A 128-byte region consisting of four sectors
Wavefront        A unit of pipeline processing work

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


  Performance (FLOP/s)
   ^
   │                        Compute ceiling
   │                     x──────────────────────
   │                   ╱ │
   │                 ╱   │
   │  Bandwidth    ╱     │
   │   ceiling   ╱       │    Compute-bound
   │           ╱         │
   │         ╱           │
   │       ╱  Memory-    │
   │     ╱     bound     │
   │   ╱                 │
   │ ╱                   │
   └─────────────────────┴──────────────────────>
                     Ridge point
             Arithmetic Intensity (FLOP/Byte)
The purpose of this diagram roofline model:

Is my CUDA kernel's performance limited by the speed of data movement or by the speed of
mathematical computation?

This is particularly relevant to your 2048 × 2048 matrix transpose because the kernel performs
extensive data movement but essentially no floating-point arithmetic on the matrix elements.
Understanding the two axes:
a). Y-axis: Performance (FLOP/s)
FLOP stands for floating-point operation.
FLOP/s means the number of floating-point operations performed per second.
For example:
float c = a + b;       // 1 FLOP
float d = a * b;       // 1 FLOP
float e = fmaf(a,b,c); // 2 FLOPs

Unit         Floating-point operations per second
FLOP/s       1
GFLOP/s      1 billion
TFLOP/s      1 trillion

b). X-axis: Arithmetic Intensity (FLOP/byte)
Arithmetic intensity measures how much floating-point computation is performed for each byte 
of data transferred at the memory level being analyzed.
AI = (Floating-point operations) /  Bytes transferred

For example:
FLOPs performed        Bytes transferred        Arithmetic intensity
100                    100                      1 FLOP/byte
1,000                  100                      10 FLOP/byte
10,000                 100                      100 FLOP/byte

Moving toward the right means performing more mathematical computation relative to the amount
of data moved.

Arithmetic intensity is not how fast your kernel runs. It describes the relationship between
computation and data movement.
          
Why does the bandwidth ceiling slope upward?
Suppose we have a hypothetical GPU with the following hardware specifications:
Hardware capability	Value
Peak memory bandwidth	1 TB/s
Peak FP32 computation	50 TFLOP/s

These are illustrative numbers to make the mathematics easier, not the measured specifications
of the RTX 5080.
If the kernel has an arithmetic intensity of 1 FLOP/byte:
P = Bandwidth x  AI
= 10^12 bytes/s x 1 FLOP/byte
= 10^12 FLOP/s
=1 TFLOP/s

Now suppose your kernel performs more arithmetic for each byte transferred.
Arithmetic intensity   Memory bandwidth     Maximum performance allowed by bandwidth
1 FLOP/byte            1 TB/s               1 TFLOP/s
5 FLOP/byte            1 TB/s               5 TFLOP/s
10 FLOP/byte           1 TB/s               10 TFLOP/s
20 FLOP/byte           1 TB/s               20 TFLOP/s
50 FLOP/byte           1 TB/s               50 TFLOP/s
The higher you move along the Y-axis, the greater the floating-point computational 
performance.

 TFLOP/s
  50 ┤                                      x 50 TFLOP/s
     │                                    ╱
  40 ┤┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╱┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
     │                                ╱
  30 ┤┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄╱┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
     │                            ╱
  20 ┤┄┄┄┄┄┄┄┄┄┄┄┄┄┄x 20 TFLOP/s╱┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
     │            ╱
  10 ┤┄┄┄┄┄┄x 10 TFLOP/s┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
     │   x 5 TFLOP/s
   0 ┼───┴──────┴──────┴──────┴──────┴──────┴──────┴────────►
     0  5 10    20     30     40     50     60     70
                 Arithmetic intensity (FLOP/byte)
Increasing arithmetic intensity increases the performance permitted by memory bandwidth.

This explains why the bandwidth ceiling slopes upward.

The slope is determined by memory bandwidth. A GPU with greater memory bandwidth has a higher
bandwidth ceiling at the same arithmetic intensity.

Why does the compute ceiling become horizontal?
Recall that the hypothetical GPU can perform a maximum of 50 TFLOP/s.
What happens if arithmetic intensity increases to 80 FLOP/byte?
The memory bandwidth would theoretically permit:
1 TB/s x 80 FLOP/byte
=80 TFLOP/s

However, the GPU's computational hardware can only execute 50 TFLOP/s.
Therefore:
Maximum performance = (80,50)
= 50 TFLOP/s

Increasing arithmetic intensity further cannot increase performance beyond the hardware's 
peak computational capability.

This explains why the compute ceiling is horizontal.
          
4. What exactly is the ridge point?
The ridge point is where the memory bandwidth ceiling intersects the compute ceiling.

At this point:
Memory Bandwidth x  AI
= Peak Compute Performance

Rearranging:
AI_ridge=
(Peak Compute Performance) / (Peak Memory Bandwidth)

Using our hypothetical GPU:
AI_ridge =
(50 TFLOP/s) / (1 x  TB/s)
=50 FLOP/byte

Arithmetic intensity	Theoretical limiting resource
Less than 50 FLOP/byte	Memory bandwidth
Exactly 50 FLOP/byte	Both ceilings intersect
Greater than 50 FLOP/byte	Computational throughput

NVIDIA uses this relationship in Nsight Compute to characterize the attainable 
floating-point performance of GPU kernels. 

Theoretical limitation: Memory bandwidth
P_max = (1 x 20,50)= 20 TFLOP/s

- Set arithmetic intensity to 10 FLOP/byte. Notice that memory bandwidth limits performance.
- Increase arithmetic intensity to 80 FLOP/byte. Notice that computational throughput limits
performance.
- Increase memory bandwidth from 1 TB/s to 2 TB/s. Notice how the ridge point moves to the 
left.
The entire Roofline Model can be expressed using one equation:
P_max =min(P_peak,BW x AI)

  Performance
   ▲
   │                                ┌───────────────────────────
   │                              ╱
   │                            ╱
   │                          ╱
   │                        ╱
   │                      ╱
   │                    x Theoretical limit
   │                  ╱ ^
   │                ╱   ┆
   │              ╱     ┆  Optimization opportunity
   │            ╱       ┆
   │          ╱         V
   │        ╱           x Measured performance
   │      ╱
   │    ╱
   │  ╱
   └────────────────────────────────────────────────────────────►
                        Arithmetic intensity

A kernel may achieve performance substantially below the roofline because of memory latency,
inefficient memory accesses, bank conflicts, instruction dependencies, insufficient latency
hiding, synchronization overhead, or other limitations.

Therefore, being located on the left side of the ridge point does not automatically prove 
that DRAM bandwidth is saturated.
Apply the Roofline Model to your 2048 × 2048 matrix transpose
The kernel essentially performs:
tile[threadIdx.y + j][threadIdx.x] =
    d_in[(y + j) * width + x];

followed by:
d_out[(y + j) * height + x] =
    tile[threadIdx.x][threadIdx.y + j];

We are moving data without performing floating-point arithmetic on the matrix elements.
Property                                          Value
Matrix dimensions                                 2048 × 2048
Elements                                          4,194,304
Useful input data                                 16 MiB
Useful output data                                16 MiB
Total useful global memory data movement          32 MiB
Floating-point operations                         0

Consequently:
AI = 0 / 33,554,432 = 0

The kernel has zero floating-point arithmetic intensity.

Remember the previous discussion about ALU-heavy pipeline utilization, the transpose kernel
performs integer arithmetic for address generation and indexing, but those operations are 
not counted as floating-point operations.

A conventional floating-point Roofline Model is therefore not particularly useful for
evaluating a pure matrix transpose kernel.

Actual Nsight Compute roofline charts typically use logarithmic axes, so a kernel with zero
FLOPs cannot be plotted normally on those axes.

That does not mean the kernel performs no useful work. It means that FLOP/s is not the
appropriate measure of its performance.
          
What should we measure instead?
For the matrix transpose, effective memory bandwidth is a more meaningful performance metric.
BW_effective =
(2 x W x H x sizeof(float) / (Kernel duration)

For example, suppose your 2048 × 2048 matrix transpose takes 10 microseconds.
BW_effective =
33,554,432 / (10  x (10^-6))
=3,355.44 GB/s

This is a hypothetical timing example. Effective bandwidth can exceed physical DRAM bandwidth
when significant data movement is serviced by on-chip caches.

For the current project, we would prioritize the following:
Performance metric                Importance
Kernel duration                   Very high
Effective memory bandwidth        Very high
L2 cache hit rate                 Very high
DRAM sectors                      Very high
Memory coalescing                 Very high
Excessive wavefronts              High
Shared-memory bank conflicts      High
Floating-point Roofline           Limited for pure transpose

Why we should still learn the Roofline Model
When we eventually study GEMM, CUTLASS, CuTe, and Tensor Core programming, the Roofline 
Model will become considerably more useful.
CUDA application                Typical arithmetic intensity     Potential limitation
Memory copy                     Zero                             Memory subsystem
Matrix transpose                Zero                             Memory subsystem
Vector addition                 Low                              Memory bandwidth
Matrix-vector multiplication    Relatively low                   Often memory bandwidth
Tiled matrix multiplication     Higher                           Memory or compute throughput
Optimized large GEMM            Potentially very high            Compute throughput

The actual limitation depends on the implementation, problem size, and hardware.
For example, shared-memory tiling in matrix multiplication allows you to reuse input data for
multiple floating-point calculations, increasing arithmetic intensity relative to DRAM traffic.
This can move a kernel toward the compute-bound region.
Key concepts to remember:
Diagram component            Meaning
X-axis                       Amount of computation per byte transferred
Y-axis                       Floating-point computation per second
Upward-sloping line          Memory bandwidth ceiling
Horizontal line              Computational throughput ceiling
Ridge point                  Intersection of the two ceilings(Memory bandwidth ceiling and 
                             Computational throughput ceiling)
Area below the roofline      Performance potentially attainable by the kernel
Measured performance point   Actual kernel performance

The fundamental principle is:
Memory-bound: The computational hardware could perform more work, but the memory subsystem
cannot supply data fast enough.

Compute-bound: The memory subsystem can supply sufficient data, but the computational 
hardware cannot execute arithmetic any faster.

For the current matrix transpose project, understand the Roofline Model as a foundational
concept, but concentrate the detailed performance analysis on memory bandwidth, cache reuse,
wavefronts, and data movement rather than floating-point throughput.

Official reference: 
<a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html?utm_source#roofline-charts">NVIDIA Nsight Compute Profiling Guide — Roofline Charts</a>
         
The sloped portion represents a bandwidth limitation. The horizontal portion 
represents the compute throughput ceiling.

Hierarchical roofline charts can include separate bandwidth ceilings for different 
memory levels, such as L1, L2 and DRAM.
          
7.2 Why does the kernel achieve 0% FP32 performance?
Both reports show:
FP32 peak performance achieved: 0%
FP64 peak performance achieved: 0%

Consider the actual operation:
output[col * height + row] =
    input[row * width + col];

We are moving floating-point values, not performing arithmetic on them.

There are no algorithmically required floating-point additions, multiplications,
divisions, or fused multiply-add operations.

Therefore:
AI_transpose = 0 / 33,554,432 = 0

The classical floating-point arithmetic intensity of the transpose is zero.

A logarithmic roofline chart cannot display a point at zero on its logarithmic axes, 
which explains the absence of a meaningful achieved floating-point performance point.

The square markers at the intersections of the roofline ceilings should not be 
mistaken for the kernel's measured performance points.
          
7.3 Why is Tensor Core utilization zero?
Tensor Cores are primarily designed for matrix arithmetic operations such as:
D=A x B+C

The kernel performs:
B_{j,i}=A_{i,j}

That is a rearrangement of data, not matrix multiplication.
The arithmetic operation tables showing zero operations across FP16, BF16, TF32, 
FP8, INT8 and other Tensor Core modes are expected.
There is no reason to optimize Tensor Core utilization in this implementation.
          
7.4 What performance metric should we use instead?
For a pure matrix transpose, the more informative performance measures are effective
memory bandwidth, elapsed duration, physical DRAM traffic, L2 traffic, instruction 
count and warp stall behavior.

This is why we should always choose performance metrics that correspond to the 
actual algorithm rather than blindly trying to maximize every available hardware counter.

8. Memory Workload Analysis
It provides the information needed to explain exactly why the warm-cache kernel 
is faster than the cold-cache kernel.
8.1 Memory Workload Analysis — Summary
Metric                        Cold cache    Warm cache
Physical memory throughput    820.36 GB/s   344.83 MB/s
L1/TEX hit rate               0%            0%
L2 hit rate                   0.26%         99.91%
L2 compression ratio          0             0
Memory Busy                   39.15%        71.73%
Max Bandwidth                 86.94%        84.64%
Memory Pipes Busy             30.05%        55.69%

Memory Busy: 39.15%(cold cache), 71.73%(warm cache):
Metric                                 Cold cache     Warm cache
L2 Compression Ratio                   0              0
Memory Busy                            39.15%         71.73%
DRAM Sectors                           78.17%         0.03%
L2 Sectors Filled from Device Memory   39.05%         0.01%

At first glance, the Memory Busy result may seem contradictory. However, reducing DRAM accesses
does not necessarily reduce the utilization of the entire GPU memory subsystem. L2 cache reuse
can actually increase the utilization of certain on-chip memory resources.
          
L2 Compression Ratio — why are both zero?
What is L2 compression?
L2 compression is a hardware feature that can represent certain data using fewer bytes without
losing the original information.

NVIDIA introduced hardware support for compute data compression with the Ampere architecture.
It can potentially reduce memory traffic and improve effective memory bandwidth for 
compressible data. 

Consider a simplified example of a 32-byte sector containing eight FP32 elements, all zeros.
Original data — 32 bytes
0    0    0    0    0    0    0    0    0    0
8 FP32 elements × 4 bytes = 32 bytes
Hardware compression:
------8 bytes-----===================24 bytes saved======================
Compression Ratio = 32 / 8 = 4:1
Hypothetical example to illustrate compression, not NVIDIA's actual compression encoding.
          
Not all data can be compressed effectively. Random data, for example, is generally more
difficult to compress than data containing repetitive patterns.
          
Why does (L2 compression ratio) matrix transpose report zero?
There are several possible reasons.
Possible reason                       Explanation
Compression was not enabled           Ordinary CUDA memory allocation does 
for the allocation                    not explicitly request compute data compression.
Data is not sufficiently              The matrix elements may not contain suitable patterns.
compressible
Hardware support                      Compute data compression support depends on the GPU.
No compression activity               No relevant compression operations were recorded 
                                      during profiling.

CUDA provides a mechanism to request compressible memory on supported devices through its
Driver API:
CU_MEM_ALLOCATION_COMP_GENERIC

This is used with cuMemCreate() and the CUDA Virtual Memory Management API. 

If we allocate the device memory using the conventional approach:
CHECK_CUDA(cudaMalloc(&d_in, bytes));
CHECK_CUDA(cudaMalloc(&d_out, bytes));

We are not explicitly requesting this compression feature.

That is a plausible explanation for the results.
          
How can you confirm this?
Look for these additional metrics in Nsight Compute:
Metric                          Purpose
L2 Compression Input Sectors    Number of sectors entering the compression unit
L2 Compression Success Rate     Percentage of applicable compression attempts that succeed
L2 Compression Ratio            Reported compression effectiveness

If all three metrics are zero, particularly the input sector count, that would indicate that 
no relevant compression activity was recorded.

A reported compression ratio of zero does not mean that the data has been compressed to zero
bytes.

L2 compression versus L2 cache reuse
These are two independent concepts.
Concept                 Objective
L2 compression          Reduce the physical data representation size
L2 cache reuse          Avoid retrieving the same data repeatedly from DRAM
L2 cache persistence    Give frequently reused data preferential cache retention

The warm-cache configuration can achieve excellent L2 cache reuse without performing any L2
compression.

For the current matrix transpose project, I would not spend much time investigating 
compression beyond understanding these fundamental concepts.

Memory Busy — why is warm cache higher?
Cold cache
--------------------------                                             39.15%
Warm cache
--------------------------------------------------------------         71.73%
Warm / Cold ratio     1.83×
Relative increase     83.22%

The reasoning is understandable. If we reuse data in L2 and avoid DRAM accesses, shouldn't
Memory Busy decrease?
The answer depends on which memory resources we are measuring.
          
What exactly is Memory Busy?
The corresponding Nsight Compute metric has commonly been defined as:
gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed

NVIDIA describes the underlying metric as measuring internal activity within caches and DRAM. 
Memory Busy is therefore not exclusively a measurement of DRAM utilization.
It is a composite throughput metric that reflects utilization of memory-related hardware
resources.

NVIDIA distinguishes three important measurements in the Memory Workload Analysis section. 

Metric              What it measures
Memory Busy         Utilization of memory-processing hardware units
Max Bandwidth       Utilization of communication bandwidth between memory units
Memory Pipes Busy   Utilization of pipelines involved in issuing memory instructions

We will need to verify the exact constituent counters for Memory Busy on the Blackwell GPU
before identifying which particular resource is responsible for the increase.
          
Why does reusing L2 not eliminate memory work?
Recall the padded shared-memory matrix transpose.
tile[threadIdx.y + j][threadIdx.x] =
    d_in[(y + j) * width + x];

Then:
d_out[(y + j) * height + x] =
    tile[threadIdx.x][threadIdx.y + j];

Regardless of whether the cache is cold or warm, the kernel still needs to perform the
following logical memory operations:
Memory operation                Cold cache     Warm cache
Global memory loads             16 MiB         16 MiB
Shared-memory stores            16 MiB         16 MiB
Shared-memory loads	16 MiB      16 MiB         16 MiB
Global memory stores            16 MiB         16 MiB
Total logical data movement     64 MiB         64 MiB

These are the algorithm's useful memory operations, not measured physical traffic at any 
single level of the hierarchy.
The fundamental difference is where the global memory data is supplied from and how quickly 
the memory operations can progress.
          
Cold-cache versus warm-cache memory activity
Cold-cache configuration:
DRAM (GDDR7)
|      ^
|      | DRAM Traffic
V      |    
L2 Cache
|      ^
|      | 
V      | 
L1/TEX and Shared Memory
|      ^
|      | 
V      | 
SM Registers
          
DRAM Sectors   78.17%
Memory Busy    39.15%
The memory operations may progress more slowly because of DRAM access latency and bandwidth
limitations.
Warm-cache configuration:

        ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐
        │               DRAM (GDDR7)                │
        └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┬ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘
                              ┆  Minimal traffic
                              ┆
        ┌─────────────────────┴─────────────────────┐
        │          L2 cache — Cached data           │
        └──────────────┬─────────────┬──────────────┘
                       │             ^
                       V             │
        ┌──────────────┴─────────────┴──────────────┐
        │         L1/TEX and shared memory          │
        └──────────────┬─────────────┬──────────────┘
                       │             ^
                       V             │
        ┌──────────────┴─────────────┴──────────────┐
        │              SM / Registers               │
        └───────────────────────────────────────────┘

DRAM Sectors   0.03%
Memory Busy    71.73%
The on-chip memory resources may process memory operations at a higher rate because cached 
data is more readily available.

Conceptual explanation consistent with the measurements. The arrow widths are illustrative, 
not measured bandwidth.
Warm cache does not eliminate data movement. It eliminates the need for certain data 
movements between DRAM and the on-chip memory hierarchy.
          
Understanding Memory Busy through a numerical example
Suppose a hypothetical memory-processing unit must perform 4,000 units of work.
Assume its peak rate is one unit of work per cycle.
Cold cache  40.00%                Warm cache72.73%
4,000 units of work               4,000 units of work
10,000 elapsed cycles             5,500 elapsed cycles

(4000 / 5500) x 100 = 72.73%

Simplified hypothetical example of normalized hardware throughput, not the exact calculation 
of the composite Memory Busy metric.
Change the warm-cache elapsed cycles to 5,000.

Notice that the utilization increases from 40% to 80%, even though the amount of work 
remains unchanged.

This is the same fundamental principle you encountered when studying ADU instructions, 
ALU-heavy pipeline activity, and LSU wavefront throughput.
          
Connecting all the profiling results:
Now look at the measurements we have studied.
Metric                           Cold cache     Warm cache     Warm / Cold
Memory Throughput                86.94%         84.64%         0.97×
Average SM Active Cycles         43,066.69      21,418.30      0.50×
ADU Instructions Executed        21.87%         40.67%         1.86×
ALU-heavy Pipeline Active        5.78%          10.84%         1.88×
LSU Wavefront Throughput         16.22%         31.14%         1.92×
L1 Data Bank Writes              5.01%          9.28%          1.85×
L1 Data Bank Reads               5.01%          9.28%          1.85×
DRAM Sectors                     78.17%         0.03%          0.00038×
L2 Sectors Filled from Device    39.05%         0.01%          0.00026×
L2 Compression Ratio             0              0              —
Memory Busy                      39.15%         71.73%        1.83×

Selected metrics — percentage of peak utilization
ADU Instructions Executed
Cold   21.87%
Warm   40.67%
ALU-heavy Pipeline Active
Cold   5.78%
Warm   10.84%
LSU Wavefront Throughput
Cold  16.22%
Warm  31.14%
L1 Data Bank Reads/Writes
Cold  5.01%
Warm  9.28%
Memory Busy
Cold  39.15%
Warm  71.73%
DRAM Sectors
Cold  78.17%
Warm  0.03%
L2 Sector Fills from DRAM
Cold  39.05%
Warm  0.01%

Notice that most of the on-chip pipeline utilization metrics nearly doubled, whereas the 
DRAM-related metrics decreased dramatically.

This suggests a potentially important shift in the way your kernel utilizes the memory
hierarchy.
          
Possible cause-and-effect relationship
Warm-cache conditions
        |
        v
Greater opportunity for L2 cache hits
        |
        v
Fewer requests to DRAM
        |
        v
Potentially reduced memory access latency
        |
        v
Potentially fewer memory dependency stalls
        |
        v
Warps progress through instructions more quickly
        |
        v
Higher on-chip memory-processing throughput
        |
        v
Higher Memory Busy percentage

Performance hypothesis. The exact causal relationship requires confirmation from cache hit
rates, elapsed cycles, kernel duration and warp stall statistics.
          
Is higher Memory Busy good or bad?
It depends on the circumstances.
Situation                    Interpretation
Higher Memory Busy and       Potentially better resource utilization
shorter kernel duration      utilization
Higher Memory Busy and       Investigate excessive memory work or          
longer kernel duration       contention
Higher Memory Busy and       Potentially effective on-chip memory reuse
fewer DRAM accesses
Memory Busy                  Investigate possible memory hardware saturation
approaching 100%          
Lower Memory Busy            Not necessarily better; hardware may be waiting for data

The objective is not necessarily to minimize Memory Busy.
The objective is to complete the required memory operations efficiently and minimize 
kernel execution time.

L2 Compression Ratio
Both cold-cache and warm-cache configurations reported an L2 compression ratio of zero. No
compression benefit was demonstrated by this metric. The result does not imply an absence of 
L2 cache reuse, because memory compression and cache reuse are independent mechanisms.
Additional compression counters are required to determine whether compression was attempted.

Memory Busy
Memory Busy increased from 39.15% under cold-cache conditions to 71.73% under warm-cache
conditions, representing a relative increase of approximately 83.22%. Despite the 
substantial reduction in DRAM sector throughput, on-chip memory-processing resources may 
have been utilized at a higher rate. This behavior is consistent with effective cache 
reuse and potentially reduced memory access latency. Further analysis of memory subsystem
counters and kernel duration is required to confirm this interpretation.

Key concepts:
Concept                Meaning
Memory traffic         Amount of data moved
Memory throughput      Rate at which memory work is performed
Memory Busy            Normalized utilization of memory-processing resources
Cache reuse            Avoiding repeated retrieval from lower memory levels
Compression            Reducing the physical representation of data

The most important:
Warm cache can reduce DRAM utilization while increasing on-chip memory utilization. 
These two observations are not contradictory.
In fact, shifting useful memory work away from relatively slow DRAM toward faster on-chip
memory resources is one of the fundamental objectives of GPU memory hierarchy optimization.
          
Memory Busy:
Memory Busy indicates utilization of the hardware units involved in memory 
processing.
Max Bandwidth:
Max Bandwidth represents pressure on the communication bandwidth of the memory 
subsystem.
Memory Pipes Busy:
Memory Pipes Busy indicates the utilization associated with issuing and 
executing memory instructions.

These three metrics help distinguish hardware processing pressure, data-transfer 
bandwidth pressure, and instruction throughput pressure.

In the cold-cache case, the dominant pressure is DRAM. In the warm-cache case, 
there is much higher utilization of the internal memory-processing resources, 
especially those associated with L2.
          
8.2 Cache hit-rate comparison
L2 cache hit rate — Memory Workload Analysis summary
Cold cache:       0.26%
Warm cache:       99.91%

L1/TEX cache hit rate:
Cold cache:       0%
Warm cache:       0%
          
What is a cache hit?
A cache hit occurs when a requested memory sector can be serviced using data 
already available in the corresponding cache.
          
What is a cache miss?
A cache miss occurs when the relevant cache cannot service the request as a hit.
A request may then need to proceed to a lower level of the memory hierarchy.

For an ordinary cacheable global load:         
               ┌──────────────────────────┐
               │  Warp issues global load │
               └────────────┬─────────────┘
                            │
                            V
                          ╱   ╲
                        ╱       ╲       Yes
                      <  L1 hit?  >──────────────┐
                        ╲       ╱                │
                          ╲   ╱                  │
                            │ No                 │
                            V                    │
                          ╱   ╲                  │
               No       ╱       ╲       Yes      │
         ┌────────────<  L2 hit?  >──────┐       │
         │              ╲       ╱        │       │
         │                ╲   ╱          │       │
         V                               │       │
   ┌───────────┐                         │       │
   │   DRAM    │                         │       │
   └─────┬─────┘                         V       V
         │              ┌──────────────────────────┐
         └─────────────>│   Data returned to SM    │
                        └──────────────────────────┘
8.3 Why is the L1 hit rate 0% in both configurations?
The matrix transpose does not repeatedly use each input element within the same 
kernel launch.

Each input element is generally:
1. Loaded from global memory.
2. Written to shared memory.
3. Read from shared memory by the appropriate thread.
4. Written to the output matrix.
The kernel has little inherent temporal reuse of global input data within a launch.

Furthermore, the working set is distributed across many SMs, each with private L1
resources. Repeated execution of the same kernel does not guarantee that a 
particular block will run on the same SM or find its previous data in L1.

Nevertheless, L2 is shared across the GPU, so successive kernel launches can 
reuse data there.

The L1 hit rate of 0% is consistent with a streaming workload and limited L1 reuse. 
The screenshots alone do not establish the exact cache-allocation policy selected 
for the global-load instructions; inspecting their SASS modifiers or running a 
cache-policy experiment would provide additional evidence.
                   
Spatial locality vs. temporal locality
These are two concepts that we should understand thoroughly.
Concept             Meaning                              The transpose
Spatial locality    Accessing nearby memory addresses    High
Temporal locality   Repeatedly accessing the same        Low within one launch  
                    data within a short interval	
Inter-kernel reuse  Reaccessing data across kernel       High in the
                    executions                           warm-cache experiment

A warp loading 32 consecutive floats exhibits excellent spatial locality, 
even if it never reads those particular floats again.
Therefore, a kernel can have:
Excellent memory coalescing
0% L1 cache hit rate
99.91% L2 cache hit rate

All three statements can be true simultaneously.
Do not interpret a low L1 hit rate as proof of poor memory coalescing.

9. Memory requests, sectors, wavefronts and coalescing
These concepts are essential for understanding the detailed Memory Workload Analysis
tables.
9.1 Memory instruction
A memory instruction is a machine instruction executed by a warp that requests a 
memory operation.
For example:
LDG
A global-load instruction may cause multiple threads in a warp to request their 
respective data.
9.2 Memory request
A request represents work submitted to a memory subsystem for servicing an 
instruction.
The number of requests associated with an instruction depends on the operation 
and hardware behavior.

In the particular global load and store results, the recorded instruction and 
request counts are equal.
                   
9.3 What is a sector?
In the memory tables used here, a sector represents 32 bytes of memory.
For a single-precision matrix:
(32 bytes) / (4 bytes/float)
= 8 floats per sector

A warp containing 32 threads, each accessing one consecutive 4-byte element, requests:
32 x 4=128 bytes

That corresponds to four 32-byte sectors when appropriately aligned.

                                         32 warp lanes
┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
│0│1│2│3│4│5│6│7│8│9│10│11│12│13│14│15│16│17│18│19│20│21│22│23│24│25│26│27│28│29│30│31│
└──┴──┴──┴──┴─┴─┴─┴─┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──────
 │ │ │ │ │ │ │ │ │ │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │  │
 V V V V V V V V V V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V  V
┌──────────────┬─────────────────────┬───────────────────────┬───────────────────────┐
│  4B × 8 lanes = 32 B  │  4B × 8 lanes = 32 B  │ 4B × 8 lanes = 32 B  │4B×8lanes=32B│
└───────────────────────┴───────────────────────┴───────────────────────┴────────────┘
└───────────────────────┘└──────────────────────┘└──────────────────────┘└───────────┘
        Sector 0                Sector 1                Sector 2                Sector 3
          32 B                    32 B                    32 B                    32 B

└────────────────────────────────────────────────────────────────────────────────────┘
                                      128 bytes requested

9.4 What is a wavefront?
A wavefront is a unit of work processed by the memory pipeline.
An instruction generates memory requests, and the hardware may need one or more 
wavefronts to process those requests. Complex memory-access patterns can 
require additional wavefronts, increasing the work performed by the memory 
subsystem.

Instructions, requests, sectors and wavefronts are related, but they are not
interchangeable units.

9.5 L1/TEX global load and store results
The following logical memory-access counts are identical in the cold-cache and 
warm-cache reports.
Metric                            Global load        Global store
Instructions                      131,072            131,072
Requests                          131,072            131,072
Sectors                           524,288            524,288
Sectors per request               4                  4
Hit rate                          0%                 0%
Bytes                            16,777,216         16,777,216
Sectors forwarded/missed to L2   524,288            524,288

Let us derive these numbers directly from the CUDA launch configuration.
Step 1: Number of blocks
64 x 64=4,096 block

Step 2: Number of warps per block
256(one block) / 32 = 8 wraps

Step 3: Total warps
4,096 x 8=32,768 warps

Step 4: Each warp performs four global-load instructions
32,768 x 4=131,072

Step 5: Four sectors per global-load request
131,072 x 4=524,288

Step 6: Total global-load bytes
524,288 x 32=16,777,216

This matches the measured global-load byte count exactly.
The same calculation applies to global stores.
                   
9.6 Global memory coalescing efficiency
The useful data requested by the application is:
B_useful=16,777,216 bytes

The sector-level data footprint is:
B_sectors=524,288 x 32
B_sectors=16,777,216 bytes

The derived sector utilization is therefore:
eta=
(B_useful / B_sectors) x 100 = 100%

For this aligned matrix configuration, both global loads and stores achieve 
the ideal sector count.
This is a particularly strong result.

We should not automatically extend this claim to all arbitrary matrix dimensions, 
because partially populated or misaligned edge tiles may exhibit different sector
utilization.
                   
10. Shared memory analysis
10.1 Why does the kernel allocate 4,224 bytes?
The padded tile is:
__shared__ float tile[TILE_DIM][TILE_DIM + 1];
Substituting TILE_DIM = 32:
__shared__ float tile[32][33];

The memory allocation is:
32 x 33 x 4=4,224 bytes

Without padding:
32 x 32 x 4=4,096 bytes

The additional memory is only:
4,224-4,096=128 bytes

The extra 128 bytes change the row stride of the shared-memory tile, 
substantially improving its bank-access pattern during transposed reads.
10.2 What is a shared-memory bank?
Shared memory is divided into banks to allow many threads to access different 
locations concurrently.
For ordinary 32-bit shared-memory accesses, the basic bank-mapping model is:
Bank ID=
floor(Byte address / 4) mod 32

A bank conflict occurs when threads request different words mapped to the same bank 
within a transaction that cannot service them together.

Such accesses may require additional serialized work.
                   
10.3 Unpadded versus padded shared-memory tile
For an unpadded tile:
float tile[32][32];
A column access uses word offsets:
0, 32, 64, 96, 128, ...

Therefore:
(32 x  lane) mod 32 = 0
Every lane in this example maps to the same bank.

For a padded tile:
float tile[32][33];
A column access uses word offsets:
0, 33, 66, 99, 132, ...

Therefore:
(33 x  lane) mod 32 = lane
Each lane maps to a distinct bank.

Unpadded [32][32]   Padded [32][33]
Bank accessed by each warp lane
Lane 0     Lane 1     Lane 2     Lane 3     Lane 4     Lane 5     Lane 6      Lane 7
B0         B1         B2         B3         B4         B5         B6          B7
Lane 8     Lane 9     Lane 10    Lane 11    Lane 12    Lane 13    Lane 14     Lane 15
B8         B9         B10        B11        B12        B13        B14         B15
Lane 16    Lane 17    Lane 18    Lane 19    Lane 20    Lane 21    Lane 22     Lane 23
B16        B17        B18        B19        B20        B21        B22         B23
Lane 24    Lane 25    Lane 26    Lane 27    Lane 28    Lane 29    Lane 30     Lane 31
B24        B25        B26        B27        B28        B29        B30         B31

District bank accessed: 32
Idealize conflict degree: 1-way
bank(lane) = (33 x lane) mode 32

This is the fundamental reason for adding one column of padding.
                   
10.4 The measured shared-memory results
Metric                        Cold cache	Warm cache
Shared-load instructions      131,072             131,072
Shared-load requests          131,072             131,072
Shared-load wavefronts        131,347             131,573
Shared-load bank conflicts    231                 542
Shared-store instructions     131,072             131,072
Shared-store requests         131,072             131,072
Shared-store wavefronts       131,072             131,072
Shared-store bank conflicts   0                   0
Other wavefronts              69,631              69,663
Other bank conflicts          64                  3
Total wavefronts	332,050	332,308
Total bank conflicts	295	545
Total shared-memory throughput (% Peak)	8.46%	15.69%

Comparison of shared-load bank conflicts:
Cold cache    231
Warm cache    542
Warm / Cold ratio      2.35×
Additional conflicts   311

The warm-cache configuration has approximately 134.63% more reported bank conflicts.
However, this raises two important questions:
- Why are there any bank conflicts when we have already padded shared memory?
- Why does changing the global memory cache condition affect the measured shared-memory 
bank conflicts when the shared-memory access pattern remains unchanged?
                   
Should the padded shared memory have bank conflicts?
Recall the shared-memory declaration:
__shared__ float tile[32][33];

And the shared-memory load:
tile[threadIdx.x][threadIdx.y + j]

The shared-memory bank index is calculated as:
Bank = (33x+y+j) mod 32
Since:
33 mod 32 = 1

We can simplify this to:
Bank=(x+y+j) mod 32

For simplicity, assume threadIdx.y = 0 and j = 0.
Thread    Shared-memory address       Bank
0         tile[0][0]                  0
1         tile[1][0]                  1
2         tile[2][0]                  2
3         tile[3][0]                  3
...       ...                       ...
30        tile[30][0]                30
31        tile[31][0]                31
Padded shared-memory access
Padded shared-memory access:
32 threads in one warp:
= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = 
| | | | | | | | | | | | | | | | | | | | | | | | | | | | | | | |
<strong><ins>= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =</strong></ins>
Bank 0                                                                   Bank 31
Expected wavefronts per scalar load request 1
Expected intra-warp bank conflicts  0
Therefore, mathematically, your shared-memory access pattern should be free of intra-warp 
bank conflicts for these scalar FP32 accesses.
So where do the 231 and 542 bank conflicts come from?
          
3. Two different types of bank conflicts
There is one finding an NVIDIA developer forum discussion addressing almost exactly the same
situation as this case.

A CUDA programmer implemented a padded matrix transpose but still observed nonzero bank
conflicts in Nsight Compute.

NVIDIA explained that the L1 cache and shared memory are backed by the same physical memory
banks. Multiple hardware clients accessing those banks simultaneously can introduce 
additional conflicts, even when individual warp access patterns are conflict-free. 

This distinction is extremely important.
          
3.1 Intra-warp bank conflicts
These occur when multiple threads within the same warp access different addresses mapped to 
the same shared-memory bank.
Thread 0    Thread 1    Thread 2    Thread 3
   |           |           |           |
   -------------------------------------
                     |
                   Bank 0
Four threads request different addresses in the same bank.Your shared-memory padding is
designed to eliminate this type of conflict.  
3.2 Cross-client bank conflicts
These can occur when different hardware clients compete for the same physical memory banks.
Warp A                             Another Client
Shared Memory Load                 L1 Cache Activities
        |                                 |
        |                                 |
       --------------------------------------
          L1/TEX and Shared Memory resources
                 |                    |
                 -----------------------
                            |
                            V
         B0   B1   B2   B3   <strong><ins>B4</ins></strong>   B5   B6   B7
Completion for Physical Bank Resources
Simplified conceptual illustration of cross-client contention, not an exact Blackwell 
circuit diagram.

The shared-memory padding cannot guarantee the elimination of this second type of conflict.
Characteristics              Intra-warp conflicts             Cross-client conflicts
Caused by                    Thread memory access pattern     Simultaneous hardware activity
Influenced by                Yes                              Not directly
shared-memory padding
----------------------------------------------------------------------------------------
Can vary with execution      Generally not for an             Yes
timing                       identical access pattern
----------------------------------------------------------------------------------------
Can appear in Nsight         Yes                              Yes
Compute Details page
----------------------------------------------------------------------------------------
4. Why does warm cache have more bank conflicts?
Recall the metrics we have studied.
Metric                        Cold cache     Warm cache   Warm / Cold
Average SM Active Cycles      43,066.69      21,418.30    0.50×
LSU Wavefront Throughput      16.22%         31.14%       1.92×
L1 Data Bank Writes           5.01%          9.28%        1.85×
L1 Data Bank Reads            5.01%          9.28%        1.85×
Memory Busy                   39.15%         71.73%       1.83×
DRAM Sectors                  78.17%         0.03%        0.00038×
Shared-load bank conflicts    231            542          2.35×

A plausible explanation is that warm-cache execution allows memory operations to progress 
at a higher rate, increasing the opportunity for different clients to compete for the 
physical memory banks.
          
Warm-cache conditions
        |
        V
Reduced DRAM traffic
        |
        V   
Potentially reduced memory access latency
        |
        V
Higher rate of memory operations
        |
        V
Greater opportunity for simultaneous bank accesses
        |
        V
Potential increase in cross-client bank conflicts

Proposed explanation, not yet a confirmed causal relationship for the kernel.
The important difference from our previous discussions is that these are actual conflict
counts, not throughput percentages. Therefore, fewer elapsed cycles alone cannot explain 
the increase. Changes in execution timing and resource contention are plausible contributing
factors.
5. Are 231 and 542 bank conflicts significant?
Before worrying about these numbers, we should compare them with the total amount of 
shared-memory work performed by the kernel.

The matrix contains:
2048 x 2048=4,194,304

Assuming each element is loaded once from shared memory and each warp executes scalar FP32
loads with 32 active threads:
4,194,304 elements / 32 threads = 131,072 warps

The theoretical number of shared-memory warp load requests is 131,072.
Metric                                    Cold cache    Warm cache
Theoretical shared-load requests          131,072       131,072
Measured bank conflicts                   231           542
Conflicts per 100 theoretical requests	  0.176         0.414
Reported conflict count relative to theoretical shared-load requests
Cold cache ------------------                                                0.176%
Warm cache ----------------------------------------------------------------- 0.414%
0%                                     0.5%                                  1%

Scale: 0–1%. Estimated normalization, not the measured percentage of requests 
experiencing conflicts.
Although the warm-cache conflict count is more than double the cold-cache count, both values
appear very small relative to the theoretical number of requests.

This calculation should be verified using the actual shared-load request counts from the
profiling report.
6. How to confirm that the shared-memory padding works
To learn about Nsight Compute.

There is a distinction between the Details page and the Source page.
Nsight Compute page                     Bank conflict information
Details — Memory Workload Analysis	Aggregate hardware conflicts, including 
                                        cross-client contention
Source — Source Counters                Conflicts attributable to individual instruction 
                                        access patterns

NVIDIA explicitly documents this distinction. 
Go to the Source page and examine the shared-memory load instructions (LDS).
Look for the following metrics:
L1 Wavefronts Shared
L1 Wavefronts Shared Ideal
L1 Wavefronts Shared Excessive
L1 Conflicts Shared N-Way
In particular:
Excessive Wavefronts
= Actual Wavefronts - Ideal Wavefronts

If we find zero excessive shared-memory wavefronts attributable to the transpose load
instructions on the Source page, that would support the conclusion that the padding
successfully eliminates access-pattern-induced bank conflicts.

The small nonzero counts on the Details page could then be explained by additional hardware contention.
7. Comparison with an unpadded matrix transpose
Imagine that you had declared:
__shared__ float tile[32][32];
For the conventional column-wise scalar FP32 load, we would theoretically expect a 32-way 
bank conflict.
Property                                      Unpadded      Padded
Shared-memory row stride                      32            33
Banks accessed per illustrated warp load      1             32
Ideal wavefronts per request                  1             1
Expected wavefronts per request               32            1
Expected excessive wavefronts per request     31            0

For the entire matrix, the unpadded implementation would theoretically generate:
131,072 x 31=4,063,232

excessive shared-memory load wavefronts, assuming the described scalar access pattern.

Compare that theoretical overhead with the current measured aggregate conflict counts of 
231 and 542. They are different metrics, but the scale illustrates why the current counts 
are not particularly alarming.
          
8. Should we optimize these bank conflicts?
At this stage, we would not recommend modifying the kernel to eliminate these small 
remaining counts.
First, examine the following metrics when we reach them:
Metric                        Purpose
Shared-load requests          Establish the amount of shared-memory work
Shared-load wavefronts        Measure pipeline processing work
Excessive shared wavefronts   Identify access-pattern inefficiency
Shared-store bank conflicts   Investigate write-side contention
Short Scoreboard stalls       Investigate possible shared-memory dependency latency
Kernel duration               Determine actual performance impact

There is currently insufficient evidence that these small conflict counts constitute a
meaningful performance bottleneck.

The measured shared-load bank conflicts increased from 231 under cold-cache conditions 
to 542 under warm-cache conditions. Although the kernel uses a padded shared-memory 
layout designed to eliminate intra-warp bank conflicts, Nsight Compute's aggregate bank
conflict counters can also include contention between clients accessing the same physical
memory banks. The higher memory-processing activity under warm-cache conditions may 
contribute to increased contention. However, both conflict counts are relatively small 
compared with the theoretical number of shared-memory load requests. Source-level excessive
wavefront metrics should be examined to confirm the effectiveness of shared-memory padding.

10. References worth studying
I particularly recommend the first reference because the programmer encountered almost exactly the same problem as you.
- <a href="https://forums.developer.nvidia.com/t/ncu-detects-bank-conflicts-in-matrix-transposition-after-padding/239100/6?utm_source">NVIDIA Developer Forum — Ncu detects bank conflicts in matrix transposition after padding</a>
- <a href="https://docs.nvidia.com/nsight-compute/ComputeTriage/?utm_source">NVIDIA Nsight Compute — Compute Triage Guide</a>
- <a href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html?utm_source=">NVIDIA CUDA C++ Best Practices Guide — Shared Memory</a>
The most important lesson is that a conflict-free shared-memory access pattern does not necessarily guarantee 
zero aggregate hardware bank conflicts.

The padding addresses the conflicts caused by the algorithm's memory access pattern. Additional conflicts 
can arise from competition for physical hardware resources during execution.

Are these Other Bank Conflicts significant?
We can compare the conflict counts relative to Other wavefront counts.
Cold = (64 / 69,631) x 100
=0.0919%

Warm = (3 / 69,663) x 100
=0.0043%

Metric                          Cold cache     Warm cache
Other wavefronts                69,631         69,663
Other bank conflicts            64             3
Conflicts per 100 wavefronts    0.0919         0.0043

Both cold-cache and warm-cache configurations reported zero shared-store bank conflicts, consistent with the 
conflict-free row-wise shared-memory store pattern. Other wavefront counts remained nearly identical at 
69,631 and 69,663, indicating comparable amounts of additional pipeline-processing activity. Other bank 
conflicts decreased from 64 to 3. These conflicts may include hardware arbitration and resource contention 
rather than conflicts directly caused by the shared-memory layout. Given their relatively small counts, they 
are unlikely to constitute a significant performance bottleneck, although further source-level analysis is 
required for confirmation.

          
10.5 Why are there still bank conflicts?
We might reasonably expect every bank conflict counter to be zero because we 
padded the shared-memory tile.

However, the actual measurements show small nonzero counts.
For the cold-cache shared loads:
(131,347 / 131,072) approx 1.00210

For the warm-cache shared loads:
(131,573 / 131,072) approx 1.00382

Derived metric                          Cold      Warm
Shared-load wavefronts per request      1.00210   1.00382
Excess shared-load wavefronts           275       501
Excess wavefronts relative to requests  0.210%    0.382%
Shared-store wavefronts per request     1.000     1.000

These values are extremely close to the ideal of one wavefront per request.
The logical padded indexing eliminates the classic 32-way column-access conflict 
pattern. However, the hardware counters still report a small number of 
bank-conflict events.

The aggregate performance counters do not provide sufficient information to identify the precise cause of 
every remaining bank conflict. Additional instruction-level analysis is required to distinguish 
access-pattern-induced conflicts from hardware resource contention. Hardware arbitration, overlapping 
requests, and counter collection effects are possible factors, but should not be presented as proven 
causes.

Also, the bank-conflict count and excess-wavefront count are not numerically 
identical. Do not force them into a one-to-one relationship.

Intra-warp bank conflict: A conflict that occurs when multiple threads within the same warp access different 
shared-memory addresses mapped to the same memory bank during a memory instruction, requiring serialized 
processing.
          
What should we conclude?
The padded shared-memory layout is highly efficient in this experiment. 
The measured shared-load wavefront counts are very close to the ideal, and 
shared stores report zero bank conflicts.

It would be inaccurate to claim that Nsight Compute measured absolutely zero 
shared-memory bank conflicts for the entire kernel.
          
10.6 Does shared memory currently limit the kernel?
There is little evidence that shared-memory bank conflicts are the principal 
performance limitation.

The shared-memory access pattern is efficient, shared-memory throughput is 
relatively low, and the most prominent warp stalls are associated with long 
scoreboard dependencies.

Shared-memory-related instruction pressure becomes more important in the warm-cache case, as discussed later 
under MIO Throttle and Short Scoreboard.

11. Memory Chart and actual data movement
11.1 Understanding the conventional transpose data path
The logical sequence for the current implementation is:
// Phase 1
tile[ty + j][tx] = input[input_index];

__syncthreads();

// Phase 2
output[output_index] = tile[tx][ty + j];

At the machine-instruction level, the principal data-movement sequence is conceptually:
LDG  — Global memory load into registers
STS  — Store registers into shared memory

BAR  — Thread block synchronization

LDS  — Shared memory load into registers
STG  — Store registers into global memory

Global Input
 16 MiB
   | LDG
   V
Thread Registers
Loaded Matrix elements
   | STS
   V
Padded shared-memory tile
32 x 33 floats per block
__threads() | LDS
            V
Thread registers
Transposed element order
    | STG
    V
Global output
16 MiB
Logical instruction data path. The global loads and stores travel through the applicable cache hierarchy.

The key point is that your conventional implementation stages the data through thread registers before storing 
it into shared memory.

This is different from hardware-assisted asynchronous global-to-shared transfers.
          
11.2 Cold-cache physical traffic
The Device Memory table reports:
Metric                Read            Write          Total
DRAM sectors          524,400         632            525,032
DRAM bytes            16,780,800      20,224         16,801,024
DRAM throughput       819.375 GB/s    0.9875 GB/s	   820.3625 GB/s
Percentage of peak    86.83%          0.10%          86.94%

          
Notice that DRAM reads are approximately equal to the input matrix size.
The small excess above 16 MiB can reflect additional traffic beyond the matrix payload.

However, the physical DRAM writes are surprisingly small compared with the 16 MiB output matrix.
DRAM read traffic is approximately 830 times greater than DRAM write traffic.

Writing the output matrix:
d_out[(y + j) * height + x] =
    tile[threadIdx.x][threadIdx.y + j];

During this phase, the transposed data is stored into global memory through the memory hierarchy.
Shared Memory
    |
    V
Registers
    |
    V
LSU / L1/TEX path
L2 Cache
Most output data likely retained here
   :
   :  Limited write-back
   :
   V
DRAM
Measured DRAM write                   20,224 bytes

Does cudaDeviceSynchronize() force L2 to write back to DRAM?
No. 
transpose_shared_padded<<<grid, block>>>(...);
CHECK_CUDA(cudaDeviceSynchronize());

cudaDeviceSynchronize() waits for preceding device work to complete. It does not guarantee that all dirty L2 
cache lines are flushed to physical DRAM.

The output data can be logically correct, globally visible under the appropriate synchronization requirements, 
and still reside in L2.

Similarly, when you subsequently execute:
CHECK_CUDA(cudaMemcpy(
    h_out,
    d_out,
    bytes,
    cudaMemcpyDeviceToHost));

the memory system ensures that the correct output is retrieved.
The Device Memory table for the profiled transpose kernel does not necessarily include subsequent data 
transfers or later cache write-backs.

The measured DRAM read traffic was 16,780,800 bytes, which closely matches the theoretical input matrix size 
of 16,777,216 bytes. However, the measured DRAM write traffic was only 20,224 bytes, despite the kernel 
logically storing 16 MiB of transposed output data.

This substantial asymmetry is consistent with the write-back behavior of the L2 cache. The output data may 
remain in L2 without being immediately written to physical DRAM. Furthermore, the combined input and output 
working set occupies only 50% of the nominal L2 cache capacity, potentially reducing the need for cache 
eviction and write-back during kernel execution.
          
Key concepts:
Terminology                  Meaning
Global memory store          A logical write to a global memory address
DRAM write                   A physical transfer to device memory
Write-back cache             A cache that can defer writes to the next memory level
Dirty cache line             A cache line containing modified data
Clean cache line             A cache line without pending modifications
Eviction                     Removing cached data to make room for other data
Write-back                   Propagating modified cached data to the next memory level

          
Global memory versus DRAM:
Property                           Global Memory                      DRAM
Full name                          Global memory                      Dynamic Random Access Memory
Concept                            Logical memory address space       Physical memory hardware
Perspective                        CUDA programmer                    GPU hardware engineer
Allocation                         cudaMalloc()                       Physical memory managed by the system
Access                             Global load/store instructions     Physical memory transactions
Can accesses be served by L2?      Yes                                DRAM itself is a separate hardware level

                    GPU Chip
SM 1                 SM 2                 SM N
Registers            Registers            Registers
L1 Cache             L1 Cache             L1 Cache
Shared Memory        Shared Memory        Shared Memory
      ^                    ^                   ^
      |                    |                   |
      V                    V                   V
------------------------------------------------------
                        |
                        V
                       L2 Cache
               64 MiB shared amount SMs
                        ^
                        |  Memory interface
                        V
               Physical DRAM (GDDR7)
                   16G RTX 5080

Global Memory: A logical CUDA memory space accessible by threads across the GPU. Its data is normally backed 
by device DRAM, but accesses may be serviced by the cache hierarchy.

DRAM: Physical memory hardware used to store data. On the RTX 5080, this hardware is GDDR7 memory.

Global memory access: A logical memory operation that may be serviced by L1, L2, or physical device memory.

DRAM access: A physical memory operation involving the device's external memory hardware.

The most important concept to remember is:
Global memory access neq DRAM access



          
11.3 Why does the kernel not write 16 MiB to DRAM?
This is one of the most important observations in the entire profiling experiment.

The output matrix receives 16 MiB of logical global stores, but global memory is an address space. A global 
store does not necessarily cause an immediate physical DRAM write.

Data written by a kernel can reside in the L2 cache. Dirty cache data can be written back later when necessary.
                      
                       

                             ┌───────────────────────┐
                             │       L2 cache        │
                             │                       │
┌────────────────────┐       │   [=====]   [=====]   │       ┌────────────────────┐
│         SM         │16 MiB │   [=====]   [=====]   │ Later │        DRAM        │
│   Global stores    │──────►│   [=====]   [=====]   ├┄┄┄┄┄┄►│                    │
└────────────────────┘       │   [=====]   [=====]   │       └────────────────────┘
                             │                       │
                             │   Dirty output data   │
                             └───────────────────────┘
                           Conceptual write-back behavior


The measurements strongly support the interpretation that most output data 
remains within L2 during the measured kernel interval.

It does not mean that the transpose failed to write the output matrix.
It also does not mean that the result never reaches DRAM. Some writeback 
activity may occur outside the measured kernel interval.
          
11.4 Warm-cache physical traffic
The Device Memory table reports:
Metric                     Read         Write        Total
DRAM sectors               8            112          120
DRAM bytes                 256          3,584        3,840
DRAM throughput            22.99 MB/s   321.84 MB/s  344.83 MB/s
Percentage of peak         0.00%        0.03%        0.04%
                   
Compare these two configurations.
Measured physical DRAM traffic per profiled kernel
Cold cache:                              Warm cache: 3.840 KB   
16.801 MB                                3.840 KB 
16,801,024 bytes                         3,840 bytes
99.977% less DRAM traffic
Approximately 4,375 times fewer measured DRAM bytes in the warm-cache report.
The logical amount of global-memory work remains exactly the same.
However, physical DRAM traffic is almost completely eliminated in the warm-cache
configuration.

This is compelling evidence of the effect of L2 cache residency.

12. L2 cache detailed analysis
12.1 L2 request and sector counts
Metric                         Cold cache      Warm cache
L1/TEX load requests           131,072         131,072
L1/TEX store requests          131,072         131,072
L1/TEX total requests          262,144         262,144
Load sectors                   524,288         524,288
Store sectors                  524,288         524,288
Total L1/TEX sectors           1,048,576       1,048,576
Load bytes                     16,777,216      16,777,216
Store bytes                    16,777,216      16,777,216
Total L1/TEX bytes             33,554,432      33,554,432
L1/TEX load hit rate at L2     0%              99.99%
L1/TEX store hit rate at L2    0%              100%
L1/TEX total hit rate at L2    0%              99.99%
L2 GPU Total hit rate          0.26%	       100.00%

There is an important distinction here:
The same number of requests reaches L2 in both experiments, but the outcome of 
those requests is different.

In the cold-cache configuration, the input sectors generally miss in L2. 
In the warm-cache configuration, they are overwhelmingly serviced by resident 
cache entries.

A full-sector store miss need not cause the GPU to read the old contents of 
that sector from DRAM before overwriting it. That is another reason we must 
not equate the number of L2 misses for both loads and stores with physical 
DRAM reads.
          
12.2 L2 traffic bandwidth
The detailed L2 table provides the following approximate throughput values:
L2 traffic          Cold cache          Warm cache
L1/TEX loads        819.20 GB/s         1,506.57 GB/s
L1/TEX stores       819.20 GB/s         1,506.57 GB/s
L1/TEX total        1,638.40 GB/s       3,013.15 GB/s
GPU total           1,643.30 GB/s       3,020.72 GB/s

The total GPU row includes traffic beyond the principal matrix load/store rows.
The warm-cache GPU-total L2 throughput is approximately:
3.02 TB/s

This helps explain why a cache-resident transpose can achieve an effective 
bandwidth substantially greater than the external device-memory bandwidth.

It does not mean that the GDDR7 memory physically operates at 3.02 TB/s.
          
12.3 Why do different L2 tables report different hit rates?
The warm-cache report contains:
Location in Nsight Compute                Hit rate
Memory Workload Analysis summary          99.91%
L2 table — L1/TEX loads                   99.99%
L2 table — L1/TEX stores                  100%
L2 table — L1/TEX total                   99.99%
L2 table — GPU Total                      100.00%
L2 eviction policies — GPU Total Normal   98.26%

These are related measurements, but they do not necessarily count precisely 
the same events.

For example, a load-only hit rate and a GPU-wide hit rate have different request 
populations. An eviction-policy table describes accesses classified by policy. 
A summary metric can be collected or aggregated differently from detailed 
breakdown metrics.

Additionally, the profiler collects data across replay passes, and cache state is not fully controlled when 
cache flushing is disabled.

Some of the individual miss counters and total rows do not reconcile exactly. 
For instance, the warm L1/TEX total shows 80 sector misses to device memory, 
while the load and store rows show 28 and zero. The physical DRAM table 
separately reports eight read sectors.

These should not be forced into an exact accounting identity without checking the
underlying raw metric definitions and collection passes.

The robust conclusion is that warm-cache L2 reuse is extremely high, not that 
every L2 counter proves precisely the same hit rate.
          
12.4 L2 cache eviction policies
The screenshots show the following principal policy classifications.
Policy              Conceptual purpose
Evict First         Lower retention priority; suitable for streaming data
Evict Normal        Ordinary cache retention behavior
Evict Last          Higher retention priority
Normal Demote       A policy related to lowering retention priority under the 
                    specified access behavior

The warm-cache table shows that the matrix load and store traffic predominantly 
uses the Normal category.

We are not explicitly implementing special L2 persistence management in this 
kernel.
Also, the reported maximum persisting L2 cache size of 40 MiB should not be 
confused with the total L2 capacity of 64 MiB. A persisting-cache reservation 
is a separately configurable facility; ordinary caching can use the broader 
L2 capacity.
          
12.5 L2 compression
Both reports display an L2 compression ratio of zero.
For the analysis, this means that the profiler is not reporting a useful 
active compression ratio for the measured traffic.

It is not mathematically appropriate to interpret that zero as indicating that 
the GPU compressed the matrix to zero bytes.

The device attribute indicating support for generic compression is a capability, 
not evidence that compression was used in this kernel.
          
12.6 Other memory paths
The screenshots also contain several memory paths reporting zero activity.
Memory path                 Interpretation for this kernel
Local memory                No measured local loads or stores
Texture memory              Not explicitly used
Surface memory              Not explicitly used
TMA                         No TMA transfers
Distributed shared memory   No inter-block DSMEM accesses
Global atomics              No atomic operations
Peer memory                 No peer-GPU memory traffic
System memory               No matrix-payload traffic through that path in 
                            the memory chart
Global-to-shared 
asynchronous load/store	Not used

The absence of local-memory activity is consistent with the zero register-spill 
results you previously obtained from the compiler.

CUDA local memory is not the same as the SM's register file or 
shared memory. It is a per-thread address space that can generate traffic 
through the global memory hierarchy.
          
12.7 Constant cache activity — ICC, DCC, IDC and GCC
The lower portion of the Memory Chart reports additional cache activity.
Cache     Cold hit rate     Warm hit rate
ICC       33.29%            0.00%
DCC       96.02%            96.14%
IDC       98.92%            98.38%
GCC       86.45%            79.31%

These are associated with instruction/constant-data access infrastructure rather 
than the primary L1/TEX matrix-data hit rate.

CUDA kernel parameters, constants and address-related values can generate additional 
traffic independently of the input and output matrix elements.

For this project, these metrics are secondary. They are useful context for 
explaining why some GPU-total traffic counts exceed the logical matrix traffic 
counts, but the screenshots do not establish an exact contribution from each 
cache to execution time.

13. Effective memory bandwidth
13.1 Definition
Effective bandwidth measures the useful logical memory work performed by the 
kernel divided by its execution duration.
BW_effective=
(B_read+B_written) / t

For a matrix transpose:
BW_effective =
(2 x W x H x sizeof(float)) / t

For the matrix:
B_total = 33,554,432  bytes


13.2 Cold-cache effective bandwidth
BW_cold}}=
33,554,432 / 20.48 x 10^-6

BW_cold = 1,638.4 GB/s

13.3 Warm-cache effective bandwidth
BW_warm =
33,554,432 / 11.14 x 10^-6

BW_warm approximately 3,012.1 GB/s

These calculations use the displayed rounded kernel durations. The small difference between the warm result 
and the detailed L2 table's 3,013.15 GB/s is consistent with the profiler using a more precise duration 
internally.
          
13.4 The difference between three bandwidth metrics
Effective application bandwidth: (All bandwidth values expressed in decimal GB/s.)
cold cache ------------------------- 1,638.4
warm cache -------------------------------------------------3,012.1
L2 GPU-total bandwidth:
cold cache ------------------------- 1,643.3
warm cache -------------------------------------------------3,020.72
Physical DRAM bandwidth:
cold cache ----------------- 820.36
warm cache -                 0.345
Bandwidth category          What it measures
Effective bandwidth         Useful application bytes divided by duration
L2 bandwidth                Traffic serviced or transferred through the L2 subsystem
DRAM bandwidth              Actual physical off-chip device-memory traffic
Effective bandwidth measures how quickly a CUDA kernel completes its useful data movement.
L2 bandwidth measures the rate of data transfer associated with the L2 cache.
DRAM bandwidth measures the rate of data transfer between L2 and physical device memory.
          
These metrics must not be confused.
          
13.5 Why can effective bandwidth exceed theoretical DRAM bandwidth even in the cold-cache configuration?
Because the cold-cache run reads approximately 16 MiB from DRAM, but it does not physically write another full 
16 MiB to DRAM during the profiled interval.

Its logical memory workload is approximately 32 MiB, while measured DRAM traffic is approximately 16.02 MiB.

Consequently, the effective bandwidth is approximately twice the measured DRAM bandwidth.

This is not a violation of the hardware bandwidth limit.

It is a consequence of measuring useful logical work rather than only physical DRAM transfers.
          
13.6 Comparison with the application-level benchmark
Your earlier CUDA-event benchmark for this matrix size reported approximately:
Duration:            8.84659 µs
Effective bandwidth: 3,792.92 GB/s

That is another distinct measurement, collected outside this particular Nsight Compute report.
Measurement method              Duration      Effective bandwidth
Nsight Compute, cold cache      20.48 µs      1,638.4 GB/s
Nsight Compute, warm cache      11.14 µs      3,012.1 GB/s
Earlier CUDA-event benchmark    8.85 µs       3,792.9 GB/s

The CUDA-event result should not be expected to match the single profiled-kernel duration exactly. 
Cache history, replay behavior, clock settings, measurement boundaries and benchmark averaging may differ.

Record both kinds of measurements, but keep them clearly labeled.

Effective bandwidth is not a direct measurement of physical DRAM bandwidth.

14. Launch Statistics
Launch Statistics describes the configuration and resources required to execute the kernel.
14.1 Measured launch statistics
These values are unchanged between cold-cache and warm-cache profiling.
Metric                                Value
Grid size                             4,096 blocks
Block size                            256 threads
Total threads                         1,048,576
Registers per thread                  30
Static shared memory per block        4,224 bytes
Dynamic shared memory per block       0 bytes
Driver shared memory per block        1,024 bytes
Shared memory configuration size      65,536 bytes
Stack size                            1,024 bytes
Number of SMs                         84
Number of TPCs                        42 (TPC: Texture Processing Cluster)
Waves per SM                          8.13
Cluster size                          0
Preferred cluster size                0
Function cache configuration          CachePreferNone
Cluster scheduling policy             PolicySpread
Uses Green Context	0
WorkID requests	0

14.2 Static versus dynamic shared memory
Static shared memory is declared with a compile-time size:
__shared__ float tile[32][33];


Dynamic shared memory is typically declared using:
extern __shared__ float tile[];


and allocated at launch:
kernel<<<grid, block, shared_memory_bytes>>>();


The kernel uses static shared memory exclusively.

The driver additionally reserves 1,024 bytes per block.

The nominal combined shared-memory requirement is:
4,224+1,024=5,248 bytes per block

Actual hardware resource accounting can include allocation granularity.
          
14.3 Shared memory configuration size
Your report displays:
Shared Memory Configuration Size = 65.54 KB

That corresponds to:
65,536 bytes = 64 KiB

This is not the maximum shared-memory capacity of the RTX 5080.

Your GPU supports up to 100 KiB of shared memory per SM. The configured capacity for this kernel is 64 KiB.

On Blackwell compute capability 12.0, supported shared-memory configurations include 0, 8, 16, 32, 64 and 100 KiB. 
CUDA Programming Guide

The configured carveout and maximum hardware capacity are two different concepts.
          
14.4 What is CachePreferNone?
Function Cache Configuration = CachePreferNone

It indicates that the function has not requested a particular L1/shared-memory cache preference through 
the corresponding CUDA function cache configuration mechanism.

It does not mean:
Caching disabled

Nor is it equivalent to:
--cache-control none

These are two completely different settings.
          
14.5 Stack size
The reported stack size is a stack-related runtime configuration, not proof that each thread actually uses 
1,024 bytes of local memory during execution.

The local-load and local-store counters are zero.
          
14.6 Clusters, Green Context and WorkID
A thread block cluster enables a group of blocks to be scheduled cooperatively with access to cluster-level 
functionality such as distributed shared memory.

Your GPU reports cluster support, but this particular kernel does not use a cluster launch.

This explains:
Cluster Size = 0
Preferred Cluster Size = 0
DSMEM activity = 0

The blank Impact of Varying Cluster Size chart should be treated as not applicable to this ordinary launch, 
not as proof that the GPU does not support clusters.

Green Contexts are mechanisms for managing and partitioning GPU execution resources. Your kernel does not 
use one.

The WorkID counters are also zero; there is no measured activity in the WorkID-specific mechanism represented 
by that table.

For this implementation, there is no need to optimize these features.
          
15. Occupancy analysis
Occupancy is one of the most frequently misunderstood CUDA performance concepts.
15.1 Definition of occupancy
Occupancy represents the number of resident active warps relative to the hardware's maximum supported 
resident warp count.
Occupancy=
((Active warps per SM) / (Maximum warps per SM)) x 100
          
We must distinguish theoretical occupancy from achieved occupancy.
Occupancy type                Definition
Theoretical occupancy         Maximum possible occupancy given the launch configuration and resource requirements
Achieved occupancy            Average measured occupancy during execution

15.2 Occupancy resource limitations
          
The cold-cache Occupancy screenshot shows:
Resource limitation	Maximum blocks per SM
SM block limit	24
Register limit	8
Shared-memory limit	12
Warp limit	6
Barrier limit	24

The number of resident blocks is limited by the smallest of these values:
B_resident = min(24,8,12,6,24)
B_resident = 6

15.3 Why is the warp limit six blocks?
Each block contains:
256 threads per block / 32 threads per warp = 8 warps

Your RTX 5080 supports 48 resident warps per SM.
48 / 8 =6 blocks per SM

Therefore:
6 x 8=48 resident warps

(48 / 48) x 100 = 100%
One SM at theoretical maximum occupancy:
Block 0     Block 1      Block 2
8 warps     8 warps      8 warps       
Block 3     Block 4      Block 5
8 warps     8 warps      8 warps
          
6 blocks
48 warps
1,536 Threads
This confirms that the current block configuration is capable of achieving full theoretical occupancy.
15.4 Register usage
The kernel uses 30 registers per thread. 30 registers per thread because the CUDA compiler determined that 
this number of registers was appropriate for the compiled kernel. This number was determined during 
compilation by ptxas.
The compiler may need registers to hold:
Value               Purpose
threadIdx.x         Thread's horizontal position
threadIdx.y         Thread's vertical position
blockIdx.x          Block's horizontal position
blockIdx.y          Block's vertical position
x                   Global column index
y                   Global row index

The nominal register requirement per block is:
30 registers x 256 thread per block = 7,680 registers

For six blocks:
7,680 x 6 = 46,080

The SM has 65,536 registers.

Hardware allocation granularity must be considered for exact residency calculations. Nevertheless, the profiler 
confirms that registers do not prevent six blocks from being resident.

The register-count occupancy graph demonstrates that the current value of 30 registers is comfortably within 
the range that supports full theoretical occupancy.

Approximate plateaus from the graph are:
Registers per thread                    Theoretical occupancy
Up to 40                                100%
41–48                                   83.33%
49–64                                   66.67%
65–80                                   50%
81–128                                  33.33%
Above 128, within supported limits	16.67%

These plateaus apply to the modeled configuration in the screenshot, not to every possible kernel.
Should we reduce the register count below 30?
Not simply to increase occupancy.

The theoretical occupancy is already 100%.

Reducing register usage further could increase instruction overhead or introduce register spilling without 
increasing maximum residency.
          
15.5 Achieved occupancy
Metric                            Cold      Warm
Theoretical occupancy             100%      100%
Achieved occupancy                91.43%    83.81%
Achieved active warps per SM      43.89     Approximately 40.23
Active warps per scheduler        10.92     10.04

Cold-cache achieved occupancy             Warm-cache achieved occupancy
91.43%                                    83.81%

Theoretical occupancy is 100% in both cases.
The warm-cache kernel is faster even though its achieved occupancy is lower. Why?
Because occupancy measures resident warps, not useful instructions executed per cycle.
A cold-cache warp may remain resident for a long time while waiting for memory.
A warm-cache warp can receive its data sooner, execute its remaining instructions and finish.
The warm-cache kernel has fewer resident warps on average, but significantly more ready warps and 
higher instruction throughput.

This demonstrates that maximizing occupancy is not the same thing as maximizing performance.
          
15.6 Waves per SM
The report shows:
Waves Per SM = 8.13

The number of concurrently resident blocks across the GPU is theoretically:
84 x 6=504

The grid contains 4,096 blocks.
Waves = 4,096 / 504 = 8.12698

Thus:
8.13 waves

Eight full theoretical waves contain:
504 8=4,032 blocks

The remaining number of blocks is:
4,096-4,032=64
          
Wave 1 ------------------------------------- 504
Wave 2 ------------------------------------- 504
Wave 3 ------------------------------------- 504
Wave 4 ------------------------------------- 504
Wave 5 ------------------------------------- 504
Wave 6 ------------------------------------- 504
Wave 7 ------------------------------------- 504
Wave 8 ------------------------------------- 504
Wave 9 ---                                   64
          
Conceptual waves of resident blocks. Actual block scheduling is continuous and does not necessarily occur in 
synchronized groups.
The final partial wave can contribute to reduced hardware utilization near the end of execution, sometimes 
called a tail effect.

This is one possible contributor to achieved occupancy being below the theoretical maximum. The screenshots 
do not establish how much of the occupancy difference is caused specifically by the tail effect.
          
When are fewer waves beneficial?
Reason for fewer waves                            Interpretation
Increased resident block capacity                 Potentially beneficial
Elimination of unnecessary computational work     Beneficial
Smaller input problem                             Not necessarily an optimization
Insufficient thread blocks                        Potential GPU underutilization
Improved workload decomposition                   Potentially beneficial
          
15.7 Impact of varying block size
The block-size graph models how changing the number of threads per block affects theoretical occupancy 
while holding the other modeled resource requirements appropriately fixed.

Some illustrative values are:
Threads per block        Theoretical occupancy
32                       25%
64                       50%
96                       75%
128                      100%
192                      100%
256                      100%
384                      100%
512                      100%
768                      100%
1,024                   66.67%

For example, a 1,024-thread block contains 32 warps. Only one such block can fit within the SM's 48-warp 
capacity.
(32 / 48) x 100 = 66.67%

The actual performance of a modified transpose kernel cannot be predicted using occupancy alone.
Changing BLOCK_ROWS also changes work per thread, indexing instructions and potentially register usage.
          
15.8 Impact of varying shared memory
The current shared-memory requirement lies within the 100% occupancy plateau.

As shared memory per block increases, fewer blocks can remain resident concurrently.

When studying future asynchronous or multistage kernels, we should pay close attention to this graph 
because allocating additional pipeline buffers can reduce occupancy.

The current 4,224-byte padded tile is relatively inexpensive.
          
15.9 Impact of varying block barriers
The compiled kernel uses one block barrier resource.

The occupancy graph indicates that up to four modeled barrier resources per block can be accommodated without 
reducing theoretical occupancy for this configuration.

The graph then drops in steps as barrier-resource consumption increases.

An important distinction:

The number of hardware barrier resources required by a kernel is not necessarily the number of times 
__syncthreads() executes dynamically.

A synchronization instruction may reuse a barrier resource.

The occupancy graph describes resource residency; the Warp State Statistics section describes cycles 
spent waiting at synchronization.

These are separate concepts.

16. Compute Workload Analysis
          
16.1 Instructions per cycle (IPC)
IPC measures the number of instructions executed per clock cycle.
Executed instructions / Clock cycles

The screenshots report:
Metric                    Cold cache       Warm cache
Executed IPC Elapsed      0.69             1.28
Executed IPC Active       0.75             1.51
Issued IPC Active         0.75             1.51
SM Busy                   18.80%           37.82%
Issue Slots Busy          18.80%           37.79%

Nearly all these metrics have doubled under warm-cache conditions.
This is consistent with the earlier observations that L2 cache reuse reduces DRAM traffic and potentially 
allows warps to execute instructions at a higher rate.

All five instruction execution and scheduling metrics increased under warm-cache conditions. Executed IPC Active 
increased from 0.75 to 1.51, while SM Busy and Issue Slots Busy approximately doubled.

Combining Executed IPC Active with Average SM Active Cycles produces nearly identical estimated instruction 
counts for the two cache configurations. These results suggest that the warm-cache configuration performs 
approximately the same instruction workload in substantially fewer active cycles.

This behavior is consistent with effective L2 cache reuse, potentially reduced memory dependency latency, 
and improved warp scheduling efficiency. Additional scheduler and warp stall measurements are required to 
confirm the precise mechanism.

Key concepts:
Metric                        Fundamental question
Executed IPC Elapsed          How many instructions execute per elapsed cycle?
Executed IPC Active           How many instructions execute per active cycle?
Issued IPC Active             How many instructions are issued per active cycle?
SM Busy                       How much normalized SM processing throughput is achieved?
Issue Slots Busy              How frequently are instruction issue opportunities utilized?
          
16.2 Executed IPC Elapsed
This metric uses elapsed SM cycles, including cycles when the SM is not active.

Using the workload distribution counters:
IPC_cold,elapsed =
2,719,744 / 3,924,984  approximately 0.693

IPC_warm,elapsed =
2,719,744 / 2,118,264 approximately 1.284

These match the displayed values.
          
16.3 Executed IPC Active
This uses active SM cycles rather than total elapsed SM cycles.

For cold cache:
IPC_cold,active=
2,719,744 / 3,617,602 approximtely 0.752

For warm cache:
IPC_warm,active =
2,719,744 / 1,799,137 approximately 1.512

The warm-cache IPC is approximately twice the cold-cache IPC.
          
16.4 Maximum IPC
The device attributes report:
max_ipc_per_multiprocessor = 4
max_ipc_per_scheduler      = 1

An SM contains four warp schedulers, each capable of issuing one instruction per cycle according to the reported model.

For the warm-cache report:
(1.51 / 4) x 100 approximately 37.75%

This closely matches the measured active issue-slot utilization.

Minor differences are expected because SM and SMSP active-cycle definitions and aggregation can differ.
          
16.5 Active-cycle versus elapsed-cycle utilization

                         80 active cycles
        ┌─────────────────────────────────────────────────────────────┐
┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐ ┌─┐
│ │ │ │ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │=│ │ │ │ │
└─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘ └─┘
└──────────────────────────────────────────────────────────────────────────────┘
                        100 elapsed cycles

This explains why some sections display apparently different issue utilization percentages.

For example:
Metric                    Cold         Warm
SOL Issue Active          17.32%       32.10%    SOL: speed of light
Scheduler Issue Active    8.74%        37.76%

The SOL values are normalized using an elapsed-cycle basis, while the Scheduler Statistics KPI uses active cycles.

One percentage includes inactive time in its denominator. The other focuses on periods when the relevant 
scheduling resources are active.

Always examine a metric's normalization basis before comparing two percentages.

Key concepts:
Characteristic                         Elapsed-cycle basis            Active-cycle basis
Includes inactive cycles               Yes                            No
Includes active but stalled cycles     Yes                            Yes
Includes instruction issue cycles      Yes                            Yes
Primary purpose                        Overall hardware utilization   Efficiency while hardware is active

Scheduler Statistics KPIs use active-cycle normalization to evaluate warp scheduling efficiency while warps 
are resident in the relevant hardware unit. Inactive cycles are excluded, but active cycles during which 
warps are stalled are included.
          
17. Scheduler Statistics
Metric                            What to investigate
Active Warps per Scheduler        Number of resident warps
Eligible Warps per Scheduler      Warps ready to issue instructions
Issued Warps per Scheduler        Warps actually selected to issue
No Eligible                       Issue opportunities without eligible warps
Long Scoreboard                   Waiting on L1/TEX-related data dependencies
Short Scoreboard                  Waiting on MIO-related dependencies, including shared memory
Kernel Duration                   Actual performance improvement
          
17.1 Active, eligible and issued warps
These terms represent different stages of warp readiness.

┌───────────────────────────────────────────────────────────┐
│                 12 theoretical warp slots                 │
│                                                           │
│    [=] [=] [=] [=] [=] [=] [=] [=] [=] [=] [□] [□]        │
│    └────────────── 10 occupied ──────────┘ └2 empty┘      │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
     ┌─────────────────────────────────────────────────┐
     │            10 active / resident warps           │
     │                                                 │
     │     [=] [=]  [·] [·] [·] [·] [·] [·] [·] [·]    │
     │     └2 ready┘ └────────── 8 stalled ──────────┘ │
     └────────────────────────┬────────────────────────┘
                              │
                              ▼
               ┌─────────────────────────────┐
               │      [=] [=]  2 eligible    │
               └──────────────┬──────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │    1 warp selected    │
                  └───────────────────────┘
Illustrative scheduler state during a single cycle, not an individual measured cycle from your report.

Theoretical warps: Maximum number that can reside under the launch configuration.

Active warps: Warps that are currently resident and have not completed execution. An active warp may be stalled.

Eligible warps: Active warps whose next instruction is ready to issue.

Issued warp: The warp selected by the scheduler for instruction issue during that cycle.
          
17.2 Measured scheduler results
Metric                              Cold cache     Warm cache
Maximum warps per scheduler         12             12
Theoretical warps per scheduler     12             12
Active warps per scheduler          10.92          10.04
Eligible warps per scheduler        0.30           0.98
Issued warp per scheduler           0.19           0.38
No eligible warp                    81.26%         62.24%
One or more eligible warps          18.74%         37.76%
Issue Active KPI                    0.187383       0.377636

Theoretical warps per scheduler:
cold cache: -------------------------------------- 12.00
warm cache: -------------------------------------- 12.00
Active warps per scheduler:
cold cache: 10.92
warm cache:  10.04
Eligible warps per scheduler:
cold cache: 0.30
warm cache: 0.98
Issued warps per scheduler:
cold cache: 0.19
warm cache: 0.38
          
17.3 Why are active warps not necessarily eligible warps?
Consider the following simplified sequence:
float value = input[index];
tile[local_index] = value;


The corresponding conceptual SASS sequence is:
LDG R10, [R20]
STS [R30], R10

The STS instruction needs the value in register R10.

If the global load has not completed, the dependent store cannot execute.

The warp remains active, but it is not eligible to issue its next dependent instruction.

The scheduler can select a different eligible warp instead. However, if all the other warps are also waiting 
for their memory operations, the scheduler has nothing ready to issue.

That is the situation responsible for the low eligible-warp counts.
          
17.4 What is latency hiding?
GPUs hide instruction and memory latency by issuing instructions from other ready warps while a stalled warp waits.

Insufficient latency hiding

┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
│ W │ – │ – │ – │ – │ W │ – │ – │ – │ – │ W │ – │ – │ – │ – │ W │
└───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
Scheduler repeatedly waits for an eligible warp.


Improved latency hiding

┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
│ A │ B │ C │ D │ A │ B │ C │ D │ A │ B │ C │ D │ A │ B │ C │ D │
└───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
Other ready warps occupy the issue slots.

────────────────────────────────────────────────────────────────►
Illustrative instruction-issue timelines, not measured traces.


High occupancy provides more potential opportunities for latency hiding. It does not guarantee successful 
latency hiding, because the resident warps must also have independent instructions ready to execute.
          
17.5 Cold-cache issue utilization
The cold-cache KPI(Key performance instruction) is:
smsp__issue_active.avg.per_cycle_active = 0.187383

The average interval between issue-active cycles for one scheduler is approximately:
1 / 0.187383 = 5.34 cycles

This matches the profiler's explanation that a scheduler issues approximately once every 5.3 cycles.
          
17.6 Warm-cache issue utilization
smsp__issue_active.avg.per_cycle_active = 0.377636

1 / 0.377636 = 2.65 cycles

This matches the profiler's reported value of approximately 2.6 cycles.
          
17.7 Why does an average of 0.98 eligible warps not imply 98% issue utilization?
The average eligible warp count is not the same as the percentage of cycles with at least one eligible warp.

Imagine four cycles:
Cycle	Eligible warps
1	0
2	0
3	0
4	4

The average eligible warp count is:
0+0+0+4 / 4 = 1

However, the scheduler only has an eligible warp during one out of four cycles.

The possible issue utilization is therefore 25%, not 100%.

The warm-cache report has 0.98 eligible warps per scheduler on average, but only 37.76% of measured active 
cycles have one or more eligible warps.
          
17.8 Comparison of latency hiding
Percentage of active scheduler cycles with an eligible warp:
cold cache: 
====18.74%====------------------81.26%-----------------------------
Warm cache: 
=====37.76%=============-------62.24%------------------------------
= Eligible warp available
- No eligible warp

The warm-cache eligible-warp count increases by approximately:
0.98 / 0.30 = 3.27 times

Issue utilization improves by:
0.377636 / 0.187383 approximately 2.015 times

The warm-cache condition improves warp readiness and instruction issue without increasing occupancy.

That is the main lesson from Scheduler Statistics.

18. Warp State Statistics
Scheduler Statistics tells us that warps are frequently not eligible to issue instructions.

18.1 Measured warp state results
Metric                                           Cold cache     Warm cache
Warp cycles per issued instruction               58.27          26.59
Warp cycles per executed instruction             58.27          26.59
Average active threads per warp                  32             32
Average not-predicated-off threads per warp      31.61          31.61
Long Scoreboard cycles                           44.4918        10.224
Long Scoreboard proportion                       76.4%          38.4%

Average Not-Predicated-Off Threads per Warp measures the average number of threads within an executed warp 
instruction whose execution is enabled by the instruction's predicate.

Both cache configurations achieved an average of 31.61 not-predicated-off threads per warp instruction, 
corresponding to approximately 98.78% of the maximum warp width. This indicates high instruction-level 
thread participation. The identical values are consistent with both configurations executing the same 
kernel and control-flow conditions. Further instruction-level analysis would be required to identify 
the precise reason for the small deviation from 32.
          

18.2 What are warp cycles per issued instruction?
This metric measures the average interval, expressed in warp cycles, associated with issuing consecutive 
instructions.

For the cold-cache report:
Warp Cycles Per Issued Instruction = 58.27
This does not mean that an entire SM issues only one instruction every 58.27 cycles.
Multiple resident warps can issue instructions during this interval.

An approximate relationship is:
Warp cycles per instruction approximately
Active warps per scheduler
Issue rate per scheduler

For cold cache:
10.92 / 0.187383 approximately 58.28

For warm cache:
10.04 / 0.377636 approximately 26.59

These values closely match your measured Warp State Statistics.

This relationship connects occupancy, scheduler throughput and warp stalls.
          
18.3 What is a scoreboard?
A scoreboard is a hardware mechanism that tracks instruction dependencies and the availability of 
required operands or operation results.

Consider:
LDG R10, [R20]
IADD3 R12, R13, R14, RZ
STS [R30], R10


The LDG instruction produces the value in R10.

The integer addition does not use R10, so it may proceed before the load has completed, provided other 
execution requirements are satisfied.

The shared-memory store requires R10.
If the value is not yet available, the dependent instruction must wait.
Conceptually, the scoreboard tracks that dependency.
          
18.4 Long Scoreboard Stall
Long Scoreboard is associated with dependencies on operations serviced through the L1TEX memory subsystem,
including ordinary global and local memory operations.

For the transpose, global loads followed by dependent shared-memory stores are a strong candidate for the 
dominant dependency chain.

However, to establish the exact producing and consuming SASS instructions, you would need to inspect the Source view and the relevant stall-sampling locations.
Measured comparison:
Long Scoreboard warp cycles per issued instruction:
Cold cache ------------------------------------------------- 44.49
Warm cache -----------------                                 10.22
77.02% reduction
Reduction in normalized Long Scoreboard warp-stall cycles.
Cold-cache stall contribution:
44.4918 / 58.27 x 100 approximately 76.35%

Warm-cache stall contribution:
10.224 / 26.59 x 100 approximately 38.45%

The warm-cache execution significantly reduces the time warps spend waiting on long-latency memory 
dependencies.
          
Does 44.49 cycles represent global-memory access latency?
No.

This is an important distinction.
The metric is an average number of cycles spent in the Long Scoreboard state per issued warp instruction 
across the measured workload.

It is not a direct measurement of the latency of a single DRAM load.

Similarly, the warm-cache value of 10.224 cycles does not mean that an L2 cache access has a physical latency of 
exactly 10.224 cycles.

Measuring individual cache-access latency would require a different microbenchmark or carefully designed 
dependency experiment.
          
18.5 Comparison of major warp stall reasons
The Long Scoreboard values are available numerically in the warnings. Other values below are approximate 
readings from the bar charts.
Long Scoreboard:
cold cache: 44.49
warm cache: 10.22
Barrier:
cold cache: 5.70
warm cache: 2.60
Short scoreboard:
cold cache: 2.05
warm cache: 2.77
wait:
cold cache: 1.85
warm cache: 1.91
MIO Throttle:
cold cache: 0.90
warm cache: 4.40
Not Selected:
cold cache: 0.47
warm cache: 1.54
Drain:
cold cache: 0.40
warm cache: 0.84
Warp stall cycles per issued instruction. Except Long Scoreboard, values are estimated visually from screenshots.
          
18.6 Explanation of every displayed warp state
Warp state              Meaning
Long Scoreboard         Waiting for a dependency associated with an L1TEX operation
Short Scoreboard        Waiting for a shorter-latency dependency, commonly associated with MIO operations
Barrier                 Waiting for required warps to arrive at a synchronization barrier
Wait                    Waiting on a fixed-latency execution dependency
MIO Throttle            Waiting for space in the MIO instruction queue
LG Throttle             Waiting for space in the local/global memory instruction queue
Math Pipe Throttle      Waiting for availability of the required math execution pipeline
Not Selected            Warp is eligible, but another eligible warp is chosen
Selected                Warp selected for instruction issue
Drain                   Waiting for outstanding memory operations or related completion requirements 
                        before termination
No Instruction          Waiting for instruction fetch or instruction availability
Dispatch Stall          Ready to progress but blocked by a dispatch-related restriction
Branch Resolving        Waiting for branch-target resolution
Membar                  Waiting for memory-barrier ordering requirements
Misc                    Miscellaneous hardware stall conditions
Sleeping                Warp suspended by a sleep-related operation

18.7 Barrier stalls
The kernel contains:
__syncthreads();

This ensures the shared-memory tile has been populated before threads begin reading elements in the transposed order.
Suppose seven warps in a block reach the synchronization point before the eighth warp.

Warp                 Barrier release
W0 *********================|-----------------
W1 ************=============|-----------------
W2***********===============|-----------------
W3************==============|-----------------
W4**********================|-----------------
W5*******===================|-----------------
W6**********================|-----------------
W7**************************|-----------------
             Time/Cycles -->
* Loading tile
= Barrier Wait
- Transpose and store
The earlier warps must wait until the remaining warp reaches the barrier.

In the cold-cache condition, variable memory-service latency can cause warps to reach this barrier at 
different times.

The warm-cache chart shows lower normalized barrier waiting, consistent with faster memory service and 
potentially more uniform progress.

Do not remove __syncthreads() simply because the profiler reports barrier stalls. It is necessary for 
correctness in this implementation.
          
18.8 Short Scoreboard stalls
Short Scoreboard stalls commonly involve shorter-latency dependencies on MIO operations, including shared-memory accesses.

Consider:
LDS R10, [R20]
STG [R30], R10

The global store depends on the shared-memory load completing.
That is an example of a dependency that may contribute to Short Scoreboard stalls.
The warm-cache Short Scoreboard contribution is slightly larger than the cold-cache value, measured per
issued instruction.

This is consistent with shared-memory instruction dependencies becoming relatively more visible when the 
dominant global-memory waiting is reduced.
          
18.9 MIO Throttle — particularly important in the warm-cache report
This is the second-largest stall category in the warm-cache warp-state chart.

Cold cache:
Approximately 0.9 cycles
Warm cache:
Approximately 4.4 cycles

MIO Throttle indicates that a warp must wait because the relevant MIO instruction queue cannot accept its 
next operation.

Think of this conceptual situation:

Scheduler    ------X  MIO queue
Next MIP op           =========       Execution
                      =========  ---> resources
                      =========
                      =========
Queue pressure prevents another instruction from entering.
When global-memory data arrives faster, warps can generate subsequent instructions more frequently. 
That can increase pressure on the MIO path.

This is another manifestation of a bottleneck shift.

The data supports the conclusion that MIO queue pressure increases in the warm-cache report. It does not, 
by itself, prove that shared-memory bank conflicts are responsible.
          
18.10 Stall Not Selected
This category is different from most of the others.
          
A warp in the Not Selected state is eligible to issue, but the scheduler chooses another eligible warp.

Consequently, a moderate increase in this category can be a positive indication that the scheduler has 
more ready work available.

The warm-cache report shows higher Not Selected stall cycles, alongside a higher eligible-warp count.

This is consistent with improved warp readiness.
          
18.11 Average active and predicated threads
Both reports show:
Average Active Threads Per Warp              = 32
Average Not Predicated Off Threads Per Warp  = 31.61

The first value indicates that, on average, all 32 lanes are active under the corresponding metric definition.
The second indicates that some executed instructions have lanes disabled by instruction predicates.

The approximate non-predicated fraction is:
(31.61 / 32) x 100=98.78%

CUDA compilers can implement conditional operations through predication rather than divergent control-flow branches.
Therefore, predication and branch divergence must be studied separately.

19. Instruction Statistics and SASS analysis
19.1 What is SASS?
CUDA C++ source code undergoes compilation into GPU machine instructions.

CUDA C++ source code
          |
          V
         PTX
Virtual instruction architecture
          |
          V
         SASS
Architecture-specific machine instructions
          |
          V
Blackwell SM 12.0 execution

PTX is an intermediate virtual instruction representation. SASS is the architecture-specific machine-instruction
representation examined by tools such as cuobjdump and nvdisasm.
          
19.2 Instruction Statistics measured results
Metric                                            Cold cache     Warm cache
Executed instructions                             2,719,744      2,719,744
Issued instructions                               2,719,744      2,719,744
Average executed instructions per scheduler       8,094.48       8,094.48
Average issued instructions per scheduler         8,094.48       8,094.48

The instruction counts refer to dynamic warp-level instruction executions, not the static number of 
instructions in the compiled kernel.
          
19.3 Derive executed instructions per warp
Your grid launches 32,768 warps.
(2,719,744 execute instructions / 32,768 warps) = 83 execute instructions per warp

That is an average of 83 executed warp instructions per launched warp.
          
19.4 Instructions per block
83 execute instructions per warp x 8 warp per block = 664 instructions per block

19.5 Instructions per scheduler
The GPU has:
84 SMs x 4 schedulers per SM =336 schedulers

Therefore:
(2,719,744 execute instructions / 336 warp schedulers) = 8,094.47619 Average instructions per scheduler

This exactly explains the reported average of 8,094.48.

Instructions for the entire grid:
For the 2048 × 2048 matrix:
Property                      Value
Grid dimensions               64 × 64
Thread blocks per grid        4,096
Threads per block             256
Warps per block               8
Instructions per warp         83
Instructions per block        664

Number of warp schedulers:
Hardware resource             Quantity
SMs per GPU                   84
Warp schedulers per SM        4
Total warp schedulers         336

Calculate instructions per scheduler:
The previous calculations for the 2048 × 2048 matrix transpose:
Property                             Value
Instructions per warp                83
Warps per block                      8
Instructions per block               664
Total blocks                         4,096
Total executed warp instructions     2,719,744
Total warp schedulers                336

Important distinction
Metric                                   Meaning
Instructions per warp                    83
Instructions per block                   664
Average instructions per scheduler       8,094.48
Average instructions per SM              32,377.90
Total GPU instructions                   2,719,744

          
These are useful cross-checks for validating the understanding of the instruction metrics.
Calculation summary:
Metric                                 Calculation          Result
Instructions per warp                  Given                83
Warps per block                        256 ÷ 32             8
Instructions per block                 83 × 8               664
Total instructions                     664 × 4,096          2,719,744
Total warp schedulers                  84 × 4               336
Average instructions per scheduler     2,719,744 ÷ 336      8,094.48
          
19.6 Executed instruction categories
Both reports show essentially the same instruction mix.
Approximate counts visually derived from the instruction category charts:
Integer
---------------------------------------------------------------------~1,507,000
Load/store
---------------------------------                                    ~820,000
Uniform datapath
---------                                                            ~164,000
Miscellaneous
---------                                                            ~164,000
Control
----                                                                 ~65,500 

The dominant instruction category is integer instructions, followed by load/store instructions.
Approximately 55% of the executed instructions are classified as integer instructions.
The mathematical transpose operation itself requires no floating-point arithmetic.
          
19.7 Why are there so many integer instructions?
The CUDA kernel must calculate:
- Thread and block coordinates.
- Global input and output indices.
- Shared-memory offsets.
- Bounds-check conditions.
- Loop-related and address-generation expressions.
All of this requires integer operations.

For example:
int x = blockIdx.x * TILE_DIM + threadIdx.x;
int y = blockIdx.y * TILE_DIM + threadIdx.y;

int index = (y + j) * width + x;

Although this source code is short, its GPU machine-code implementation may involve several instructions, 
predicate operations, address calculations and movement of kernel parameters.

The large integer instruction count is an opportunity for future investigation, but it is not yet proof that integer
throughput is the main runtime bottleneck.
          
19.8 Explanation of the SASS opcodes in the screenshots
Opcode    Meaning                                            Likely role in the transpose
IMAD      Integer multiply-add                               Indexing and address calculation
ISETP     Integer comparison and predicate setting           Matrix bounds checks
LDC       Load constant data                                 Kernel parameters and constants
IADD3     Three-input integer addition                       Index and offset arithmetic
STS       Store shared memory                                Populate shared-memory tile
STG       Store global memory                                Write transposed matrix
S2R       Move special-register value to regular register    Thread/block identifiers
LDS       Load shared memory                                 Retrieve transposed tile elements
LDG       Load global memory                                 Read input matrix
LDCU      Load constant into uniform register                Warp-uniform parameters
EXIT      Exit instruction                                   Control flow and termination
UMOV      Uniform register move                              Uniform values
ULEA      Uniform effective-address computation              Uniform indexing/address arithmetic
S2UR      Move special-register value to uniform register    Uniform special-register values
LEA       Effective-address calculation                      Address construction
BAR       Barrier instruction                                Block synchronization

The exact source-code mapping requires viewing the actual disassembly. The likely roles in this table are
interpretations based on the kernel structure.
IMAD
A conceptual integer multiply-add operation is:
result = a * b + c;
This is particularly useful for expressions such as:
row * width + col


ISETP
This opcode performs an integer comparison and sets predicate information.
It can be associated with conditions such as:
if (x < width)
or:
if (y + j < height)

Although the 2048 × 2048 matrix has no partial tiles, the compiler still generates 
runtime checking  instructions unless it can prove that the checks are unnecessary.

This explains why a dimension-aligned fast path might reduce integer and predicate instruction overhead.
LDC and LDCU
CUDA kernel parameters can be obtained through constant-memory-related mechanisms.

The compiler may use ordinary or uniform registers depending on whether the values vary across lanes.
Uniform datapath
Warp-uniform values are values shared by all relevant lanes in a warp.

For example, matrix width is normally the same for all threads participating in a launch, while threadIdx.x 
differs across the lanes of a row-oriented warp.

The uniform datapath can process certain shared values without duplicating all the corresponding work in 
lane-specific registers.
                
19.9 Deriving the major memory-instruction counts
For each warp:
Instruction    Expected dynamic executions
LDG            4
STS            4
LDS            4
STG            4
Total principal data-movement instructions   16

Across the grid:
32,768 x 16 = 524,288

This matches the sum of the four principal memory-instruction counts:
Instruction category      Count
Global loads              131,072
Shared stores             131,072
Shared loads              131,072
Global stores             131,072
Total                     524,288

The proportion of these principal data-movement instructions among all executed instructions is:
(524,288 / 2,719,744) x 100
approximately 19.28%

The remaining instructions include integer arithmetic, predicates, constants, synchronization, control 
flow and other operations.

It would be incorrect to characterize every remaining instruction as unnecessary overhead. Much of that work 
is required to implement the algorithm.
          
19.10 Why are instruction counts identical between cold and warm cache?
The GPU executes the same machine-code implementation with the same input dimensions and launch 
configuration.

A cache hit can make a load operation complete sooner without changing the global-load instruction itself.

Therefore:
Cold cache:
2,719,744 executed instructions

Warm cache:
2,719,744 executed instructions


But:
Cold cache:
46,802 elapsed cycles

Warm cache:
25,316 elapsed cycles

The instruction count does not explain the performance difference. Instruction readiness and memory-service 
behavior do.

This is a very important example of the distinction between instruction count and instruction execution time.

20. GPU and Memory Workload Distribution
This section reports how hardware activity is distributed among GPU units.
20.1 Measured average active cycles
Hardware unit    Cold cache        Warm cache
SM              43,066.69          21,418.30
SMSP            43,197.42          21,434.61
L1              43,066.69          21,418.30
L2              42,998.69          20,206.88
DRAM            262,516            60

Property                             SM   SMSP
Number on RTX 5080                   84   336
Warp schedulers per unit             4    1
Maximum resident warps per unit      48   12
Nsight Compute metric prefix        sm__  smsp__

          
What is SMSP?
SMSP refers to an SM subpartition.

Your GPU has four scheduler-associated subpartitions per SM, giving 336 across the GPU.
Many Nsight Compute counters use prefixes such as:
sm__
smsp__
l1tex__
lts__
dram__

These identify the hardware unit or counter domain associated with the metric.
Metric prefix	Hardware domain
sm__	Streaming multiprocessor
smsp__	SM subpartition
l1tex__	L1/TEX subsystem
lts__	L2 cache slice subsystem
dram__	Device-memory subsystem

          
20.2 SM active-cycle distribution
Configuration    Minimum     Maximum    Average
Cold             41,885      43,567     43,066.69
Warm             20,383      22,211     21,418.30

A simple way to examine the spread is:
Spread = (Max-Min / Average) x 100

Cold:
((43,567-41,885) / 43,066.69) x 100
approximately 3.91%

Warm:
((22,211-20,383) / 21,418.30) x 100
approximately 8.53%

There is a somewhat larger relative spread in active SM cycles for the warm-cache run.

However, the shorter runtime changes the denominator, so the larger percentage should not automatically 
be interpreted as a serious load-balancing problem.
          
20.3 Why are DRAM cycles greater than SM cycles?
In the cold-cache report:
Average SM Active Cycles   = 43,066.69
Average DRAM Active Cycles = 262,516

These are different hardware clock domains.

The report gives approximately:
SM frequency:   2.28 GHz
DRAM frequency: 14.74 GHz

Therefore, one DRAM-domain cycle is not equivalent in duration to one SM-domain cycle.

We cannot compare their raw cycle counts as if they share one common clock.
          
20.4 Why does the warm DRAM report contain only 60 active cycles?
This indicates very little physical DRAM activity during the warm-cache profiling interval.

It is consistent with the 3,840 total DRAM bytes reported by the Device Memory table.

The combination of:
L2 hit rate:      99.91%
DRAM throughput:  0.04%
DRAM bytes:       3,840

provides much stronger evidence of cache residency than any one metric considered independently.

21. Source Counters and branch analysis
21.1 Branch-related results
Both reports contain:
Metric                                        Value
Branch instructions                           65,536
Displayed branch instructions ratio           0.02%
Displayed branch efficiency                   0%
Average divergent branches                    0
Average active threads per warp               32
Average not-predicated-off threads per warp   31.61 
(Predicated off (disabled / skipped), Not predicated off (enabled / active):)

There are inconsistencies or ambiguous definitions in these branch-related fields that deserve caution.

For example:
(65,536 / 2,719,744) x 100
approximately 2.41%

This differs from the displayed Branch Instructions Ratio of 0.02%.

The displayed 0.02 may reflect a ratio or a differently defined metric, but the screenshots are insufficient 
to determine the reason conclusively.

Similarly, the displayed 0% branch efficiency should not be interpreted as proof that every branch diverges,
particularly when the reported divergent-branch value is zero.

The stronger evidence for this aligned case is that average active lanes are 32 and the average non-predicated 
count is 31.61.

To investigate the anomalous branch metrics, examine the raw metric descriptions and the SASS control-flow 
instructions rather than silently replacing the profiler values.
          
21.2 Warp Stall Sampling
The Source Counters section uses periodic sampling to associate warp states with source-code or
machine-instruction locations.

The results are:
Ranked location  Cold samples  Cold share   Warm samples  Warm share
1                1,081         61%          226           25%
2                230           13%          140           16%
3                140            8%          53             6%
4                102            6%          51             6%
5                33             2%          47             5%

These are rankings within each report; the truncated source-location labels do not establish that the
ranked locations correspond to the same instructions in both configurations.
Share of samples attributed to the highest-ranked source location:
Cold -------------------------------------                        61%
Warm -------------                                                25%

In cold cache, a single location accounts for a large portion of the sampled activity.

In warm cache, the samples are more distributed.

Because the kernel durations differ substantially and sampling is statistical, raw sample counts are not 
directly comparable as exact stall-cycle counts.
          
21.3 Most Instructions Executed
The top displayed source instruction locations each report:
32,768 executions

This equals the total number of launched warps.

It is consistent with a particular static SASS instruction executing once per launched 
          
21.4 What should we investigate in the Source view?
The earlier decision to compile with:
--generate-line-info
is useful because Nsight Compute can associate machine instructions with CUDA C++ source lines without 
requiring an unoptimized -G build.

For a deeper analysis, open the Source tab, display the CUDA C++ and SASS views together, and navigate to 
the highest-ranked stall location.

The should identify the instruction that is waiting and trace backward to the instruction producing the 
operand it needs.

For example, the consuming instruction might be:
STS [R30], R10

while the producer is:
LDG R10, [R20]

The consuming instruction may receive the stall attribution even though the underlying waiting is caused by 
the producer's outstanding memory operation.

This producer-consumer relationship is a fundamental skill in SASS-level performance analysis.

The current screenshots provide enough evidence to identify the general performance problem, but not the 
exact SASS address or source line responsible for the largest stall concentration.

22. Nsight Compute profiling warnings and recommendations
The profiler generated several optimization recommendations in your screenshots.

It is important to understand that an optimization warning is a diagnostic hypothesis, not necessarily 
a defect in the program.

Some warnings are highly relevant to your kernel. Others describe hardware that your algorithm does not need to use.
          
22.1 Summary of profiler recommendations
Recommendation                                       Cold cache     Warm cache
High Throughput                                      DRAM           L2
Low Compute Utilization — estimated local speedup    94.79%         89.53%
Issue Slot Utilization — estimated local speedup     13.06%         15.36%
Long Scoreboard — estimated speedup                  13.06%         15.36%
Achieved Occupancy — estimated speedup               Not shown      15.36%
Overall estimated speedup in Summary                 13.06%         15.36%
Estimated runtime improvement                        2.67 µs        1.71 µs

The profiler estimated potential runtime improvements of 2.67 µs and 1.71 µs under 
cold-cache and warm-cache conditions, respectively. The larger absolute improvement 
under cold-cache conditions may be attributable to its longer execution duration and 
different performance limitations. These estimates represent potential optimization
opportunities rather than measured improvements. The corresponding prioritized rules 
and relative speedup percentages should be examined before drawing further conclusions.

Key concepts:
Metric                  Meaning
Duration                Actual measured kernel execution time
Estimated Speedup       Potential percentage reduction in runtime
Estimated Runtime       Improvement	Potential absolute time saving
Measured Speedup        Actual improvement verified after optimization
          
22.2 Warning 1 — High Throughput
The cold-cache report directs we toward DRAM analysis.

The warm-cache report directs we toward L2 analysis.

This recommendation is consistent with the measured hardware throughput values.
Configuration       Most heavily utilized memory subsystem    Throughput
Cold cache          DRAM                                      86.94%
Warm cache          L2                                        84.64%

This is a highly relevant diagnostic message.
It means that further improvements may require reducing traffic, improving memory-system
efficiency,  or moving work away from the most heavily utilized subsystem.

For a standalone out-of-place transpose, however, the logical requirement to read every 
input element and write every output element cannot simply be eliminated.

A larger application could sometimes avoid materializing a transpose through layout-aware
access or kernel fusion, but that is a different algorithmic optimization.
          
22.3 Warning 2 — Low Compute Utilization
The profiler reports:
Cold cache:
Estimated Local Speedup = 94.79%

Warm cache:
Estimated Local Speedup = 89.53%
The associated ALU utilization KPIs are: (KPI: key performance indicators)
Metric                   Cold         Warm
ALU utilization KPI      5.20983%     10.4748%

Observe:
100 - 5.20983 approximately 94.79%

100 - 10.4748 approximately 89.53%

The large percentages are associated with low local compute-pipeline utilization.

However, that does not mean you can reduce the entire transpose execution time by 94.79% 
or 89.53%.

The transpose does not require substantial arithmetic computation. Increasing the 
utilization of an arithmetic pipeline by adding unnecessary calculations would not 
improve the algorithm.
In fact, doing so would likely make it slower.

Assessment: This recommendation is useful for understanding hardware utilization, but it is 
not a primary optimization target for the matrix transpose.
          
22.4 Warning 3 — Issue Slot Utilization
The cold-cache recommendation states that the scheduler issues approximately once every 5.3
cycles.

The warm-cache recommendation states that the scheduler issues approximately once every 2.6
cycles.

This is meaningful because the kernel has a substantial number of resident warps, yet
relatively few of those warps are eligible.

The underlying issue is not primarily insufficient theoretical occupancy.

Instead, the problem is the availability of ready instructions.

Potential optimization directions include greater instruction-level parallelism, overlapping
independent memory operations, and reducing dependent instructions where possible.

However, if the relevant memory subsystem is already highly utilized, eliminating scheduler
idle cycles may not produce a proportional reduction in runtime.
          
22.5 Warning 4 — Long Scoreboard Stalls
This is the most important warning for your cold-cache configuration.
Metric                        Cold cache      Warm cache
Long Scoreboard cycles        44.4918         10.224
Proportion of warp cycles     76.4%           38.4%
Estimated speedup             13.06%          15.36%

The profiler recommends examining data locality, memory-access patterns, cache configuration
and shared-memory usage.

However, the analysis has already established that the global memory accesses are coalesced 
and that shared-memory padding is highly effective.

Therefore, some of the general optimization suggestions have already been addressed by 
your implementation.

The next logical optimization direction would be to examine whether we can overlap or 
reduce the remaining memory dependencies.
          
22.6 Why is the estimated speedup larger for warm cache?
The warm-cache report estimates 15.36%, while the cold-cache report estimates 13.06%.

At first this might appear contradictory:
Cold cache:
More Long Scoreboard stalls
Smaller estimated speedup

Warm cache:
Fewer Long Scoreboard stalls
Larger estimated speedup

The estimated speedup is not simply the percentage of warp cycles spent in a particular
stall state.

It also reflects the profiler's model of available optimization potential and other 
limiting resources.

In the cold-cache case, DRAM is already heavily utilized. Reducing some dependency waiting 
may still leave a strong DRAM throughput limitation.

In the warm-cache case, the balance between limiting resources is different.

Therefore, do not interpret the larger warm-cache estimate as evidence that warm-cache 
memory latency is worse.
          
22.7 Warning 5 — Achieved Occupancy
The warm-cache report shows:
Theoretical Occupancy = 100%
Achieved Occupancy    = 83.8078%

The profiler suggests reducing scheduling overhead or workload imbalances.
However, the resource allocation already supports the maximum theoretical occupancy.

The difference can arise from the time required for blocks and warps to enter and leave
execution, partially populated final waves, different warp lifetimes and other runtime effects.

There is no evidence that register pressure or shared-memory allocation is preventing full
theoretical occupancy in the current launch.

We would not reduce the register count or redesign the shared-memory tile solely to address
this warning.
          
22.8 Can the estimated speedups be added together?
No.

For the warm-cache configuration, three recommendations show the same estimated speedup:
Achieved Occupancy:     15.36%
Long Scoreboard:        15.36%
Issue Slot Utilization: 15.36%

It would be incorrect to calculate:
15.36+15.36+15.36=46.08%

These recommendations can describe overlapping manifestations of the same performance
limitations.

For example:
Memory dependency
        ↓
Warp not eligible
        ↓
Scheduler issue slot unused
        ↓
Reduced instruction throughput

Solving the original memory-dependency problem could improve several profiler metrics 
simultaneously.
          
22.9 Estimated optimized duration
Based on the Summary tab's estimated runtime improvement:
Configuration     Measured duration    Estimated improvement    Hypothetical duration
Cold cache        20.48 µs             2.67 µs                  17.81 µs
Warm cache        11.14 µs             1.71 µs                  9.43 µs

These are profiler-generated optimization estimates, not measured outcomes or guaranteed
targets.
          
22.10 Which warnings should you prioritize?
Warning                      Study priority          Optimization relevance
High DRAM throughput         Very high               Cold-cache limitation
High L2 throughput           Very high               Warm-cache limitation
Long Scoreboard              Very high               Dominant dependency stall
Issue Slot Utilization       Very high               Consequence of limited ready warps
MIO Throttle                 High                    Increasing warm-cache pressure
Achieved Occupancy           Medium                  Investigate, but do not blindly maximize
Low Compute Utilization      Low for optimization    Expected for a data-movement kernel
Zero FP32/FP64 throughput    Low                     Expected behavior
Zero Tensor Core throughput  Low                     Expected behavior
Blank cluster occupancy graph	Low	             Not applicable to current launch


23. Complete cold-cache versus warm-cache comparison
The following consolidated table summarizes the key results retained in the project
documentation.
          
23.1 Performance and memory hierarchy
Metric              Cold cache     Warm cache     Observation
Kernel duration     20.48 µs       11.14 µs       45.61% reduction
Elapsed cycles      46,802         25,316         45.91% reduction
SM frequency        2.28 GHz       2.26 GHz       Approximately unchanged
Compute SOL	30.05%	55.69%	Higher instruction throughput
Memory SOL	86.94%	84.64%	Both highly utilized
L1/TEX SOL	33.40%	65.57%	Higher internal activity
L2 SOL	48.71%	84.64%	Increased L2 pressure
DRAM SOL	86.94%	0.04%	Almost eliminated
L1/TEX hit rate	0%	0%	Limited L1 reuse
L2 summary hit rate	0.26%	99.91%	Extensive L2 reuse
Logical global bytes	33,554,432	33,554,432	Unchanged
Physical DRAM bytes	16,801,024	3,840	99.977% reduction
Effective bandwidth	1,638.40 GB/s	3,012.10 GB/s	Approximately 1.84×
L2 GPU-total bandwidth	1,643.30 GB/s	3,020.72 GB/s	Increased
Global-load sectors/request	4	4	Ideal for this configuration
Global-store sectors/request	4	4	Ideal for this configuration

23.2 Execution and resource utilization
Metric	Cold cache	Warm cache
Grid size	4,096	4,096
Block size	256	256
Registers per thread	30	30
Static shared memory	4,224 B	4,224 B
Theoretical occupancy	100%	100%
Achieved occupancy	91.43%	83.81%
Waves per SM	8.13	8.13
Active warps per scheduler	10.92	10.04
Eligible warps per scheduler	0.30	0.98
Issued warp per scheduler	0.19	0.38
No eligible warp	81.26%	62.24%
Issue slot utilization	18.74%	37.76%
Executed IPC Active	0.75	1.51
Executed IPC Elapsed	0.69	1.28
Executed instructions	2,719,744	2,719,744
Executed instructions per launched warp	83	83
Warp cycles per instruction	58.27	26.59
Long Scoreboard cycles	44.4918	10.224
Long Scoreboard proportion	76.4%	38.4%
Shared-load bank conflicts	231	542
Shared-store bank conflicts	0	0
Average active threads per warp	32	32
Average not-predicated-off threads	31.61	31.61


24. The complete cause-and-effect relationship
If you remember only one concept from this experiment, I want you to understand the relationship between the memory hierarchy and the warp scheduler.
24.1 Cold-cache execution
Cache flushing
--cache-control all
       |
       V
L2 cache hit rate: 0.26%
Most input data unavailable in L2
       |
       V
High DRAM pressure: 86.94%
Input data must be fetched from device memory
       |
       V
Long Scoreboard: 44.49 cycles
Many warps wait for memory dependencies
       |
       V
Eligible warps: 0.30
Few ready warps available per scheduler
       |
       V
Issue utilization: 18.74%
Many unused instruction issue slots
       |
       V
Execution duration: 20.48 µs
Lower effective instruction throughput

24.2 Warm-cache execution
Cache flushing disabled
--cache-control none
        |
        V
L2 cache hit rate: 99.91%
Working set largely resident in L2
        |
        V
DRAM pressure: 0.04%
Almost all physical DRAM traffic eliminated
        |
        V
Long Scoreboard: 10.22 cycles
Reduced waiting on memory dependencies
        |
        V
Eligible warps: 0.98
More instructions ready to issue
        |
        V
Issue utilization: 37.76%
Improved scheduler productivity
        |
        V
Execution duration: 11.14 µs
Higher instruction and application throughput

These relationships are strongly supported by your profiling results.

The individual counters are not a direct cycle-by-cycle trace, but together they provide a coherent performance explanation.

25. Is your current matrix transpose implementation efficient?
Based on the evidence you have collected, I consider your padded shared-memory transpose an efficient conventional implementation for this matrix configuration.
Optimization objective	Evidence	Assessment
Global memory load coalescing	4 sectors/request	Ideal
Global memory store coalescing	4 sectors/request	Ideal
Shared-memory load efficiency	Approximately 1 wavefront/request	Very good
Shared-memory store efficiency	Zero measured store bank conflicts	Very good
Register usage	30 registers/thread	Good
Register spilling	No measured local-memory traffic	Good
Theoretical occupancy	100%	Maximum
Thread-lane utilization	32 active threads per warp	Good
Cache reuse	99.91% warm-cache L2 hit rate	Excellent for this workload
Cold-cache DRAM utilization	86.94%	High
Warm-cache L2 utilization	84.64%	High
Scheduler issue utilization	18.74%–37.76%	Remaining opportunity
Address generation and indexing	Large integer instruction count	Worth investigating
Memory dependency stalls	Dominant Long Scoreboard	Remaining limitation

Nevertheless, we cannot conclude that this is the fastest possible transpose implementation.

A direct comparison against a coalesced copy kernel, alternative block configurations and alternative transpose implementations would be necessary to establish how close it is to the practical performance limit.

26. Potential future optimization opportunities
There are several directions worth investigating after you finish documenting the current implementation.
Optimization	Intended benefit	Metrics to examine
Aligned-dimension fast path	Reduce redundant runtime bounds checking	ISETP, IMAD, instruction count
Alternative BLOCK_ROWS	Change thread coarsening and residency	Registers, occupancy, IPC
Vectorized global accesses	Reduce memory instruction overhead	LDG/STG counts, sectors/request
Asynchronous global-to-shared transfers	Reduce intermediate register staging and enable overlap	Registers, Long Scoreboard, MIO
Multistage pipelining	Overlap independent memory operations	Eligible warps, stall distribution
TMA-based transfer	Reduce per-thread address-generation work	Integer instructions, TMA activity
CuTe tensor layouts	Express multidimensional data movement through layout abstractions	Generated SASS, register count, bandwidth
Copy-kernel baseline	Establish a practical bandwidth ceiling	Effective bandwidth, DRAM and L2 throughput

You do not need to implement all of these immediately.

In particular, introducing asynchronous copying into a kernel that processes only one tile per block does not automatically improve performance. Meaningful overlap may require restructuring the workload, and extra pipeline stages can increase shared-memory usage.

Treat each optimization as an experiment with a measurable hypothesis.

For your current project, the priority should remain understanding and documenting the existing kernel before moving to more sophisticated implementations.
          

30. References and additional reading
I recommend using the following official NVIDIA resources alongside your screenshots.
          
Reference	Subject to study
<a href="https://docs.nvidia.com/nsight-compute/ProfilingGuide/?utm_source">Nsight Compute Profiling Guide, Metric structure, memory tables, scheduler statistics and warp states</a>
          
<a href="https://docs.nvidia.com/nsight-compute/NsightComputeCli/?utm_source">Nsight Compute CLI Guide, Cache control, replay and profiling options</a>
          
<a href="https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/?utm_source">CUDA C++ Best Practices Guide Coalescing, effective bandwidth, shared memory and occupancy</a>
          
<a href="https://docs.nvidia.com/cuda/blackwell-tuning-guide/?utm_source"> Blackwell Tuning Guide, Blackwell architecture and resource limitations</a>
          
<a href="https://docs.nvidia.com/cuda/cuda-programming-guide/?utm_source"> CUDA Programming Guide, Execution model, memory hierarchy and synchronization</a>
          
<a href="https://docs.nvidia.com/nsight-compute/Archives/index.html?utm_source">NVIDIA Nsight Compute Archives, Documentation corresponding to your installed profiler version</a>

Prefer the archived Nsight Compute 2025.2 documentation when investigating exact metric definitions, because metric naming and profiler rules can change across versions.

31. Limitations of this analysis
I have based this analysis on your uploaded screenshots and the measured values visible in the reports, supported by NVIDIA documentation and calculations derived from your launch configuration.

Several limitations should remain explicit in your documentation. The actual .ncu-rep files and complete raw metric exports were not examined in this analysis. Consequently, some secondary stall values and instruction-category counts are estimated visually from charts. The precise SASS locations responsible for the dominant stalls have not been established. The branch metrics and certain L2 detailed counters also require additional raw-metric investigation before an exact reconciliation can be made.

Furthermore, these results characterize the 2048 × 2048 workload. A larger matrix that exceeds the L2 capacity may exhibit substantially different warm-cache behavior.

One additional practical recommendation: before publishing the Session screenshots to your public GitHub repository, redact host names, IP addresses, and personal directory paths. They are unnecessary for reproducing the performance results.

32. Final recommendation for your CUDA/HPC learning journey
I know that you have spent considerable time capturing screenshots, studying GPU architecture, writing CUDA code, and preparing your GitHub documentation. You have also mentioned that you sometimes forget subjects that you previously studied.

This project provides a useful opportunity to consolidate those subjects into one practical experiment.

You are studying much more than matrix transpose.
What one CUDA project teaches you
```text
                        ┌──────────────────────┐
                        │       CUDA C++       │
                        └──────────┬───────────┘
                                   ┆
 ┌──────────────────────┐          ┆          ┌──────────────────────┐
 │   GPU architecture   ├────┐     ┆     ┌────┤   Memory hierarchy   │
 └──────────────────────┘    ┆     ┆     ┆    └──────────────────────┘
                              ╲    ┆    ╱
                               ╲   ┆   ╱
 ┌──────────────────────┐       ┌──┴──┐       ┌──────────────────────┐
 │   Warp scheduling    ├┄┄┄┄┄┄┄│Matrix├┄┄┄┄┄┄┄┤  Profiling metrics   │
 └──────────────────────┘       │Trans-│      └──────────────────────┘
                                │pose  │
                                │Proj. │
                                └──┬──┘
                               ╱   ┆   ╲
                              ╱    ┆    ╲
 ┌──────────────────────┐    ┆     ┆     ┆    ┌──────────────────────┐
 │  SASS instructions   ├────┘     ┆     └────┤     Optimization     │
 └──────────────────────┘          ┆          └──────────────────────┘
                                   ┆
                        ┌──────────┴───────────┐
                        │Technical documentation│
                        └──────────────────────┘

You are learning to connect the CUDA C++ source code to the GPU hardware, interpret the performance counters, explain why a bottleneck exists, and identify which optimization techniques might address it.

Those are important skills for a CUDA/HPC Software Engineer.

For now, I recommend concentrating on the following five subjects from this analysis:
1. Memory hierarchy: Understand why the same logical global-memory workload produces dramatically different physical DRAM traffic.
2. Memory coalescing and shared-memory banks: Be able to derive the four sectors per request and explain the 32 × 33 padded layout.
3. Occupancy and warp scheduling: Understand why 100% theoretical occupancy does not guarantee high instruction throughput.
4. Scoreboard stalls and latency hiding: Understand how memory dependencies reduce the number of eligible warps.
5. SASS instruction analysis: Understand why address generation and indexing account for a substantial fraction of the executed instructions.
These five subjects are directly connected to the more advanced CUDA programming techniques you will encounter later.

Do not rush into another project yet. Finish studying and documenting this one. You do not need to impose a daily study-hour quota; concentrate while you can, and resume when you are able to focus again.

The goal is not to finish as many CUDA programs as possible. It is to become capable of explaining, independently and with measured evidence, why a CUDA program performs the way it does and how its performance can be improved.

Your 2048 × 2048 matrix transpose experiment is a concrete foundation for developing that capability.

</pre>          
