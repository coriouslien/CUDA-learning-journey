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
<strong><strong>=</strong></strong> = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
= = = = = = = = = = = = = =
          
</pre> 
