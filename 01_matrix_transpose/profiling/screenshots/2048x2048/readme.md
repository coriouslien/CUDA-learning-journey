<pre>
Matrix 2048 x 2048 configuration, cold-cache vs. warm-cache
  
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
  <b>|</b>                                   <sub>|</sub>
  <b>V</b>                                   <sub>V</sub>
<b>DRAM</b>                                <sub>DRAM</sub>
  
</pre> 
