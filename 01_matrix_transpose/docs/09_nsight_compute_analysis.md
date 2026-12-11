<pre>
Nsight Compute, distinguish these four concepts:
Concept                Question it answers
Memory utilization     How heavily are the memory resources being used?
Cache hit rate         How frequently is requested data found in the cache?
Effective bandwidth    How much useful data is processed per second?
Kernel duration        How long does the kernel take to complete?

To understand why your cold-cache memory throughput is higher, compare the 
following metrics between the two configurations.
Metric                     What we should investigate
Memory Throughput          Overall memory subsystem utilization
L1/TEX Cache Throughput    Utilization of L1/TEX resources
L2 Cache Throughput        Utilization of L2 resources
DRAM Throughput            Utilization of device memory bandwidth
L1 Hit Rate                Data reuse at L1
L2 Hit Rate                Data reuse at L2
DRAM Bytes Read            Actual data fetched from DRAM
DRAM Bytes Written         Actual data written to DRAM
GPU Throughput Breakdown   Which constituent resource is most heavily utilized
Kernel Duration            Actual kernel execution performance

  
High hardware utilization is not necessarily high hardware efficiency.

The objective of the matrix transpose optimization is not simply to maximize the 
Memory Throughput percentage displayed by Nsight Compute. It is to minimize 
kernel execution time, maximize useful data bandwidth, and eliminate unnecessary 
memory traffic.

  
</pre>
