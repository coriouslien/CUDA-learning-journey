<pre>
1) Why 0 bytes gmem does not mean zero global-memory usage.
gmem: static global variables.
In almost all CUDA programs (including the matrix transpose kernel), global memory 
is allocated dynamically at runtime on the host via cudaMalloc(&d_in, size) and 
passed into the kernel as pointer arguments: 
__global__ void transpose_kernel(const float *__restrict__ in,
                                 float *__restrict__ out,
                                 int width, int height)
The PTXAS gmem value represents statically allocated global memory. Although the 
compiler reports 0 bytes gmem, the kernel accesses dynamically allocated global 
memory through its input and output pointer arguments.
These buffers are allocated at runtime using cudaMalloc() and are not included 
in the static global-memory resource report.

The __restrict__ qualifier informs the compiler that the input and output memory 
accesses do not alias, enabling additional compiler optimizations.
__restrict__ promise: It allows the compiler to assume that writing data through 
out does not modify data being accessed through in during the kernel execution. 
it is a programmer-provided promise, promising that in and out point to 
non-overlapping memory regions (no pointer aliasing) for the lifetime of the kernel.
  

2). Why PTXAS reports 30 registers per thread.
it means the NVIDIA GPU compiler allocated 30 physical 32-bit registers for every 
single thread in the kernel.
PTXAS reports 30 registers per thread. These registers hold intermediate values, 
memory addresses, indices, and other thread-local data required during kernel 
execution.
Register consumption influences the number of thread blocks and warps that can 
reside concurrently on an SM. Its performance implications should be evaluated 
together with occupancy and runtime profiling results.

  
3). Why shared memory consumes 4,224 bytes instead of 4,096 bytes.
We have matrix 32 x 32, and we padded one column to eliminate bank-conflict, 
it becoms 32 x 33 x 4 bytes = 4,224
__shared__ float tile[32][33];

The original shared-memory tile contains 32 rows and 32 columns. An additional 
column is introduced to eliminate bank conflicts during the standard transposed 
shared-memory access pattern. Consequently, the shared-memory allocation 
increases from 4,096 bytes to 4,224 bytes per thread block.

  
4). Why adding one padding column eliminates the standard transpose bank conflicts.
It can prevent Thread compete for the same bank.
After padding, Thread access different Banks.
For 32-bit floating-point elements, assuming the tile begins at bank 0:
Bank index}=(row x  stride + column) % 32
Without padding:
__shared__ float tile[32][32];
Assume the threads of a warp access column 0.
Bank index = (row x 32) % 32
Thread    Element       Word offset    Bank
0         tile[0][0]    0              0
1         tile[1][0]    32             0
2         tile[2][0]    64             0
3         tile[3][0]    96             0
...	...	...	...
31        tile[31][0]   992            0

All 32 threads access distinct addresses belonging to bank 0, producing a 
32-way bank conflict.
With padding:
__shared__ float tile[32][33];
Bank index = (row x 33) % 32

Thread     Element        Word offset   Bank
0          tile[0][0]     0             0
1          tile[1][0]     33            1
2          tile[2][0]     66            2
3          tile[3][0]     99            3
...	...	...	...
31         tile[31][0]    1023	        31


5) What zero register spilling means.
0 bytes stack frame,
0 bytes spill stores,
0 bytes spill loads
Indicates that no conventional stack-based register spilling was reported.

PS. One advanced detail for the future studies: CUDA 13.0 also introduced 
an optional shared-memory register-spilling mechanism. Therefore, register 
spilling is no longer exclusively associated with local memory.

Zero spill stores and spill loads indicate that PTXAS did not report conventional 
register-spill memory operations for the compiled kernel.
This avoids the additional instructions and memory traffic associated with 
conventional register spilling. However, the absence of register spilling does 
not necessarily guarantee optimal kernel performance.
  

6) Why __syncthreads() is necessary.
Yes, __syncthreads() waits for all threads in a block to finish loading data into 
shared memory before proceeding, and it is also used to ensure all shared memory 
reads/writes are complete before storing results back to global memory.
// Phase 1: Global memory -> shared memory
tile[threadIdx.y][threadIdx.x] = in[input_index];
__syncthreads();
// Phase 2: Shared memory -> global memory
out[output_index] = tile[threadIdx.x][threadIdx.y];
  
one thread may read shared-memory data written by another thread.
For example:
// Thread A writes:
tile[0][1] = value;

// Thread B subsequently reads:
value = tile[0][1];
The __syncthreads() operation provides block-level synchronization between the 
two phases of the transpose algorithm.
It ensures that all participating threads complete their shared-memory writes 
and that those writes are visible before threads begin reading transposed elements 
from shared memory.
Without this synchronization, threads could read shared-memory elements before 
other threads have written them, resulting in a read-after-write hazard.

  
7) Why compilation results alone cannot determine kernel performance.
Compilation results ptxas stats like register count, shared memory size, 
and zero spills, only confirm static resource feasibility. 
They cannot predict runtime execution speed because GPU performance is decided 
by dynamic hardware behaviors that only happen when warps execute against 
real data we enter.
PTXAS compilation statistics provide static resource information, including 
register allocation, shared-memory consumption, stack usage, and register 
spilling.
However, static compilation information alone cannot determine actual kernel 
performance because runtime performance also depends on dynamic hardware behavior, 
including cache residency, memory access efficiency, warp scheduling, 
instruction throughput, and memory latency.
Therefore, runtime benchmarking and profiling using CUDA events, Nsight Compute, 
and Nsight Systems are necessary to evaluate actual kernel performance.


  
</pre>
