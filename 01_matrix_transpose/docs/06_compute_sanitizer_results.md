<pre>
6. Compute Sanitizer Results
   6.1 Verification Objectives
   6.2 Testing Environment
   6.3 Memcheck
       6.3.1 Purpose
       6.3.2 Execution Commands
       6.3.3 Results
   6.4 Racecheck
   6.5 Synccheck
   6.6 Initcheck
   6.7 Results Summary
   6.8 Conclusion

6.1 Verification Objectives
Validate runtime memory safety, thread synchronization correctness, shared-memory hazard freedom,
and uninitialized-memory hygiene across all test matrix dimensions using NVIDIA compute-sanitizer
(memcheck, racecheck, initcheck, and synccheck).

6.2 Testing Environment
Component       Specification     How to Check on Your Machine
GPU Device & Architecture	[e.g., NVIDIA RTX 4090 / A100 (Compute Capability 8.9 / 8.0)]	nvidia-smi --query-gpu=name,compute_cap --format=csv
Global Memory (VRAM)	[e.g., 24 GB GDDR6X]	nvidia-smi --query-gpu=memory.total --format=csv
Host CPU & System RAM	[e.g., AMD Ryzen 9 7950X, 64 GB DDR5]	lscpu / free -h
Operating System	[e.g., Ubuntu 22.04.4 LTS (Kernel 6.5.0)]	uname -sr / lsb_release -d
NVIDIA Driver Version	[e.g., 550.54.15]	nvidia-smi (top-left header)
CUDA Toolkit & nvcc	[e.g., CUDA 12.4 (V12.4.131)]	nvcc --version
Host C++ Compiler	[e.g., GCC 11.4.0 (C++17)]	g++ --version
Compute Sanitizer	[e.g., NVIDIA Compute Sanitizer 2024.1.1]	compute-sanitizer --version

6.3 Memcheck
   6.3.1 Purpose
         Detect invalid, out-of-bounds, and misaligned memory accesses during CUDA kernel
         execution.
         This check is particularly important for verifying boundary conditions and 
         partial-tile handling in the matrix transpose kernel.
         - Out-of-bounds memory accesses.
         - Misaligned memory accesses.
         - Illegal memory accesses.
   6.3.2 Execution Commands
         compute-sanitizer --tool memcheck \
         ./build/transpose_shared_padded
   6.3.3 Results
         Verification: PASSED

6.4 Racecheck
   6.4.1 Purpose
         Detect shared-memory data access hazards, including read-after-write (RAW), 
         write-after-read (WAR), and write-after-write (WAW) hazards.
         This check helps verify that shared-memory communication between threads is 
         properly synchronized. 
   
Hazard    Full name            Description
RAW       Read After Write     A thread reads a location before another thread's intended 
                               write is properly completed and synchronized.
WAR       Write After Read     A thread overwrites a location before another thread's 
                               intended read is completed.
WAW       Write After Write    Multiple threads write to the same location without proper
                               ordering.
   
   6.4.2 Execution Commands
         compute-sanitizer --tool racecheck \
         ./build/transpose_shared_padded
   6.4.3 Results
         Verification: PASSED
   
6.5 Synccheck
   6.5.1 Purpose
         Detect incorrect use of synchronization primitives, including divergent 
         synchronization barriers and invalid synchronization operations.
         This check helps verify the proper use of __syncthreads() in the matrix transpose
         kernel, particularly when processing partial tiles.
         Detects incorrect use of synchronization primitives, such as:
         __syncthreads();
         __syncwarp();
         For example, the following code is potentially incorrect because the condition 
         may not be uniform across the entire thread block:
         if (x < width && y < height) {
             tile[threadIdx.y][threadIdx.x] = in[y * width + x];

             __syncthreads();  // Potential divergent barrier
         }
         The correct approach for your transpose kernel is to place the block-wide
         synchronization outside the boundary condition:
         if (x < width && y < height) {
             tile[threadIdx.y][threadIdx.x] = in[y * width + x];
         }

         __syncthreads();
                  
   6.5.2 Execution Commands
         compute-sanitizer --tool synccheck \
         ./build/transpose_shared_padded
   6.5.3 Results
         Verification: PASSED


6.6 Initcheck
   6.6.1 Purpose
         Detect reads from uninitialized device global memory.
         This check helps verify that global-memory data has been properly initialized 
         before being accessed by the CUDA kernel.
            
         Detects reads from device global memory that has not been initialized.
         For example:
         float* d_in;
         CHECK_CUDA(cudaMalloc(&d_in, size));
         // Missing initialization or host-to-device copy
         transpose_kernel<<<grid, block>>>(
         d_in, d_out, width, height);

         cudaMalloc() allocates device memory but does not initialize its contents.
         Reading from d_in in this example could produce an initcheck error.
   
   6.6.2 Execution Commands
         compute-sanitizer --tool initcheck \
         ./build/transpose_shared_padded
   6.6.3 Results
         Verification: PASSED
   
6.7 Results Summary
The padded shared-memory matrix transpose kernel was evaluated using four NVIDIA Compute 
Sanitizer tools: memcheck, racecheck, synccheck, and initcheck.

The selected test cases cover minimum matrix size, rectangular matrices, partial tiles, and
boundary conditions.

Matrix dimensions    Memcheck    Racecheck    Synccheck    Initcheck
dimensions           errors      hazards      errors       errors
1 × 1                0           0            0            0
31 × 17              0           0            0            0
32 × 33              0           0            0            0
33 × 32              0           0            0            0
33 × 65              0           0            0            0
4097 × 2051          0           0            0            0

All 24 sanitizer executions (six matrix configurations × four sanitizer tools) completed 
without reported errors or hazards.

Overall verification results:
Matrix configurations: 6
Sanitizer executions: 24  

- No memory errors were detected under the tested conditions.
- No shared-memory race hazards were detected.
- Functional correctness was verified for all tested configurations.
- Compute Sanitizer provides evidence of memory and synchronization correctness.
   
6.8 Conclusion
The Compute Sanitizer results demonstrate that no memory access errors, shared-memory 
race hazards, synchronization errors, or uninitialized global-memory accesses were detected 
under the tested conditions.

Specifically:
- Memcheck: No invalid, out-of-bounds, or misaligned memory accesses were detected.
- Racecheck: No shared-memory access hazards were detected.
- Synccheck: No invalid synchronization operations were detected.
- Initcheck: No uninitialized global-memory accesses were detected.

Combined with the successful element-by-element comparison against the CPU reference
implementation, these results provide evidence of functional, memory access, and 
synchronization correctness under the tested configurations.

The implementation is therefore ready for subsequent performance benchmarking and detailed 
GPU performance analysis.

For functional correctness results, see [Correctness Verification]
(05_correctness_verification.md).
</pre>
[Back to Project README](../README.md)
   
