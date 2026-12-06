<pre>
5. Correctness Verification
   5.1 Verification Objectives
   5.2 CPU Reference Implementation
   5.3 GPU and CPU Result Comparison
   5.4 Test Matrix Dimensions
   5.5 Partial Tile and Boundary Conditions
   5.6 Verification Results
   5.7 Conclusion
   
5.1 Verification Objectives:
Verify functional correctness, boundary guard safety (x < width && y < height),
index translation, and memory safety of the tiled CUDA transpose kernel across
degenerate single-element inputs, sub-tile dimensions, non-square asymmetric
shapes, partial boundary tiles, multi-block grids, dimensions that are not
multiples of the tile size, and large non-power-of-two allocations.

5.2 CPU Reference Implementation
A sequential CPU reference implementation is used to generate the expected matrix transpose
result independently of the CUDA kernel.

For an input matrix of dimensions height × width, the transposed output matrix has dimensions
width × height.

The mathematical definition of matrix transpose is:
B_{x,y} = A_{y,x}

Since both matrices are stored in row-major order, the corresponding linear memory indices are:
Input index: y * width + x
Output index: x * height + y

The CPU reference implementation is shown below:
void transpose_cpu(const float* in,
                   float* out,
                   int width,
                   int height)
{
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            out[x * height + y] =
                in[y * width + x];
        }
    }
}
The output indexing uses height, not width, because the dimensions of the matrix are exchanged
after transposition.

CPU vs. GPU(CUDA) reference implementation:
Characteristic          CPU reference       CUDA implementation
Execution               Sequential          Massively parallel
Matrix indexing         Direct              Thread and block indexing
Shared memory           Not used            Used
Tile padding            Not required        One additional column(padding)
Thread synchronization  Not required        __syncthreads()
Boundary handling       Loop bounds         Explicit boundary checks
Primary objective       Correctness         Correctness and performance
                                                           
The CPU reference implementation is intentionally designed to be simple and independent of 
GPU-specific optimization techniques.

Unlike the CUDA implementation, it does not require:
Thread-block configuration
Shared-memory tiling
Shared-memory padding
Thread synchronization
Partial-tile boundary checks
The loop boundaries ensure that every valid input matrix element is processed exactly once.

The computational time complexity is:
O(width * height)

The CPU-generated output serves as the reference result for element-by-element comparison
against the GPU-generated output.

Because matrix transpose only rearranges floating-point elements without performing 
floating-point arithmetic, exact numerical equality can be used for ordinary finite 
floating-point test values.

The objective of the CPU reference implementation is to establish functional correctness 
rather than to achieve high performance.

Why do we need a CPU reference implementation?
A CPU reference implementation provides an independently computed expected result against 
which the GPU-generated output can be compared. This helps establish the functional 
correctness of the parallel GPU kernel before evaluating its performance or deploying it.
The fundamental engineering principle is correctness before performance.
                                                           
                                                           
Why does the input index use width, while the output index uses height?
In row-major memory layout (used by C, C++, and CUDA), a 2D matrix is stored in 1D memory one
complete row after another. To jump down to the next row in a flat 1D array, we multiply the 
row index by the number of columns (the row stride) of that specific matrix.
Because transposing a matrix swaps its rows and columns, the number of columns changes between
the input matrix and the output matrix:
Rows: height (indexed by y)
Columns (Row Stride): width (indexed by x)
Each row contains width elements. Moving down y rows requires skipping y * width elements, 
then adding the column offset x: input_index = y * width + x
Output Matrix (out): 
Dimensions width × height
Rows: width (now indexed by x)
Columns (Row Stride): height (now indexed by y)
Because the matrix is transposed, each row of out now holds height elements. 
Moving down x rows in the transposed matrix requires skipping x * height elements, 
then adding the new column offset y: output_index = x * height + y
Property          Input matrix       Output matrix
Rows              height             width
Columns           width              height
Row stride        width              height
Row index         y                  x
Column index      x                  y
Linear index      y * width + x      x * height + y

Therefore:
out[x * height + y] = in[y * width + x];
                                                           
                                                           
Why is floating-point tolerance unnecessary for ordinary finite values in matrix transpose?
Matrix transpose only rearranges floating-point elements without performing floating-point
arithmetic on their values. Therefore, no numerical rounding errors are introduced by the
transpose operation, and exact numerical equality is appropriate when comparing ordinary 
finite floating-point values.
We can use:
if (h_out[i] != h_ref[i]) {
    // Verification failed
}
Instead of:
if (std::fabs(h_out[i] - h_ref[i]) > 1e-5f) {
    // Verification failed
}


Why do we intentionally keep the CPU implementation simple?
The CPU reference implementation is intentionally kept simple to minimize implementation
complexity and reduce the likelihood of introducing errors into the reference computation.

When a mismatch occurs between the CPU and GPU results, a straightforward CPU implementation 
is easier to verify and helps isolate potential errors in the GPU kernel.

The primary objective of the CPU reference implementation is functional correctness, not
execution performance.

Design Rationale of the CPU Reference Implementation
The CPU reference implementation is intentionally designed to be simple, sequential, and
independent of GPU-specific optimization techniques.

Independent correctness verification
The CPU implementation generates the expected matrix transpose result independently of the 
CUDA kernel. The GPU-generated output is compared against this reference to establish functional
correctness under the tested conditions before performance evaluation.

Row-major indexing
The input matrix has dimensions height × width, while the transposed output matrix has 
dimensions width × height.

Since both matrices are stored in contiguous row-major order, their linear indices are 
calculated as follows:
- Input index: y * width + x
- Output index: x * height + y

The output row stride is height because matrix transposition exchanges the rows and columns.

Exact numerical comparison
Matrix transpose performs data rearrangement without floating-point arithmetic on the matrix
elements. Therefore, no numerical rounding errors are introduced, and exact numerical equality
is appropriate for ordinary finite floating-point test values.

Implementation simplicity
The CPU reference implementation avoids multithreading, vectorization, cache blocking, and 
other performance optimization techniques.
   
This reduces implementation complexity, makes the reference result easier to verify, and
simplifies debugging when discrepancies occur between the CPU and GPU outputs.

The primary objective of the CPU reference implementation is functional correctness rather 
than computational performance.

5.3 GPU and CPU Result Comparison
The GPU-generated transpose result is compared against the CPU reference result on an 
element-by-element basis.

The verification procedure consists of the following steps:
1. Initialize the input matrix in host memory.
2. Generate the expected transpose result using the CPU reference implementation.
3. Transfer the input matrix from host memory to device memory.
4. Execute the CUDA padded shared-memory transpose kernel.
5. Transfer the GPU-generated output from device memory to host memory.
6. Compare every element of the GPU-generated output against the corresponding element of the
CPU reference output.

Since matrix transpose only rearranges floating-point elements without performing floating-point
arithmetic on their values, exact numerical equality is sufficient for ordinary finite 
floating-point test values.

The verification logic can be expressed as follows:
bool passed = true;

for (size_t i = 0; i < num_elements; ++i) {
    if (h_out[i] != h_ref[i]) {
        passed = false;
        break;
    }
}


The verification results for different matrix dimensions are presented in Section 5.6.
                        

5.6 Verification Results
Boundary-Condition Verification & Benchmark Matrix Verification:
                        
Verification category                 Objective
Boundary-condition verification       Verify that the kernel correctly handles partial 
                                      tiles, small matrices, and irregular dimensions.
Benchmark matrix verification         Establish functional correctness for the larger 
                                      workloads used in performance measurements.
                        
5.6.1 Boundary-Condition Verification Results                        
The padded shared-memory matrix transpose kernel was tested against the CPU reference
implementation using multiple matrix dimensions.

The selected test cases cover minimum matrix size, rectangular matrices, partial tiles, and
boundary conditions. The logical tile size is 32 × 32, with a padded shared-memory allocation 
of 32 × 33.
The thread-block configuration is 32 × 8, consisting of 256 threads per block.

Matrix dimensions  Test purpose                                            Result
1 × 1              Minimum matrix size                                     PASS
31 × 17            Smaller than one tile (Partial tile in both dimensions) PASS
32 × 33            Partial tile (Partial tile in Y only)                   PASS
33 × 32            Partial tile (Partial tile in X only)                   PASS
33 × 65            Multiple partial tiles                                  PASS
4097 × 2051        Large rectangular matrix with partial tiles,             PASS
Neither dimension is divisible by TILE_DIM = 32

Matrix dimensions (W × H)    Test purpose                                   Result
32 × 32                      Exactly one complete tile
64 × 64                      Multiple complete tiles without partial tiles
1 × 33                       Single-column input matrix
33 × 1                       Single-row input matrix

All six test cases passed the element-by-element comparison against the CPU reference 
implementation.

These results demonstrate that the CUDA kernel correctly handles rectangular matrices, partial
tiles, and boundary conditions under the tested configurations.

5.6.2 Benchmark Matrix Verification Results
Matrix dimensions (W × H)   Test purpose              Result
1024 × 1024                 Square matrix	            PASS
2048 × 2048                 Medium square matrix      PASS
4096 × 2048                 Rectangular matrix        PASS
4096 × 4096                 Large square matrix       PASS
8192 × 4096                 Large rectangular matrix  PASS
8192 × 8192                 Large square matrix       PASS
The benchmark matrices, have dimensions divisible by 32 and therefore do not require 
partial tiles.


Additional memory and synchronization correctness checks are documented in Compute Sanitizer
Results.
   
5.7 Conclusion   
The GPU matrix transpose results match the CPU reference
implementation for all tested matrix dimensions, including
rectangular matrices, partial tiles, and boundary conditions.

Functional correctness has been verified for all tested cases.

Memory access correctness, shared-memory race conditions,
synchronization correctness, and uninitialized memory accesses
are investigated separately using NVIDIA Compute Sanitizer.

See 
</pre>
[Compute Sanitizer Results](06_compute_sanitizer_results.md)
<pre>
for detailed diagnostic results.
</pre>
[Back to Project README](../README.md)
  

