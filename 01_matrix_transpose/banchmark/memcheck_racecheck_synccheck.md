<pre>
for tool in memcheck racecheck synccheck initcheck
do
    compute-sanitizer \
        --tool "$tool" \
        --error-exitcode 1 \
        ./build/transpose_shared_padded || break
done
  

Width: 1
Height: 1

cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.738 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded
chialan@chialanlien:~/cuda-learning/chatgpt_recomm/01_matrix_transpose$ compute-sanitizer --tool memcheck \
    ./build/transpose_shared_padded
========= COMPUTE-SANITIZER
Width: 1
Height: 1
Average kernel execution time: 0.03552 ms
Effective bandwidth: 0.000225225 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors


compute-sanitizer --tool racecheck \
    ./build/transpose_shared_padded
========= COMPUTE-SANITIZER
Width: 1
Height: 1
Average kernel execution time: 3.53072 ms
Effective bandwidth: 2.26583e-06 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)


 compute-sanitizer --tool initcheck \
    ./build/transpose_shared_padded
========= COMPUTE-SANITIZER
Width: 1
Height: 1
Average kernel execution time: 0.02352 ms
Effective bandwidth: 0.000340136 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
 

compute-sanitizer --tool synccheck \
    ./build/transpose_shared_padded
========= COMPUTE-SANITIZER
Width: 1
Height: 1
Average kernel execution time: 0.026336 ms
Effective bandwidth: 0.000303767 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors


width = 31;
height = 17;
cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.618 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded

for tool in memcheck racecheck synccheck initcheck
do
    compute-sanitizer \
        --tool "$tool" \
        --error-exitcode 1 \
        ./build/transpose_shared_padded || break
done
========= COMPUTE-SANITIZER
Width: 31
Height: 17
Average kernel execution time: 0.04688 ms
Effective bandwidth: 0.0899317 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 31
Height: 17
Average kernel execution time: 2.83434 ms
Effective bandwidth: 0.00148747 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
Width: 31
Height: 17
Average kernel execution time: 0.024288 ms
Effective bandwidth: 0.173584 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 31
Height: 17
Average kernel execution time: 0.026592 ms
Effective bandwidth: 0.158544 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors



  cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.743 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded
chialan@chialanlien:~/cuda-learning/chatgpt_recomm/01_matrix_transpose$ for tool in memcheck racecheck synccheck initcheck
do
    compute-sanitizer \
        --tool "$tool" \
        --error-exitcode 1 \
        ./build/transpose_shared_padded || break
done
========= COMPUTE-SANITIZER
Width: 32
Height: 33
Average kernel execution time: 0.050176 ms
Effective bandwidth: 0.168367 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 32
Height: 33
Average kernel execution time: 4.82288 ms
Effective bandwidth: 0.00175165 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
Width: 32
Height: 33
Average kernel execution time: 0.026208 ms
Effective bandwidth: 0.322344 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 32
Height: 33
Average kernel execution time: 0.028448 ms
Effective bandwidth: 0.296963 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors


cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.612 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded
chialan@chialanlien:~/cuda-learning/chatgpt_recomm/01_matrix_transpose$ for tool in memcheck racecheck synccheck initcheck
do
    compute-sanitizer \
        --tool "$tool" \
        --error-exitcode 1 \
        ./build/transpose_shared_padded || break
done
========= COMPUTE-SANITIZER
Width: 33
Height: 32
Average kernel execution time: 0.050752 ms
Effective bandwidth: 0.166456 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 33
Height: 32
Average kernel execution time: 2.9783 ms
Effective bandwidth: 0.00283651 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
Width: 33
Height: 32
Average kernel execution time: 0.025888 ms
Effective bandwidth: 0.326329 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 33
Height: 32
Average kernel execution time: 0.028032 ms
Effective bandwidth: 0.30137 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors



cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.607 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded
chialan@chialanlien:~/cuda-learning/chatgpt_recomm/01_matrix_transpose$ for tool in memcheck racecheck synccheck initcheck; do     compute-sanitizer         --tool "$tool"         --error-exitcode 1         ./build/transpose_shared_padded || break; done
========= COMPUTE-SANITIZER
Width: 33
Height: 65
Average kernel execution time: 0.05088 ms
Effective bandwidth: 0.337264 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 33
Height: 65
Average kernel execution time: 2.38522 ms
Effective bandwidth: 0.00719432 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
Width: 33
Height: 65
Average kernel execution time: 0.026464 ms
Effective bandwidth: 0.648428 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 33
Height: 65
Average kernel execution time: 0.02768 ms
Effective bandwidth: 0.619942 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors



cmake --build build
[ 50%] Building CUDA object CMakeFiles/transpose_shared_padded.dir/src/transpose_shared_padded.cu.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z16transpose_kernelPKfPfii' for 'sm_120'
ptxas info    : Function properties for _Z16transpose_kernelPKfPfii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers, 4224 bytes smem
ptxas info    : Compile time = 2.641 ms
[100%] Linking CUDA executable transpose_shared_padded
[100%] Built target transpose_shared_padded
chialan@chialanlien:~/cuda-learning/chatgpt_recomm/01_matrix_transpose$ for tool in memcheck racecheck synccheck initcheck; do     compute-sanitizer         --tool "$tool"         --error-exitcode 1         ./build/transpose_shared_padded || break; done
========= COMPUTE-SANITIZER
Width: 4097
Height: 2051
Average kernel execution time: 2.92589 ms
Effective bandwidth: 22.9754 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 4097
Height: 2051
Average kernel execution time: 553.78 ms
Effective bandwidth: 0.12139 GB/s
Verification: PASSED
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
========= COMPUTE-SANITIZER
Width: 4097
Height: 2051
Average kernel execution time: 0.913344 ms
Effective bandwidth: 73.6016 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors
========= COMPUTE-SANITIZER
Width: 4097
Height: 2051
Average kernel execution time: 1.83821 ms
Effective bandwidth: 36.5702 GB/s
Verification: PASSED
========= ERROR SUMMARY: 0 errors


  
</pre>
