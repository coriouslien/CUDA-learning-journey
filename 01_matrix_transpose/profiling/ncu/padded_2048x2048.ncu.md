<pre>
ncu --set full \
    --cache-control none \
    --launch-skip 10 \
    --launch-count 1 \
    -o profiling/ncu/padded_2048x2048_warm \
    ./build/transpose_shared_padded
==WARNING== Note: Running with uncontrolled GPU caches. Profiling results may be inconsistent.
==PROF== Connected to process 64717 (/home/chialan/cuda-learning/chatgpt_recomm/01_matrix_transpose/build/transpose_shared_padded)
==PROF== Profiling "transpose_kernel" - 0 (1/1): 0%....50%....100% - 40 passes
Width: 2048
Height: 2048
Average kernel execution time: 1.86586 ms
Effective bandwidth: 17.9834 GB/s
Verification: PASSED
==PROF== Disconnected from process 64717
==PROF== Report: /home/chialan/cuda-learning/chatgpt_recomm/01_matrix_transpose/profiling/ncu/padded_2048x2048_warm.ncu-rep


ncu --set full \
    --cache-control all \
    --launch-skip 10 \
    --launch-count 1 \
    -o profiling/ncu/padded_2048x2048_cold \
    ./build/transpose_shared_padded
==PROF== Connected to process 65017 (/home/chialan/cuda-learning/chatgpt_recomm/01_matrix_transpose/build/transpose_shared_padded)
==PROF== Profiling "transpose_kernel" - 0 (1/1): 0%....50%....100% - 40 passes
Width: 2048
Height: 2048
Average kernel execution time: 1.76892 ms
Effective bandwidth: 18.9689 GB/s
Verification: PASSED
==PROF== Disconnected from process 65017
==PROF== Report: /home/chialan/cuda-learning/chatgpt_recomm/01_matrix_transpose/profiling/ncu/padded_2048x2048_cold.ncu-rep


  
  
</pre>
