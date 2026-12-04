<pre>
mkdir -p build_logs

cmake --build build --clean-first 2>&1 \
    | tee build_logs/transpose_shared_padded_build.txt
  
</pre>
