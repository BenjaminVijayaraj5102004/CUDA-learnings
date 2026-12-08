# Shared Matrix-multiplication 

# In this image you can find a minimal output and efficieny report of shared memory matrix multiplication in GPU-Kernal 

# Topics to take notes:

    1. GFLOPS & Throughput:
        GFLOPS measures floating-point compute throughput (billions of operations per second). For a fixed matrix size (2N^3 total FLOPs), higher GFLOPS directly translates to lower execution time. On my GTX 1650 (sm_75), moving from a naive kernel to a 32 x 32 tiled kernel pushed throughput from 183 GFLOPS (16 × 16 naive) to 321 GFLOPS (32 × 32 tiled).

    2. Naive Matrix Multiplication 
        C= A X B:Every thread reads entire rows of $A$ and columns of $B$ directly from off-chip VRAM (DRAM). Because DRAM access takes hundreds of clock cycles, the FP32 compute cores spend most of their time stalled waiting for data.

    3. Tiled Matrix Multiplication 
        C = A X B with __shared__ memory:Performs the exact same total math operations, but threads cooperatively load 32 x 32 tiles into fast, programmer-managed on-chip Shared Memory (which shares the 64 KB L1/SRAM block on Turing). Reusing each loaded float 32 times cuts off-chip DRAM traffic nearly in half (277 MB down to 151 MB), eliminating memory stalls and increasing GFLOPS.

![alt text](image.png)

