/*
 * Milakov Online Softmax - CUDA Implementation
 *
 * Computes softmax in a single pass over input data using the online
 * normaliser algorithm (Milakov & Gimelshein, 2018).
 * 
 * Each thread block handles one row of a [rows x cols] matrix.
 * Threads in each block cooperate via shuffle-based warp reductions,
 * then via shared memory across warps.
 * 
 * Compile: nvcc -arch=sm_80 -O3 -o online_softmax online_softmax.cu
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define WARP_SIZE 32
#define MAX_WARPS 32

// ------------------------------------------------------------------------
// (m, d) accumulator - the online state
// ------------------------------------------------------------------------
struct MD {
  float m; // running max
  float d; // running sum of exp(x - m), corrected
};

// ------------------------------------------------------------------------
// Combine two partial (m, d) accumulators; associative and commutative
// ------------------------------------------------------------------------
__device__ MD md_combine(MD a, MD b) {
  if (a.m > b.m) {
    return {a.m, a.d + b.d * expf(b.m - a.m)};
  }
  else {
    return {b.m, b.d * 1.0f + a.d * expf(a.m - b.m)};
  }
}

// ------------------------------------------------------------------------
// Warp-level reduction of MD using shuffle intrinsics
// After this call, lane 0 holds the warp-wide combined (m, d)
// ------------------------------------------------------------------------
__device__ MD warp_reduce_md(MD val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    MD other;
    other.m = __shfl_down_sync(0xffffffff, val.m, offset);
    other.d = __shfl_down_sync(0xffffffff, val.d, offset);
    val = md_combine(val, other);
  }
  return val; // only lane 0 has the final result
}

// ------------------------------------------------------------------------
// Kernel: one block per row, threads cooperate via warp shuffle + shared
// memory across warps
// ------------------------------------------------------------------------
__global__ void online_softmax(
  const float* __restrict__ in,  // [rows x cols]
  float*       __restrict__ out, // [rows x cols]
  int cols)
{
  // Shared memory: each warp's lane-0 deposits its partial MD here
  __shared__ MD smem[MAX_WARPS];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;
  const int nwarps = blockDim.x / WARP_SIZE;

  const float* row_in  = in  + row * cols;
  float*       row_out = out + row * cols;

  // PHASE 1: Each thread accumulates its own (m, d) over its strided slice of the row
  MD acc = {-FLT_MAX, 0.0f};

  for (int col = tid; col < cols; col += blockDim.x) {
    MD next = {row_in[col], 1.0f};
    acc = md_combine(acc, next);
  }

  // PHASE 2: Warp-level reduction; lane-0 of each warp gets the warp's combined (m, d)
  acc = warp_reduce_md(acc);

  if (lane_id == 0) {
    smem[warp_id] = acc;
  }

  __syncthreads();

  // PHASE 3: First warp reduces across all warp-level results to get the block-wide
  //          (global) (m, d)
  MD global_md = {-FLT_MAX, 0.0f};

  if (warp_id == 0) {
    MD loaded = (lane_id < nwarps) ? smem[lane_id] : MD{-FLT_MAX, 0.0f};
    global_md = warp_reduce_md(loaded);
    if (lane_id == 0) {
      smem[0] = global_md;
    }
  }

  __syncthreads();

  global_md = smem[0];

  // PHASE 4: Each thread normalises its elements using the global (m, d)
  //          (this is the 2nd and only other memory read)
  for (int col = tid; col < cols; col += blockDim.x) {
    row_out[col] = expf(row_in[col] - global_md.m) / global_md.d;
  }
}

// ------------------------------------------------------------------------
// CPU reference softmax
// ------------------------------------------------------------------------
void cpu_softmax(const float* in, float* out, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* ri = in  + r * cols;
    float*       ro = out + r * cols;

    float m = -FLT_MAX;
    for (int c = 0; c < cols; ++c) {
      m = fmaxf(m, ri[c]);
    }

    float d = 0.0f;
    for (int c = 0; c < cols; ++c) {
      d += expf(ri[c] - m);
    }

    for (int c = 0; c < cols; ++c) {
      ro[c] = expf(ri[c] - m) / d;
    }
  }
}

int main() {
  const int rows = 8;
  const int cols = 1024;
  const int N    = rows * cols;

  float* h_in  = (float*)malloc(N * sizeof(float));
  float* h_out = (float*)malloc(N * sizeof(float));
  float* h_ref = (float*)malloc(N * sizeof(float));

  // Random-ish input with a range that stresses numerical stability
  for (int i = 0; i < N; ++i) {
    h_in[i] = ((float)(i % 257) / 256.0f) * 20.0f - 10.0f;
  }

  // CPU reference
  cpu_softmax(h_in, h_ref, rows, cols);

  // GPU
  float* d_in  = NULL;
  float* d_out = NULL;
  cudaMalloc(&d_in,  N * sizeof(float));
  cudaMalloc(&d_out, N * sizeof(float));
  cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

  // One block per row; 256 threads = 8 warps per block
  const int THREADS = 256;
  online_softmax<<<rows, THREADS>>>(d_in, d_out, cols);
  cudaDeviceSynchronize();

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    return EXIT_FAILURE;
  }

  cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

  // Validate
  float max_err = 0.0f;
  for (int i = 0; i < N; ++i) {
    max_err = fmaxf(max_err, fabsf(h_out[i] - h_ref[i]));
  }

  printf("Max absolute errpr vs CPU reference: %e\n", max_err);
  printf("Result: %s\n", max_err < 1e-5f ? "PASS" : "FAIL");

  cudaFree(d_in);
  cudaFree(d_out);

  free(h_in);
  free(h_out);
  free(h_ref);

  return 0;
}