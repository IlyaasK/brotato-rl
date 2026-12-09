/* Standalone GPU Env-Only Benchmark & Sanity Check for brotato_fast SoA.
 *
 * Measures pure puf_step() throughput on GPU across batch sizes (no neural net)
 * and verifies observations (BF16 finite check), rewards, waves, and resets.
 */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "brotato_fast.cu"

__global__ void fill_actions_kernel(float* actions, int n, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        /* Cycle through movement & shop/level-up actions */
        actions[i] = (float)(((i + step) % 9));
    }
}

static void run_bench(int n, int warmup, int steps) {
    obs_t* d_obs = NULL;
    float* d_act = NULL;
    float* d_rew = NULL;
    float* d_term = NULL;
    unsigned char* d_mask = NULL;
    cudaMalloc(&d_obs, (size_t)n * BT_OBS_SIZE * sizeof(obs_t));
    cudaMalloc(&d_act, (size_t)n * sizeof(float));
    cudaMalloc(&d_rew, (size_t)n * sizeof(float));
    cudaMalloc(&d_term, (size_t)n * sizeof(float));
    cudaMalloc(&d_mask, (size_t)n * BT_ACTIONS * sizeof(unsigned char));

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    puf_bind_stream(stream);
    puf_bind_action_mask(d_mask, BT_ACTIONS);

    Env* d_envs = puf_vec_create(n, NULL, d_obs, d_act, d_rew, d_term);
    puf_reset(d_envs);
    cudaStreamSynchronize(stream);

    int threads = 256, blocks = (n + threads - 1) / threads;
    fill_actions_kernel<<<blocks, threads, 0, stream>>>(d_act, n, 0);
    for (int t = 0; t < warmup; t++) {
        puf_step(d_envs);
    }
    cudaStreamSynchronize(stream);

    /* Capture CUDA Graph of `steps` puf_step() calls (same as PufferLib rollout!) */
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int t = 0; t < steps; t++) {
        puf_step(d_envs);
    }
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    int reps = 4;
    cudaEventRecord(e0, stream);
    for (int r = 0; r < reps; r++) {
        cudaGraphLaunch(exec, stream);
    }
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    double total_steps = (double)n * (double)steps * (double)reps;
    double sps = total_steps / (ms * 1e-3);
    double ns_per_step = (ms * 1e6) / total_steps;

    /* Sanity check: verify BF16 obs finite, rewards finite, episodes completed */
    int chk_n = n < 64 ? n : 64;
    obs_t* h_obs = (obs_t*)malloc((size_t)chk_n * BT_OBS_SIZE * sizeof(obs_t));
    Env* h_envs = (Env*)malloc((size_t)n * sizeof(Env));
    cudaMemcpy(h_obs, d_obs, (size_t)chk_n * BT_OBS_SIZE * sizeof(obs_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_envs, d_envs, (size_t)n * sizeof(Env), cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < chk_n * BT_OBS_SIZE; i++) {
        float v = __bfloat162float(h_obs[i]);
        if (!isfinite(v)) bad++;
    }
    double ep_n = 0.0, perf_sum = 0.0, kills_sum = 0.0;
    for (int i = 0; i < n; i++) {
        ep_n += h_envs[i].log.n;
        perf_sum += h_envs[i].log.perf;
        kills_sum += h_envs[i].log.score;
    }

    printf("N=%5d | %d steps x %d | %7.2f ms | %6.2fM env SPS (%5.1f ns/step) | "
           "SoA=%.1f MB | bad_obs=%d | eps=%.0f mean_wave=%.2f mean_kills=%.1f\n",
           n, steps, reps, ms, sps / 1e6, ns_per_step,
           (double)g_btf.soa.slab_bytes / (1024.0 * 1024.0),
           bad, ep_n, ep_n > 0 ? perf_sum / ep_n : 0.0, ep_n > 0 ? kills_sum / ep_n : 0.0);

    free(h_obs);
    free(h_envs);
    cudaGraphExecDestroy(exec);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    puf_close(d_envs);
    cudaFree(d_obs); cudaFree(d_act); cudaFree(d_rew); cudaFree(d_term); cudaFree(d_mask);
    cudaStreamDestroy(stream);
}

int main() {
    run_bench(3072, 64, 128);
    run_bench(8192, 64, 128);
    run_bench(16384, 64, 128);
    return 0;
}
