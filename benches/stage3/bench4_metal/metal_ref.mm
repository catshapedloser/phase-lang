#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

struct GemmParams {
    uint32_t M, N, K, has_bias, apply_relu;
};

static NSString *const kRefMetalSrc = @
"#include <metal_stdlib>\n"
"#include <metal_simdgroup_matrix>\n"
"using namespace metal;\n"
"struct GemmParams { uint32_t M, N, K, has_bias, apply_relu; };\n"
"kernel void ref_sgemm_bias_relu(\n"
"    device const float *A [[buffer(0)]],\n"
"    device const float *B [[buffer(1)]],\n"
"    device float *C [[buffer(2)]],\n"
"    device const float *bias [[buffer(3)]],\n"
"    constant GemmParams &p [[buffer(4)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sgid [[simdgroup_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float As[2][32 * 20];\n"
"    threadgroup float Bs[2][16 * 36];\n"
"    const uint32_t row0 = tgid.y * 32u;\n"
"    const uint32_t col0 = tgid.x * 32u;\n"
"    if (row0 >= p.M || col0 >= p.N) return;\n"
"    const uint sg_r = (sgid >> 1) * 16u;\n"
"    const uint sg_c = (sgid & 1u) * 16u;\n"
"    simdgroup_float8x8 acc[2][2];\n"
"    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    const uint a_r = tid >> 2, a_c = (tid & 3u) * 4u;\n"
"    const uint b_r = tid >> 3, b_c = (tid & 7u) * 4u;\n"
"    *(threadgroup float4 *)&As[0][a_r * 20u + a_c] = *(device const float4 *)(A + (size_t)(row0 + a_r) * p.K + a_c);\n"
"    *(threadgroup float4 *)&Bs[0][b_r * 36u + b_c] = *(device const float4 *)(B + (size_t)b_r * p.N + col0 + b_c);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    uint buf = 0u;\n"
"    for (uint32_t k0 = 0u; k0 < p.K; k0 += 16u) {\n"
"        uint32_t nk = k0 + 16u;\n"
"        uint nb = buf ^ 1u;\n"
"        if (nk < p.K) {\n"
"            *(threadgroup float4 *)&As[nb][a_r * 20u + a_c] = *(device const float4 *)(A + (size_t)(row0 + a_r) * p.K + nk + a_c);\n"
"            *(threadgroup float4 *)&Bs[nb][b_r * 36u + b_c] = *(device const float4 *)(B + (size_t)(nk + b_r) * p.N + col0 + b_c);\n"
"        }\n"
"        for (uint ks = 0u; ks < 16u; ks += 8u) {\n"
"            simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
"            simdgroup_load(ma0, &As[buf][(sg_r + 0u) * 20u + ks], 20);\n"
"            simdgroup_load(ma1, &As[buf][(sg_r + 8u) * 20u + ks], 20);\n"
"            simdgroup_load(mb0, &Bs[buf][ks * 36u + sg_c + 0u], 36);\n"
"            simdgroup_load(mb1, &Bs[buf][ks * 36u + sg_c + 8u], 36);\n"
"            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
"            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
"            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
"            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        buf = nb;\n"
"    }\n"
"    threadgroup float *C_tg = &As[0][0];\n"
"    simdgroup_store(acc[0][0], C_tg + (sg_r + 0u) * 32u + sg_c + 0u, 32);\n"
"    simdgroup_store(acc[0][1], C_tg + (sg_r + 0u) * 32u + sg_c + 8u, 32);\n"
"    simdgroup_store(acc[1][0], C_tg + (sg_r + 8u) * 32u + sg_c + 0u, 32);\n"
"    simdgroup_store(acc[1][1], C_tg + (sg_r + 8u) * 32u + sg_c + 8u, 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
"        uint r = idx >> 5, c = idx & 31u;\n"
"        uint32_t gr = row0 + r, gc = col0 + c;\n"
"        float v = C_tg[idx];\n"
"        if (p.has_bias != 0u) v += bias[gc];\n"
"        if (p.apply_relu != 0u && v < 0.0f) v = 0.0f;\n"
"        C[(size_t)gr * p.N + gc] = v;\n"
"    }\n"
"}\n";

int main() {
    @autoreleasepool {
        constexpr uint32_t M = 1024, N = 1024, K = 1024;
        constexpr int WARMUP = 2, ITERS = 40;
        const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));

        auto alloc_page = [&](size_t bytes) -> float * {
            void *p = nullptr;
            size_t rounded = (bytes + ps - 1) & ~(ps - 1);
            if (posix_memalign(&p, ps, rounded) != 0) std::abort();
            return static_cast<float *>(p);
        };
        float *A = alloc_page(M * K * sizeof(float));
        float *B = alloc_page(K * N * sizeof(float));
        float *bias = alloc_page(N * sizeof(float));
        float *C = alloc_page(M * N * sizeof(float));

        for (size_t i = 0; i < M * K; ++i) A[i] = static_cast<float>(i % 17) * 0.03125f - 0.25f;
        for (size_t i = 0; i < K * N; ++i) B[i] = static_cast<float>(i % 13) * 0.03125f - 0.1875f;
        for (size_t j = 0; j < N; ++j) bias[j] = static_cast<float>(j % 9) * 0.125f - 0.5f;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kRefMetalSrc options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"ref_sgemm_bias_relu"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];

        auto wrap = [&](void *ptr, size_t bytes) -> id<MTLBuffer> {
            size_t rounded = (bytes + ps - 1) & ~(ps - 1);
            return [dev newBufferWithBytesNoCopy:ptr length:rounded options:MTLResourceStorageModeShared deallocator:nil];
        };
        id<MTLBuffer> bA = wrap(A, M * K * sizeof(float));
        id<MTLBuffer> bB = wrap(B, K * N * sizeof(float));
        id<MTLBuffer> bC = wrap(C, M * N * sizeof(float));
        id<MTLBuffer> bBias = wrap(bias, N * sizeof(float));
        GemmParams params{M, N, K, 1u, 1u};
        MTLSize tpg = MTLSizeMake(128, 1, 1);
        MTLSize grid = MTLSizeMake(N / 32, M / 32, 1);

        auto dispatch_once = [&]() {
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBuffer:bBias offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        };

        for (int w = 0; w < WARMUP; ++w) dispatch_once();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) dispatch_once();
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(ITERS);

        double chk = 0.0;
        for (size_t idx = 0; idx < M * N; idx += 997) chk += static_cast<double>(C[idx]);
        std::printf("%.6f\n%.6f\n", ms, chk);

        std::free(A); std::free(B); std::free(bias); std::free(C);
    }
    return 0;
}
