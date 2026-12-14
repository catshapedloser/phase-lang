#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>

struct alignas(128) Entity128 {
    float px, py, vx, vy, ax, ay, score;
    uint32_t cold[25];
};
static_assert(sizeof(Entity128) == 128, "Entity128 must be 128B");

struct alignas(128) SlotF64 {
    double val;
    char pad[128 - sizeof(double)];
};

struct SoaCtx {
    float * __restrict px, * __restrict py, * __restrict vx, * __restrict vy;
    const float * __restrict ax, * __restrict ay;
    float * __restrict scores;
    float w[8];
    float bias[2];
    float dt, f_bias;
    std::size_t n, chunks;
    SlotF64 *partials;
};

static void soa_worker(void *raw, std::size_t cid) {
    const auto *ctx = static_cast<const SoaCtx *>(raw);
    const std::size_t base = ctx->n / ctx->chunks;
    const std::size_t rem = ctx->n % ctx->chunks;
    const std::size_t s = cid * base + (cid < rem ? cid : rem);
    const std::size_t e = s + base + (cid < rem ? 1 : 0);
    double acc = 0.0;
    const float dt = ctx->dt, fb = ctx->f_bias;
    const float w0 = ctx->w[0], w1 = ctx->w[1], w2 = ctx->w[2], w3 = ctx->w[3];
    const float w4 = ctx->w[4], w5 = ctx->w[5], w6 = ctx->w[6], w7 = ctx->w[7];
    const float b0 = ctx->bias[0], b1 = ctx->bias[1];
    for (std::size_t i = s; i < e; ++i) {
        float nvx = ctx->vx[i] + (ctx->ax[i] + fb) * dt;
        float nvy = ctx->vy[i] + ctx->ay[i] * dt;
        float npx = ctx->px[i] + nvx * dt;
        float npy = ctx->py[i] + nvy * dt;
        ctx->vx[i] = nvx;
        ctx->vy[i] = nvy;
        ctx->px[i] = npx;
        ctx->py[i] = npy;
        float z0 = w0 * npx + w1 * npy + w2 * nvx + w3 * nvy + b0;
        float z1 = w4 * npx + w5 * npy + w6 * nvx + w7 * nvy + b1;
        float a0 = z0 > 0.0f ? z0 : 0.0f;
        float a1 = z1 > 0.0f ? z1 : 0.0f;
        float sc = a0 + a1;
        ctx->scores[i] = sc;
        acc += static_cast<double>(sc);
    }
    ctx->partials[cid].val = acc;
}

struct AosCtx {
    Entity128 * __restrict ents;
    float w[8];
    float bias[2];
    float dt, f_bias;
    std::size_t n, chunks;
    SlotF64 *partials;
};

static void aos_worker(void *raw, std::size_t cid) {
    const auto *ctx = static_cast<const AosCtx *>(raw);
    const std::size_t base = ctx->n / ctx->chunks;
    const std::size_t rem = ctx->n % ctx->chunks;
    const std::size_t s = cid * base + (cid < rem ? cid : rem);
    const std::size_t e = s + base + (cid < rem ? 1 : 0);
    double acc = 0.0;
    const float dt = ctx->dt, fb = ctx->f_bias;
    const float w0 = ctx->w[0], w1 = ctx->w[1], w2 = ctx->w[2], w3 = ctx->w[3];
    const float w4 = ctx->w[4], w5 = ctx->w[5], w6 = ctx->w[6], w7 = ctx->w[7];
    const float b0 = ctx->bias[0], b1 = ctx->bias[1];
    for (std::size_t i = s; i < e; ++i) {
        Entity128 &ent = ctx->ents[i];
        float nvx = ent.vx + (ent.ax + fb) * dt;
        float nvy = ent.vy + ent.ay * dt;
        float npx = ent.px + nvx * dt;
        float npy = ent.py + nvy * dt;
        ent.vx = nvx;
        ent.vy = nvy;
        ent.px = npx;
        ent.py = npy;
        float z0 = w0 * npx + w1 * npy + w2 * nvx + w3 * nvy + b0;
        float z1 = w4 * npx + w5 * npy + w6 * nvx + w7 * nvy + b1;
        float a0 = z0 > 0.0f ? z0 : 0.0f;
        float a1 = z1 > 0.0f ? z1 : 0.0f;
        float sc = a0 + a1;
        ent.score = sc;
        acc += static_cast<double>(sc);
    }
    ctx->partials[cid].val = acc;
}

int main(int argc, char **argv) {
    const bool is_aos = (argc > 1 && std::strcmp(argv[1], "aos") == 0);
    constexpr std::size_t N = 1000000;
    constexpr std::size_t CHUNKS = 15;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    SlotF64 partials[CHUNKS];
    const float w[8] = {0.5f, -0.25f, 1.0f, 0.25f, -0.5f, 0.75f, -0.25f, 1.5f};
    const float bias[2] = {0.125f, 0.25f};
    const float dt = 0.016f;

    if (is_aos) {
        Entity128 *ents = static_cast<Entity128 *>(std::aligned_alloc(128, N * sizeof(Entity128)));
        std::memset(ents, 0, N * sizeof(Entity128));
        for (std::size_t i = 0; i < N; ++i) {
            ents[i].px = static_cast<float>(i % 256) * 0.25f;
            ents[i].py = static_cast<float>(256 - (i % 256)) * 0.125f;
            ents[i].vx = 0.5f;
            ents[i].vy = -0.25f;
            ents[i].ax = 0.125f;
            ents[i].ay = -0.0625f;
        }
        AosCtx ctx{ents, {}, {}, dt, 0.0f, N, CHUNKS, partials};
        std::memcpy(ctx.w, w, sizeof(w));
        std::memcpy(ctx.bias, bias, sizeof(bias));
        for (int f = 0; f < 5; ++f) dispatch_apply_f(CHUNKS, q, &ctx, aos_worker);
        double chk = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 60; ++f) {
            ctx.f_bias = static_cast<float>(f) * 0.001f;
            dispatch_apply_f(CHUNKS, q, &ctx, aos_worker);
            for (std::size_t c = 0; c < CHUNKS; ++c) chk += partials[c].val;
        }
        auto t1 = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%.6f\n%.6f\n%.6f\n", total_ms / 60.0, total_ms, chk);
        std::free(ents);
    } else {
        auto alloc_f = [](std::size_t n) {
            return static_cast<float *>(std::aligned_alloc(128, n * sizeof(float)));
        };
        float *px = alloc_f(N), *py = alloc_f(N), *vx = alloc_f(N), *vy = alloc_f(N);
        float *ax = alloc_f(N), *ay = alloc_f(N), *sc = alloc_f(N);
        for (std::size_t i = 0; i < N; ++i) {
            px[i] = static_cast<float>(i % 256) * 0.25f;
            py[i] = static_cast<float>(256 - (i % 256)) * 0.125f;
            vx[i] = 0.5f;
            vy[i] = -0.25f;
            ax[i] = 0.125f;
            ay[i] = -0.0625f;
        }
        SoaCtx ctx{px, py, vx, vy, ax, ay, sc, {}, {}, dt, 0.0f, N, CHUNKS, partials};
        std::memcpy(ctx.w, w, sizeof(w));
        std::memcpy(ctx.bias, bias, sizeof(bias));
        for (int f = 0; f < 5; ++f) dispatch_apply_f(CHUNKS, q, &ctx, soa_worker);
        double chk = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < 60; ++f) {
            ctx.f_bias = static_cast<float>(f) * 0.001f;
            dispatch_apply_f(CHUNKS, q, &ctx, soa_worker);
            for (std::size_t c = 0; c < CHUNKS; ++c) chk += partials[c].val;
        }
        auto t1 = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("%.6f\n%.6f\n%.6f\n", total_ms / 60.0, total_ms, chk);
        std::free(px); std::free(py); std::free(vx); std::free(vy);
        std::free(ax); std::free(ay); std::free(sc);
    }
    return 0;
}
