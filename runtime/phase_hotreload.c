#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "phase_hotreload.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) && defined(__SSE4_2__)
#include <nmmintrin.h>
#define PHASE_HR_HW_CRC32C_X86 1
#elif (defined(__aarch64__) || defined(__arm64__)) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#define PHASE_HR_HW_CRC32C_ARM64 1
#endif

#if defined(__APPLE__) && defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PHASE_HR_MACOS_ASAN 1
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <sanitizer/asan_interface.h>
#endif
#endif

/* Compile-time exact ABI layout assertions (must match Phase LLVM IR emission!) */
_Static_assert(sizeof(PhaseAbiFieldDesc) == 24, "PhaseAbiFieldDesc must be 24 bytes");
_Static_assert(offsetof(PhaseAbiFieldDesc, name) == 0, "offset name");
_Static_assert(offsetof(PhaseAbiFieldDesc, offset) == 8, "offset offset");
_Static_assert(offsetof(PhaseAbiFieldDesc, size) == 12, "offset size");
_Static_assert(offsetof(PhaseAbiFieldDesc, align) == 16, "offset align");
_Static_assert(offsetof(PhaseAbiFieldDesc, type_tag) == 20, "offset type_tag");

_Static_assert(sizeof(PhaseAbiManifest) == 72, "PhaseAbiManifest must be 72 bytes");
_Static_assert(offsetof(PhaseAbiManifest, magic) == 0, "offset magic");
_Static_assert(offsetof(PhaseAbiManifest, abi_version) == 4, "offset abi_version");
_Static_assert(offsetof(PhaseAbiManifest, world_size) == 8, "offset world_size");
_Static_assert(offsetof(PhaseAbiManifest, world_align) == 12, "offset world_align");
_Static_assert(offsetof(PhaseAbiManifest, region_cacheline_align) == 16, "offset region_align");
_Static_assert(offsetof(PhaseAbiManifest, field_count) == 20, "offset field_count");
_Static_assert(offsetof(PhaseAbiManifest, fn_sig_hash) == 24, "offset fn_sig_hash");
_Static_assert(offsetof(PhaseAbiManifest, layout_crc32c) == 32, "offset crc32c");
_Static_assert(offsetof(PhaseAbiManifest, layout_sha256) == 36, "offset sha256");

_Static_assert(sizeof(PhasePluginDescriptor) == 104, "PhasePluginDescriptor must be 104 bytes");
_Static_assert(offsetof(PhasePluginDescriptor, abi) == 0, "offset abi");
_Static_assert(offsetof(PhasePluginDescriptor, fields) == 72, "offset fields");
_Static_assert(offsetof(PhasePluginDescriptor, plugin_version) == 80, "offset plugin_version");
_Static_assert(offsetof(PhasePluginDescriptor, plugin_name) == 88, "offset plugin_name");
_Static_assert(offsetof(PhasePluginDescriptor, step_fn) == 96, "offset step_fn");

_Static_assert(PHASE_HOTRELOAD_MAX_HANDLES == 64u, "free bitmap assumes 64 handles");

#define PHASE_HR_FIELD_HT_EMPTY  0xFFFFu
#define PHASE_HR_READER_STRIPES  8u

static inline void hr_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    sched_yield();
#endif
}

/* ============================================================================
 * Atomic Allocation Tracking
 * ============================================================================ */

static _Atomic int64_t g_hr_live_allocs = 0;
static _Atomic int64_t g_hr_live_bytes  = 0;

int64_t phase_hotreload_live_allocs(void) {
    return atomic_load_explicit(&g_hr_live_allocs, memory_order_acquire);
}

int64_t phase_hotreload_live_bytes(void) {
    return atomic_load_explicit(&g_hr_live_bytes, memory_order_acquire);
}

static void *hr_alloc(size_t bytes) {
    size_t req = bytes ? bytes : 1u;
    void *p = calloc(1u, req);
    if (!p) return NULL;
    atomic_fetch_add_explicit(&g_hr_live_allocs, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_hr_live_bytes, (int64_t)req, memory_order_relaxed);
    return p;
}

static void hr_free(void *ptr, size_t bytes) {
    if (!ptr) return;
    size_t req = bytes ? bytes : 1u;
    free(ptr);
    atomic_fetch_sub_explicit(&g_hr_live_allocs, 1, memory_order_relaxed);
    atomic_fetch_sub_explicit(&g_hr_live_bytes, (int64_t)req, memory_order_relaxed);
}

static double hr_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

/* ============================================================================
 * Built-in FIPS 180-4 SHA-256 + Hardware/Table Castagnoli CRC-32C + FNV-1a 64
 * ============================================================================ */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} PhaseSha256Ctx;

static const uint32_t kPhaseSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t sha_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(PhaseSha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4 + 0] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = sha_rotr32(w[i - 15], 7) ^ sha_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr32(w[i - 2], 17) ^ sha_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = sha_rotr32(e, 6) ^ sha_rotr32(e, 11) ^ sha_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kPhaseSha256K[i] + w[i];
        uint32_t S0 = sha_rotr32(a, 2) ^ sha_rotr32(a, 13) ^ sha_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(PhaseSha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void sha256_update(PhaseSha256Ctx *ctx, const uint8_t *data, size_t len) {
    if (!data || len == 0) return;
    ctx->bitlen += (uint64_t)len * 8ULL;
    size_t i = 0;
    if (ctx->buflen > 0) {
        size_t take = 64u - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, data, take);
        ctx->buflen += take;
        i += take;
        if (ctx->buflen == 64u) {
            sha256_transform(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
    while (i + 64u <= len) {
        sha256_transform(ctx, data + i);
        i += 64u;
    }
    if (i < len) {
        size_t rem = len - i;
        memcpy(ctx->buf, data + i, rem);
        ctx->buflen = rem;
    }
}

static void sha256_final(PhaseSha256Ctx *ctx, uint8_t out[32]) {
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        memset(ctx->buf + ctx->buflen, 0, 64u - ctx->buflen);
        sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    memset(ctx->buf + ctx->buflen, 0, 56u - ctx->buflen);
    uint64_t bits = ctx->bitlen;
    for (int i = 0; i < 8; ++i) {
        ctx->buf[63 - i] = (uint8_t)(bits & 0xFFu);
        bits >>= 8;
    }
    sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)((ctx->state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
}

#if !defined(PHASE_HR_HW_CRC32C_X86) && !defined(PHASE_HR_HW_CRC32C_ARM64)
static uint32_t g_crc32c_table[256];
static pthread_once_t g_crc32c_once = PTHREAD_ONCE_INIT;
static _Atomic int g_crc32c_ready = 0;

static void init_crc32c_table(void) {
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(c & 1u);
            c = (c >> 1) ^ (0x82F63B78u & mask);
        }
        g_crc32c_table[i] = c;
    }
    atomic_store_explicit(&g_crc32c_ready, 1, memory_order_release);
}
#endif

uint32_t phase_hotreload_crc32c(uint32_t crc, const uint8_t *data, size_t len) {
    if (!data || len == 0u) return crc;
#if defined(PHASE_HR_HW_CRC32C_X86)
    size_t i = 0;
    uint64_t crc64 = (uint64_t)crc;
    while (i + 8u <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc64 = _mm_crc32_u64(crc64, v);
        i += 8u;
    }
    crc = (uint32_t)crc64;
    while (i < len) {
        crc = _mm_crc32_u8(crc, data[i]);
        ++i;
    }
    return crc;
#elif defined(PHASE_HR_HW_CRC32C_ARM64)
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc = __crc32cd(crc, v);
        i += 8u;
    }
    while (i < len) {
        crc = __crc32cb(crc, data[i]);
        ++i;
    }
    return crc;
#else
    if (__builtin_expect(!atomic_load_explicit(&g_crc32c_ready, memory_order_acquire), 0)) {
        pthread_once(&g_crc32c_once, init_crc32c_table);
    }
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ g_crc32c_table[(crc ^ data[i]) & 0xFFu];
    }
    return crc;
#endif
}

void phase_hotreload_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]) {
    if (!out_digest) return;
    PhaseSha256Ctx ctx;
    sha256_init(&ctx);
    if (data && len > 0u) {
        sha256_update(&ctx, data, len);
    }
    sha256_final(&ctx, out_digest);
}

static inline uint64_t fnv1a64_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t phase_hotreload_fnv1a64(const void *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    if (!data || len == 0u) return h;
    return fnv1a64_update(h, data, len);
}

/* ============================================================================
 * Two-Layer Structural ABI Manifest Computation, Fast Schema Hash & Verification
 * ============================================================================ */

static inline void put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void put_u64_le(uint8_t *dst, uint64_t v) {
    put_u32_le(dst, (uint32_t)(v & 0xFFFFFFFFULL));
    put_u32_le(dst + 4, (uint32_t)(v >> 32));
}

static void pack_manifest_header(uint8_t hdr[42], const PhaseAbiManifest *m, uint32_t field_count) {
    static const uint8_t domain_tag[10] = { 'P', 'H', 'A', 'S', 'E', '_', 'A', 'B', 'I', '2' };
    memcpy(hdr, domain_tag, 10u);
    put_u32_le(hdr + 10, m->magic);
    put_u32_le(hdr + 14, m->abi_version);
    put_u32_le(hdr + 18, m->world_size);
    put_u32_le(hdr + 22, m->world_align);
    put_u32_le(hdr + 26, m->region_cacheline_align);
    put_u32_le(hdr + 30, field_count);
    put_u64_le(hdr + 34, m->fn_sig_hash);
}

uint64_t phase_hotreload_schema_hash(
    const PhaseAbiManifest *m,
    const PhaseAbiFieldDesc *fields,
    uint32_t field_count
) {
    if (!m || !fields || field_count == 0u || field_count > PHASE_HOTRELOAD_MAX_FIELDS) {
        return 0ULL;
    }
    uint8_t hdr[42];
    pack_manifest_header(hdr, m, field_count);
    uint64_t h = fnv1a64_update(0xcbf29ce484222325ULL, hdr, sizeof(hdr));
    for (uint32_t i = 0; i < field_count; ++i) {
        const char *name = fields[i].name;
        if (!name) return 0ULL;
        size_t nlen = strnlen(name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        if (nlen == 0u || nlen > PHASE_HOTRELOAD_MAX_NAME) return 0ULL;
        uint8_t len_le[4];
        put_u32_le(len_le, (uint32_t)nlen);
        h = fnv1a64_update(h, len_le, 4u);
        h = fnv1a64_update(h, name, nlen);
        uint8_t meta[16];
        put_u32_le(meta + 0,  fields[i].offset);
        put_u32_le(meta + 4,  fields[i].size);
        put_u32_le(meta + 8,  fields[i].align);
        put_u32_le(meta + 12, fields[i].type_tag);
        h = fnv1a64_update(h, meta, sizeof(meta));
    }
    return (h == 0ULL) ? 1ULL : h;
}

static int32_t compute_manifest_digests(
    const PhaseAbiManifest *m,
    const PhaseAbiFieldDesc *fields,
    uint32_t field_count,
    uint32_t *out_crc,
    uint8_t out_sha[32]
) {
    if (!m || !fields || field_count == 0 || field_count > PHASE_HOTRELOAD_MAX_FIELDS) {
        return PHASE_HR_ERR_BAD_FIELDS;
    }

    PhaseSha256Ctx sha;
    sha256_init(&sha);
    uint32_t crc = 0xFFFFFFFFu;

    uint8_t hdr[42];
    pack_manifest_header(hdr, m, field_count);
    sha256_update(&sha, hdr, sizeof(hdr));
    crc = phase_hotreload_crc32c(crc, hdr, sizeof(hdr));

    for (uint32_t i = 0; i < field_count; ++i) {
        const char *name = fields[i].name;
        if (!name) return PHASE_HR_ERR_BAD_FIELDS;
        size_t nlen = strnlen(name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        if (nlen == 0 || nlen > PHASE_HOTRELOAD_MAX_NAME) {
            return PHASE_HR_ERR_BAD_FIELDS;
        }
        uint8_t len_le[4];
        put_u32_le(len_le, (uint32_t)nlen);
        sha256_update(&sha, len_le, 4u);
        crc = phase_hotreload_crc32c(crc, len_le, 4u);

        sha256_update(&sha, (const uint8_t *)name, nlen);
        crc = phase_hotreload_crc32c(crc, (const uint8_t *)name, nlen);

        uint8_t meta[16];
        put_u32_le(meta + 0,  fields[i].offset);
        put_u32_le(meta + 4,  fields[i].size);
        put_u32_le(meta + 8,  fields[i].align);
        put_u32_le(meta + 12, fields[i].type_tag);
        sha256_update(&sha, meta, sizeof(meta));
        crc = phase_hotreload_crc32c(crc, meta, sizeof(meta));
    }

    *out_crc = ~crc;
    sha256_final(&sha, out_sha);
    return PHASE_HR_OK;
}

int32_t phase_hotreload_finalize_manifest(
    PhaseAbiManifest *m,
    const PhaseAbiFieldDesc *fields,
    uint32_t field_count
) {
    if (!m) return PHASE_HR_ERR_INVALID_ARG;
    m->field_count = field_count;
    m->_pad = 0;
    return compute_manifest_digests(m, fields, field_count, &m->layout_crc32c, m->layout_sha256);
}

int32_t phase_hotreload_verify_descriptor(
    const PhaseAbiManifest *host_abi,
    const PhaseAbiFieldDesc *host_fields,
    const PhasePluginDescriptor *desc
) {
    if (!host_abi || !host_fields) return PHASE_HR_ERR_INVALID_ARG;
    if (!desc) return PHASE_HR_ERR_NULL_DESC;
    if (!desc->step_fn) return PHASE_HR_ERR_NULL_FN;
    if (desc->abi.magic != PHASE_HOTRELOAD_MAGIC) return PHASE_HR_ERR_BAD_MAGIC;
    if (desc->abi.abi_version != PHASE_HOTRELOAD_ABI_VERSION) return PHASE_HR_ERR_BAD_VERSION;
    if (!desc->fields || desc->abi.field_count == 0 || desc->abi.field_count > PHASE_HOTRELOAD_MAX_FIELDS) {
        return PHASE_HR_ERR_BAD_FIELDS;
    }

    /* Layer 1: Independently recompute CRC-32C + SHA-256 directly over the plugin's
     * OWN exported fields[] table — catches forged/copied/tampered hashes BEFORE trusting abi! */
    uint32_t rec_crc = 0;
    uint8_t  rec_sha[32];
    int32_t rc = compute_manifest_digests(&desc->abi, desc->fields, desc->abi.field_count, &rec_crc, rec_sha);
    if (rc != PHASE_HR_OK) return rc;
    if (rec_crc != desc->abi.layout_crc32c || memcmp(rec_sha, desc->abi.layout_sha256, 32u) != 0) {
        return PHASE_HR_ERR_FORGED_HASH;
    }

    /* Layer 2: Verify exact host ABI parity (layout, alignment, signature, digests, and every field!) */
    if (desc->abi.world_size != host_abi->world_size || desc->abi.world_align != host_abi->world_align) {
        return PHASE_HR_ERR_LAYOUT_DRIFT;
    }
    if (desc->abi.region_cacheline_align != host_abi->region_cacheline_align) {
        return PHASE_HR_ERR_ALIGN_DRIFT;
    }
    if (desc->abi.fn_sig_hash != host_abi->fn_sig_hash) {
        return PHASE_HR_ERR_SIG_MISMATCH;
    }
    if (desc->abi.field_count != host_abi->field_count ||
        desc->abi.layout_crc32c != host_abi->layout_crc32c ||
        memcmp(desc->abi.layout_sha256, host_abi->layout_sha256, 32u) != 0) {
        return PHASE_HR_ERR_DIGEST_MISMATCH;
    }

    for (uint32_t i = 0; i < host_abi->field_count; ++i) {
        const PhaseAbiFieldDesc *hf = &host_fields[i];
        const PhaseAbiFieldDesc *pf = &desc->fields[i];
        if (pf->offset != hf->offset ||
            pf->size != hf->size ||
            pf->align != hf->align ||
            pf->type_tag != hf->type_tag) {
            return PHASE_HR_ERR_FIELD_MISMATCH;
        }
        if (!hf->name || !pf->name) {
            return PHASE_HR_ERR_BAD_FIELDS;
        }
        size_t hlen = strnlen(hf->name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        size_t plen = strnlen(pf->name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        if (hlen == 0u || hlen > PHASE_HOTRELOAD_MAX_NAME || plen == 0u || plen > PHASE_HOTRELOAD_MAX_NAME) {
            return PHASE_HR_ERR_BAD_FIELDS;
        }
        if (hlen != plen || memcmp(hf->name, pf->name, hlen) != 0) {
            return PHASE_HR_ERR_FIELD_MISMATCH;
        }
    }

    return PHASE_HR_OK;
}

/* ============================================================================
 * Immutable Single-Slab Host Schema with O(1) Open-Addressing Field Hash Index
 * ============================================================================ */

typedef struct PhaseHostSchema {
    _Atomic uint32_t        refcount;
    size_t                  total_bytes;
    PhaseAbiManifest        abi;
    uint64_t                schema_hash;
    uint32_t                field_count;
    uint32_t                ht_mask;
    PhaseAbiFieldDesc      *fields;
    uint64_t               *name_hashes;
    uint32_t               *name_lens;
    uint16_t               *ht_slots;
    char                   *name_blob;
    struct PhaseHostSchema *next_retired;
} PhaseHostSchema;

static inline size_t hr_align_up(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static uint32_t hr_next_pow2_u32(uint32_t v) {
    uint32_t p = 8u;
    while (p < v && p < 1024u) p <<= 1;
    return p;
}

static inline void hr_schema_retain(PhaseHostSchema *s) {
    if (s) {
        atomic_fetch_add_explicit(&s->refcount, 1u, memory_order_relaxed);
    }
}

static inline void hr_schema_release(PhaseHostSchema *s) {
    if (!s) return;
    if (atomic_fetch_sub_explicit(&s->refcount, 1u, memory_order_acq_rel) == 1u) {
        hr_free(s, s->total_bytes);
    }
}

static int32_t hr_schema_create(
    const PhaseAbiFieldDesc *host_fields,
    uint32_t field_count,
    uint32_t world_size,
    uint32_t world_align,
    uint32_t region_align,
    uint64_t fn_sig_hash,
    PhaseHostSchema **out_schema
) {
    *out_schema = NULL;
    size_t blob_bytes = 0;
    uint32_t lens_tmp[PHASE_HOTRELOAD_MAX_FIELDS];

    for (uint32_t i = 0; i < field_count; ++i) {
        if (!host_fields[i].name) return PHASE_HR_ERR_BAD_FIELDS;
        size_t nlen = strnlen(host_fields[i].name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        if (nlen == 0u || nlen > PHASE_HOTRELOAD_MAX_NAME) return PHASE_HR_ERR_BAD_FIELDS;
        lens_tmp[i] = (uint32_t)nlen;
        blob_bytes += nlen + 1u;
    }

    /* Power-of-two open-addressing hash table at <= 50% load factor */
    uint32_t ht_cap = hr_next_pow2_u32(field_count * 2u);

    size_t off = hr_align_up(sizeof(PhaseHostSchema), _Alignof(PhaseAbiFieldDesc));
    size_t fields_off = off;
    off = hr_align_up(off + (size_t)field_count * sizeof(PhaseAbiFieldDesc), _Alignof(uint64_t));
    size_t hashes_off = off;
    off = hr_align_up(off + (size_t)field_count * sizeof(uint64_t), _Alignof(uint32_t));
    size_t lens_off = off;
    off = hr_align_up(off + (size_t)field_count * sizeof(uint32_t), _Alignof(uint16_t));
    size_t ht_off = off;
    off += (size_t)ht_cap * sizeof(uint16_t);
    size_t blob_off = off;
    size_t total_bytes = blob_off + blob_bytes;

    uint8_t *slab = (uint8_t *)hr_alloc(total_bytes);
    if (!slab) return PHASE_HR_ERR_OOM;

    PhaseHostSchema *s = (PhaseHostSchema *)slab;
    atomic_init(&s->refcount, 1u);
    s->total_bytes = total_bytes;
    s->field_count = field_count;
    s->ht_mask = ht_cap - 1u;
    s->fields = (PhaseAbiFieldDesc *)(slab + fields_off);
    s->name_hashes = (uint64_t *)(slab + hashes_off);
    s->name_lens = (uint32_t *)(slab + lens_off);
    s->ht_slots = (uint16_t *)(slab + ht_off);
    s->name_blob = (char *)(slab + blob_off);

    for (uint32_t i = 0; i < ht_cap; ++i) {
        s->ht_slots[i] = PHASE_HR_FIELD_HT_EMPTY;
    }

    char *dst_name = s->name_blob;
    for (uint32_t i = 0; i < field_count; ++i) {
        uint32_t nlen = lens_tmp[i];
        memcpy(dst_name, host_fields[i].name, nlen);
        dst_name[nlen] = '\0';
        s->fields[i] = host_fields[i];
        s->fields[i].name = dst_name;
        s->name_lens[i] = nlen;
        uint64_t h = phase_hotreload_fnv1a64(dst_name, nlen);
        s->name_hashes[i] = h;

        /* Insert into open-addressing hash table */
        uint32_t slot_idx = (uint32_t)(h & (uint64_t)s->ht_mask);
        while (s->ht_slots[slot_idx] != PHASE_HR_FIELD_HT_EMPTY) {
            slot_idx = (slot_idx + 1u) & s->ht_mask;
        }
        s->ht_slots[slot_idx] = (uint16_t)i;

        dst_name += (size_t)nlen + 1u;
    }

    memset(&s->abi, 0, sizeof(s->abi));
    s->abi.magic = PHASE_HOTRELOAD_MAGIC;
    s->abi.abi_version = PHASE_HOTRELOAD_ABI_VERSION;
    s->abi.world_size = world_size;
    s->abi.world_align = world_align;
    s->abi.region_cacheline_align = region_align;
    s->abi.fn_sig_hash = fn_sig_hash;

    int32_t mrc = phase_hotreload_finalize_manifest(&s->abi, s->fields, field_count);
    if (mrc != PHASE_HR_OK) {
        hr_free(slab, total_bytes);
        return mrc;
    }
    s->schema_hash = phase_hotreload_schema_hash(&s->abi, s->fields, field_count);
    *out_schema = s;
    return PHASE_HR_OK;
}

static inline const PhaseAbiFieldDesc *hr_schema_lookup_hash(
    const PhaseHostSchema *s,
    const char *name,
    size_t name_len,
    uint64_t hash
) {
    uint32_t mask = s->ht_mask;
    uint32_t idx = (uint32_t)(hash & (uint64_t)mask);
    for (;;) {
        uint16_t fi = s->ht_slots[idx];
        if (fi == PHASE_HR_FIELD_HT_EMPTY) return NULL;
        if (s->name_hashes[fi] == hash &&
            (size_t)s->name_lens[fi] == name_len &&
            memcmp(s->fields[fi].name, name, name_len) == 0) {
            return &s->fields[fi];
        }
        idx = (idx + 1u) & mask;
    }
}

/* ============================================================================
 * Per-Handle Lock-Free Striped-Reader Live Hot-Reload Manager
 *
 * Concurrency & Staging Architecture ([V23-3] + [NEW-V23-HR-1]):
 *   - Every `open()` and `swap()` copies the target dylib into a unique
 *     `O_CREAT | O_EXCL | O_NOFOLLOW` file inside a private `0700` per-process
 *     `mkdtemp()` staging directory (unlinked on `dlclose`/retire). This defeats
 *     both macOS dyld A->B->A path/inode caching and predictable `/tmp` races.
 *   - `step()`, `lookup_field()`, and `migrate_state()` are completely mutex-free
 *     and contention-free across reader threads: each thread increments its own
 *     64B-padded stripe in `reader_stripes[stripe]` (Dekker-ordered against
 *     `active_image`/`active_gen` updates) while reading read-only hot metadata
 *     on a separate cacheline. Re-entrant self-swap/self-close defers retirement
 *     until the outermost `step()` returns so it never deadlocks.
 *   - `swap()` retains the immutable `PhaseHostSchema` with zero heap allocations.
 * ============================================================================ */

typedef struct PhaseLoadedImage {
    _Atomic uint32_t         refcount;
    void                    *dl_handle;
    PhasePluginStepFn        step_fn;
    uint32_t                 plugin_version;
    char                    *staged_tmp_path;
    size_t                   staged_tmp_cap;
    struct PhaseLoadedImage *next_retired;
} PhaseLoadedImage;

typedef struct {
    _Alignas(64) _Atomic uint32_t count;
} PhaseReaderStripe;

typedef struct {
    /* Read-mostly hot cacheline (never written during step()) */
    _Alignas(64) _Atomic uint64_t            active_gen;
    _Atomic uint64_t                         cached_sig_hash;
    _Atomic(PhaseLoadedImage *)              active_image;
    _Atomic(PhaseHostSchema *)               active_schema;
    _Atomic uint64_t                         reload_epoch;
    _Atomic uint32_t                         active_plugin_version;
    _Atomic uint32_t                         has_deferred;

    /* Per-thread cacheline-padded reader stripes (zero cross-thread false sharing) */
    PhaseReaderStripe reader_stripes[PHASE_HR_READER_STRIPES];

    /* Cold management fields (protected by mu) */
    _Alignas(64) pthread_mutex_t mu;
    int               in_use;
    uint64_t          generation;
    PhaseLoadedImage *image;
    PhaseHostSchema  *schema;
    PhaseLoadedImage *deferred_imgs;
    PhaseHostSchema  *deferred_schemas;
    double            last_swap_us;
    int32_t           last_error;

    char  *active_path;
    size_t active_path_cap;
} PhaseHotReloadSlot;

static pthread_mutex_t    g_hr_table_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t    g_hr_dl_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t     g_hr_init_once = PTHREAD_ONCE_INIT;
static _Atomic int        g_hr_inited = 0;
static uint64_t           g_hr_free_mask = 0ULL;
static PhaseHotReloadSlot g_hr_slots[PHASE_HOTRELOAD_MAX_HANDLES];
static _Atomic uint64_t   g_hr_stage_seq = 0;
static _Atomic uint32_t   g_hr_next_stripe = 0;

static _Thread_local uint32_t tl_hr_stripe_plus1 = 0u;
static _Thread_local uint32_t tl_hr_step_depth = 0u;

static inline uint32_t hr_thread_stripe(void) {
    uint32_t s = tl_hr_stripe_plus1;
    if (__builtin_expect(s == 0u, 0)) {
        uint32_t assigned = atomic_fetch_add_explicit(&g_hr_next_stripe, 1u, memory_order_relaxed);
        s = (assigned & (PHASE_HR_READER_STRIPES - 1u)) + 1u;
        tl_hr_stripe_plus1 = s;
    }
    return s - 1u;
}

static pthread_mutex_t    g_hr_tmpdir_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t     g_hr_atexit_once = PTHREAD_ONCE_INIT;
static char               g_hr_stage_dir[512];
static int                g_hr_stage_dir_ok = 0;

static void phase_hr_cleanup_stage_dir(void) {
    pthread_mutex_lock(&g_hr_tmpdir_mu);
    if (g_hr_stage_dir_ok && g_hr_stage_dir[0] != '\0') {
        (void)rmdir(g_hr_stage_dir);
    }
    pthread_mutex_unlock(&g_hr_tmpdir_mu);
}

static void phase_hr_register_atexit(void) {
    (void)atexit(phase_hr_cleanup_stage_dir);
}

/* Retryable private 0700 stage-dir initializer: a transient invalid/unwritable
 * TMPDIR must NEVER permanently brick future open()/swap() calls via pthread_once. */
static int hr_ensure_stage_dir(char out_dir[512]) {
    pthread_mutex_lock(&g_hr_tmpdir_mu);
    if (g_hr_stage_dir_ok && g_hr_stage_dir[0] != '\0') {
        struct stat st;
        if (stat(g_hr_stage_dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            memcpy(out_dir, g_hr_stage_dir, sizeof(g_hr_stage_dir));
            pthread_mutex_unlock(&g_hr_tmpdir_mu);
            return 1;
        }
        g_hr_stage_dir_ok = 0;
        g_hr_stage_dir[0] = '\0';
    }

    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || tmpdir[0] == '\0') tmpdir = "/tmp";
    size_t tlen = strlen(tmpdir);
    while (tlen > 1u && tmpdir[tlen - 1u] == '/') --tlen;
    int n = snprintf(
        g_hr_stage_dir,
        sizeof(g_hr_stage_dir),
        "%.*s/phase_hr_%ld_XXXXXX",
        (int)tlen,
        tmpdir,
        (long)getpid()
    );
    if (n <= 0 || (size_t)n >= sizeof(g_hr_stage_dir) || !mkdtemp(g_hr_stage_dir)) {
        g_hr_stage_dir[0] = '\0';
        g_hr_stage_dir_ok = 0;
        pthread_mutex_unlock(&g_hr_tmpdir_mu);
        return 0;
    }
    (void)chmod(g_hr_stage_dir, 0700);
    g_hr_stage_dir_ok = 1;
    pthread_once(&g_hr_atexit_once, phase_hr_register_atexit);
    memcpy(out_dir, g_hr_stage_dir, sizeof(g_hr_stage_dir));
    pthread_mutex_unlock(&g_hr_tmpdir_mu);
    return 1;
}

static void phase_hr_init_table(void) {
    for (size_t i = 0; i < PHASE_HOTRELOAD_MAX_HANDLES; ++i) {
        memset(&g_hr_slots[i], 0, sizeof(g_hr_slots[i]));
        atomic_init(&g_hr_slots[i].active_gen, 0ULL);
        atomic_init(&g_hr_slots[i].cached_sig_hash, 0ULL);
        atomic_init(&g_hr_slots[i].active_image, NULL);
        atomic_init(&g_hr_slots[i].active_schema, NULL);
        atomic_init(&g_hr_slots[i].reload_epoch, 0ULL);
        atomic_init(&g_hr_slots[i].active_plugin_version, 0u);
        atomic_init(&g_hr_slots[i].has_deferred, 0u);
        for (uint32_t s = 0; s < PHASE_HR_READER_STRIPES; ++s) {
            atomic_init(&g_hr_slots[i].reader_stripes[s].count, 0u);
        }
        g_hr_slots[i].generation = 1ULL;
        pthread_mutex_init(&g_hr_slots[i].mu, NULL);
    }
    g_hr_free_mask = ~0ULL;
    atomic_store_explicit(&g_hr_inited, 1, memory_order_release);
}

static inline void hr_ensure_init(void) {
    if (__builtin_expect(!atomic_load_explicit(&g_hr_inited, memory_order_acquire), 0)) {
        pthread_once(&g_hr_init_once, phase_hr_init_table);
    }
}

static inline int64_t hr_encode_handle(size_t idx, uint64_t gen) {
    /* Bit layout: [62:8] generation (55 bits >= 1), [7:0] (idx + 1) in 1..64. Always >= 1. */
    uint64_t g = gen & 0x007FFFFFFFFFFFFFULL;
    if (g == 0ULL) g = 1ULL;
    return (int64_t)((g << 8) | (uint64_t)(idx + 1u));
}

static inline int hr_decode_handle(int64_t handle, size_t *out_idx, uint64_t *out_gen) {
    if (handle < 1) return 0;
    uint64_t raw = (uint64_t)handle;
    uint64_t slot_id = raw & 0xFFULL;
    uint64_t gen = raw >> 8;
    if (slot_id < 1ULL || slot_id > (uint64_t)PHASE_HOTRELOAD_MAX_HANDLES || gen == 0ULL) {
        return 0;
    }
    *out_idx = (size_t)(slot_id - 1ULL);
    *out_gen = gen;
    return 1;
}

static inline int hr_is_pow2_u32(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

static char *hr_dup_str_n(const char *s, size_t n, size_t *out_cap) {
    size_t cap = n + 1u;
    char *copy = (char *)hr_alloc(cap);
    if (!copy) return NULL;
    if (n > 0) memcpy(copy, s, n);
    copy[n] = '\0';
    if (out_cap) *out_cap = cap;
    return copy;
}

static void hr_dlclose_staged(void *dl, const char *staged_path) {
    if (!dl) return;
    /* Serialize dyld image-table iteration + ASan segment unpoisoning + dlclose()
     * against concurrent dlopen() calls (prevents ASan/TSan Mach-O race). */
    pthread_mutex_lock(&g_hr_dl_mu);
#ifdef PHASE_HR_MACOS_ASAN
    /* Apple Clang macOS ASan's ___asan_unregister_image_globals does not clear
     * stale global redzone shadow bytes on dlclose(), causing false-positive
     * global-buffer-overflow when dyld immediately maps the next staged dylib
     * at the same VA. Unpoison the dying image's mapped segments right before
     * dlclose() so the next dlopen()'s ___asan_register_image_globals starts clean. */
    if (staged_path) {
        const char *slash = strrchr(staged_path, '/');
        const char *needle = slash ? (slash + 1) : staged_path;
        if (needle[0] != '\0') {
            uint32_t count = _dyld_image_count();
            for (uint32_t i = 0; i < count; ++i) {
                const char *img_name = _dyld_get_image_name(i);
                if (!img_name || !strstr(img_name, needle)) continue;
                const struct mach_header_64 *mh =
                    (const struct mach_header_64 *)_dyld_get_image_header(i);
                if (!mh || mh->magic != MH_MAGIC_64) break;
                intptr_t slide = _dyld_get_image_vmaddr_slide(i);
                const uint8_t *cmd_ptr = (const uint8_t *)(mh + 1);
                for (uint32_t c = 0; c < mh->ncmds; ++c) {
                    const struct load_command *lc = (const struct load_command *)cmd_ptr;
                    if (lc->cmd == LC_SEGMENT_64 &&
                        lc->cmdsize >= sizeof(struct segment_command_64)) {
                        const struct segment_command_64 *seg =
                            (const struct segment_command_64 *)lc;
                        if (seg->vmsize > 0 && strcmp(seg->segname, "__PAGEZERO") != 0) {
                            uintptr_t addr = (uintptr_t)((intptr_t)seg->vmaddr + slide);
                            __asan_unpoison_memory_region(
                                (const volatile void *)addr,
                                (size_t)seg->vmsize
                            );
                        }
                    }
                    cmd_ptr += lc->cmdsize;
                }
                break;
            }
        }
    }
#else
    (void)staged_path;
#endif
    dlclose(dl);
    pthread_mutex_unlock(&g_hr_dl_mu);
}

static void hr_image_release(PhaseLoadedImage *img) {
    if (!img) return;
    if (atomic_fetch_sub_explicit(&img->refcount, 1u, memory_order_acq_rel) == 1u) {
        if (img->dl_handle) hr_dlclose_staged(img->dl_handle, img->staged_tmp_path);
        if (img->staged_tmp_path) {
            (void)unlink(img->staged_tmp_path);
            hr_free(img->staged_tmp_path, img->staged_tmp_cap);
        }
        hr_free(img, sizeof(PhaseLoadedImage));
    }
}

static inline void hr_drain_readers(PhaseHotReloadSlot *slot) {
    for (uint32_t s = 0; s < PHASE_HR_READER_STRIPES; ++s) {
        while (atomic_load_explicit(&slot->reader_stripes[s].count, memory_order_seq_cst) != 0u) {
            hr_cpu_relax();
        }
    }
}

static void hr_flush_deferred(PhaseHotReloadSlot *slot) {
    if (tl_hr_step_depth > 0u) return;
    PhaseLoadedImage *imgs = NULL;
    PhaseHostSchema  *schemas = NULL;
    pthread_mutex_lock(&slot->mu);
    imgs = slot->deferred_imgs;
    schemas = slot->deferred_schemas;
    slot->deferred_imgs = NULL;
    slot->deferred_schemas = NULL;
    atomic_store_explicit(&slot->has_deferred, 0u, memory_order_release);
    pthread_mutex_unlock(&slot->mu);

    if (imgs || schemas) {
        hr_drain_readers(slot);
        while (imgs) {
            PhaseLoadedImage *next = imgs->next_retired;
            imgs->next_retired = NULL;
            hr_image_release(imgs);
            imgs = next;
        }
        while (schemas) {
            PhaseHostSchema *next = schemas->next_retired;
            schemas->next_retired = NULL;
            hr_schema_release(schemas);
            schemas = next;
        }
    }
}

static void hr_record_slot_error(size_t slot_idx, uint64_t want_gen, int32_t err) {
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    pthread_mutex_lock(&slot->mu);
    if (slot->in_use && slot->generation == want_gen) {
        slot->last_error = err;
    }
    pthread_mutex_unlock(&slot->mu);
}

/* Always stage a dylib into a unique O_CREAT|O_EXCL|O_NOFOLLOW file inside our private
 * 0700 per-process temp dir so dyld/ld.so never returns a stale cached image on A->B->A
 * swaps and pre-existing predictable /tmp entries cannot hijack or block loading. */
static char *hr_stage_copy_dylib(const char *src_path, size_t *out_cap) {
    char stage_dir[512];
    if (!hr_ensure_stage_dir(stage_dir)) return NULL;

    int in_fd = open(src_path, O_RDONLY);
    if (in_fd < 0) {
        return NULL;
    }
    struct stat st;
    if (fstat(in_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(in_fd);
        return NULL;
    }

    size_t cap = strlen(stage_dir) + 64u;
    char *dst_path = (char *)hr_alloc(cap);
    if (!dst_path) {
        close(in_fd);
        return NULL;
    }

    int out_fd = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        uint64_t seq = atomic_fetch_add_explicit(&g_hr_stage_seq, 1ULL, memory_order_relaxed);
#if defined(__APPLE__)
        uint32_t nonce = arc4random();
        const char *ext = "dylib";
#else
        uint32_t nonce = (uint32_t)(seq * 2654435761u) ^ (uint32_t)getpid();
        const char *ext = "so";
#endif
        snprintf(dst_path, cap, "%s/img_%llu_%08x.%s",
                 stage_dir, (unsigned long long)seq, nonce, ext);
        out_fd = open(dst_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0700);
        if (out_fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (out_fd < 0) {
        close(in_fd);
        hr_free(dst_path, cap);
        return NULL;
    }

    int ok = 1;
    int copied_fast = 0;
#if defined(__linux__)
    if (st.st_size > 0) {
        size_t rem = (size_t)st.st_size;
        copied_fast = 1;
        while (rem > 0u) {
            ssize_t nc = copy_file_range(in_fd, NULL, out_fd, NULL, rem, 0u);
            if (nc > 0) {
                rem -= (size_t)nc;
                continue;
            }
            if (nc == 0) break;
            if (errno == EINTR) continue;
            if (lseek(in_fd, 0, SEEK_SET) == 0 && lseek(out_fd, 0, SEEK_SET) == 0 &&
                ftruncate(out_fd, 0) == 0) {
                copied_fast = 0;
            } else {
                ok = 0;
            }
            break;
        }
    }
#endif

    if (ok && !copied_fast) {
        uint8_t buf[65536];
        for (;;) {
            ssize_t nread = read(in_fd, buf, sizeof(buf));
            if (nread == 0) break;
            if (nread < 0) {
                if (errno == EINTR) continue;
                ok = 0;
                break;
            }
            ssize_t off = 0;
            while (off < nread) {
                ssize_t nw = write(out_fd, buf + off, (size_t)(nread - off));
                if (nw < 0) {
                    if (errno == EINTR) continue;
                    ok = 0;
                    break;
                }
                off += nw;
            }
            if (!ok) break;
        }
    }

    close(in_fd);
    if (close(out_fd) != 0) ok = 0;
    if (!ok) {
        (void)unlink(dst_path);
        hr_free(dst_path, cap);
        return NULL;
    }
    if (out_cap) *out_cap = cap;
    return dst_path;
}

static int32_t hr_load_and_verify_plugin(
    const char *src_path,
    const PhaseAbiManifest *host_abi,
    const PhaseAbiFieldDesc *host_fields,
    PhaseLoadedImage **out_img
) {
    *out_img = NULL;

    size_t staged_cap = 0;
    char *staged_path = hr_stage_copy_dylib(src_path, &staged_cap);
    if (!staged_path) {
        return PHASE_HR_ERR_DLOPEN;
    }

    pthread_mutex_lock(&g_hr_dl_mu);
    void *dl = dlopen(staged_path, RTLD_NOW | RTLD_LOCAL);
    pthread_mutex_unlock(&g_hr_dl_mu);
    if (!dl) {
        (void)unlink(staged_path);
        hr_free(staged_path, staged_cap);
        return PHASE_HR_ERR_DLOPEN;
    }

    void *sym = dlsym(dl, PHASE_PLUGIN_DESCRIBE_SYM);
    if (!sym) {
        hr_dlclose_staged(dl, staged_path);
        (void)unlink(staged_path);
        hr_free(staged_path, staged_cap);
        return PHASE_HR_ERR_NO_SYMBOL;
    }

    PhasePluginDescribeFn describe_fn = NULL;
    memcpy(&describe_fn, &sym, sizeof(describe_fn));
    const PhasePluginDescriptor *desc = describe_fn();

    int32_t vrc = phase_hotreload_verify_descriptor(host_abi, host_fields, desc);
    if (vrc != PHASE_HR_OK) {
        hr_dlclose_staged(dl, staged_path);
        (void)unlink(staged_path);
        hr_free(staged_path, staged_cap);
        return vrc;
    }

    PhaseLoadedImage *img = (PhaseLoadedImage *)hr_alloc(sizeof(PhaseLoadedImage));
    if (!img) {
        hr_dlclose_staged(dl, staged_path);
        (void)unlink(staged_path);
        hr_free(staged_path, staged_cap);
        return PHASE_HR_ERR_OOM;
    }
    atomic_init(&img->refcount, 1u);
    img->dl_handle = dl;
    img->step_fn = desc->step_fn;
    img->plugin_version = desc->plugin_version;
    img->staged_tmp_path = staged_path;
    img->staged_tmp_cap = staged_cap;
    img->next_retired = NULL;
    *out_img = img;
    return PHASE_HR_OK;
}

int64_t phase_hotreload_open(
    const char *path,
    size_t path_len,
    const PhaseAbiFieldDesc *host_fields,
    uint32_t field_count,
    uint32_t world_size,
    uint32_t world_align,
    uint32_t region_align,
    uint64_t fn_sig_hash
) {
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL ||
        !host_fields || field_count == 0 || field_count > PHASE_HOTRELOAD_MAX_FIELDS ||
        world_size == 0u || !hr_is_pow2_u32(world_align) || !hr_is_pow2_u32(region_align) ||
        fn_sig_hash == 0ULL) {
        return (int64_t)PHASE_HR_ERR_INVALID_ARG;
    }
    hr_ensure_init();

    double t0 = hr_now_us();

    size_t path_cap = 0;
    char *path_copy = hr_dup_str_n(path, path_len, &path_cap);
    if (!path_copy) {
        return (int64_t)PHASE_HR_ERR_OOM;
    }

    PhaseHostSchema *schema = NULL;
    int32_t src = hr_schema_create(
        host_fields, field_count, world_size, world_align, region_align, fn_sig_hash, &schema
    );
    if (src != PHASE_HR_OK) {
        hr_free(path_copy, path_cap);
        return (int64_t)src;
    }

    PhaseLoadedImage *img = NULL;
    int32_t lrc = hr_load_and_verify_plugin(path_copy, &schema->abi, schema->fields, &img);
    if (lrc != PHASE_HR_OK) {
        hr_schema_release(schema);
        hr_free(path_copy, path_cap);
        return (int64_t)lrc;
    }

    double elapsed_us = hr_now_us() - t0;

    int64_t out_handle = (int64_t)PHASE_HR_ERR_TABLE_FULL;
    pthread_mutex_lock(&g_hr_table_mu);
    if (g_hr_free_mask != 0ULL) {
        size_t i = (size_t)__builtin_ctzll(g_hr_free_mask);
        g_hr_free_mask &= ~(1ULL << i);
        PhaseHotReloadSlot *slot = &g_hr_slots[i];
        pthread_mutex_lock(&slot->mu);
        uint64_t gen = slot->generation;
        if (gen == 0ULL) gen = 1ULL;
        slot->in_use = 1;
        slot->generation = gen;
        slot->image = img;
        slot->schema = schema;
        slot->last_swap_us = elapsed_us;
        slot->last_error = PHASE_HR_OK;
        slot->active_path = path_copy;
        slot->active_path_cap = path_cap;

        /* Publish lock-free hot fields BEFORE publishing active_gen with release! */
        atomic_store_explicit(&slot->cached_sig_hash, fn_sig_hash, memory_order_relaxed);
        atomic_store_explicit(&slot->active_image, img, memory_order_release);
        atomic_store_explicit(&slot->active_schema, schema, memory_order_release);
        atomic_store_explicit(&slot->active_plugin_version, img->plugin_version, memory_order_release);
        atomic_store_explicit(&slot->reload_epoch, 1ULL, memory_order_release);
        atomic_store_explicit(&slot->active_gen, gen, memory_order_release);

        out_handle = hr_encode_handle(i, gen);
        pthread_mutex_unlock(&slot->mu);
    }
    pthread_mutex_unlock(&g_hr_table_mu);

    if (out_handle < 0) {
        hr_image_release(img);
        hr_schema_release(schema);
        hr_free(path_copy, path_cap);
    }
    return out_handle;
}

int32_t phase_hotreload_swap(
    int64_t handle,
    const char *path,
    size_t path_len
) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return PHASE_HR_ERR_BAD_HANDLE;
    hr_ensure_init();
    if (!path || path_len == 0 || memchr(path, '\0', path_len) != NULL) {
        hr_record_slot_error(slot_idx, want_gen, PHASE_HR_ERR_INVALID_ARG);
        return PHASE_HR_ERR_INVALID_ARG;
    }

    double t0 = hr_now_us();

    size_t new_path_cap = 0;
    char *new_path = hr_dup_str_n(path, path_len, &new_path_cap);
    if (!new_path) {
        hr_record_slot_error(slot_idx, want_gen, PHASE_HR_ERR_OOM);
        return PHASE_HR_ERR_OOM;
    }

    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];

    /* Zero-allocation retain of immutable host schema so staging/dlopen/verify run lock-free */
    pthread_mutex_lock(&slot->mu);
    if (!slot->in_use || slot->generation != want_gen || !slot->schema) {
        pthread_mutex_unlock(&slot->mu);
        hr_free(new_path, new_path_cap);
        return PHASE_HR_ERR_BAD_HANDLE;
    }
    PhaseHostSchema *schema = slot->schema;
    hr_schema_retain(schema);
    pthread_mutex_unlock(&slot->mu);

    PhaseLoadedImage *new_img = NULL;
    int32_t rc = hr_load_and_verify_plugin(new_path, &schema->abi, schema->fields, &new_img);
    hr_schema_release(schema);

    if (rc != PHASE_HR_OK) {
        hr_free(new_path, new_path_cap);
        hr_record_slot_error(slot_idx, want_gen, rc);
        return rc;
    }

    /* Atomic pointer swap under slot->mu (re-checks generation to defeat ABA!) */
    PhaseLoadedImage *old_img = NULL;
    char *old_path = NULL;
    size_t old_path_cap = 0;
    int defer = (tl_hr_step_depth > 0u);

    pthread_mutex_lock(&slot->mu);
    if (!slot->in_use || slot->generation != want_gen) {
        pthread_mutex_unlock(&slot->mu);
        hr_image_release(new_img);
        hr_free(new_path, new_path_cap);
        return PHASE_HR_ERR_BAD_HANDLE;
    }
    old_img = slot->image;
    old_path = slot->active_path;
    old_path_cap = slot->active_path_cap;

    slot->image = new_img;
    slot->active_path = new_path;
    slot->active_path_cap = new_path_cap;
    slot->last_error = PHASE_HR_OK;

    /* seq_cst store pairs with seq_cst reader_stripes fetch_add in step() (Dekker barrier) */
    atomic_store_explicit(&slot->active_image, new_img, memory_order_seq_cst);
    atomic_store_explicit(&slot->active_plugin_version, new_img->plugin_version, memory_order_release);
    atomic_fetch_add_explicit(&slot->reload_epoch, 1ULL, memory_order_release);
    if (defer && old_img) {
        old_img->next_retired = slot->deferred_imgs;
        slot->deferred_imgs = old_img;
        atomic_store_explicit(&slot->has_deferred, 1u, memory_order_release);
        old_img = NULL;
    }
    slot->last_swap_us = hr_now_us() - t0;
    pthread_mutex_unlock(&slot->mu);

    if (old_path) hr_free(old_path, old_path_cap);
    if (old_img) {
        hr_drain_readers(slot);
        hr_image_release(old_img);
    }
    return PHASE_HR_OK;
}

int32_t phase_hotreload_step(
    int64_t handle,
    void *world_ptr,
    uint64_t expected_sig_hash,
    float dt,
    uint64_t frame_id
) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (__builtin_expect(!hr_decode_handle(handle, &slot_idx, &want_gen), 0)) {
        return PHASE_HR_ERR_BAD_HANDLE;
    }
    hr_ensure_init();
    if (__builtin_expect(!world_ptr, 0)) {
        hr_record_slot_error(slot_idx, want_gen, PHASE_HR_ERR_INVALID_ARG);
        return PHASE_HR_ERR_INVALID_ARG;
    }

    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    uint32_t stripe = hr_thread_stripe();

    /* Lock-free cacheline-striped reader section (0 mutexes, 0 cross-thread contention) */
    atomic_fetch_add_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_seq_cst);
    uint64_t cur_gen = atomic_load_explicit(&slot->active_gen, memory_order_acquire);
    PhaseLoadedImage *img = atomic_load_explicit(&slot->active_image, memory_order_acquire);
    uint64_t sig_hash = atomic_load_explicit(&slot->cached_sig_hash, memory_order_relaxed);

    if (__builtin_expect(cur_gen != want_gen || !img || !img->step_fn, 0)) {
        atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
        return PHASE_HR_ERR_BAD_HANDLE;
    }
    /* [V23-4]: Reject `expected_sig_hash == 0` wildcard bypass! */
    if (__builtin_expect(expected_sig_hash == 0ULL || expected_sig_hash != sig_hash, 0)) {
        atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
        hr_record_slot_error(slot_idx, want_gen, PHASE_HR_ERR_TYPE_MISMATCH);
        return PHASE_HR_ERR_TYPE_MISMATCH;
    }

    tl_hr_step_depth++;
    img->step_fn(world_ptr, dt, frame_id);
    tl_hr_step_depth--;

    atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);

    if (__builtin_expect(
            tl_hr_step_depth == 0u &&
            atomic_load_explicit(&slot->has_deferred, memory_order_acquire) != 0u,
            0)) {
        hr_flush_deferred(slot);
    }
    return PHASE_HR_OK;
}

int32_t phase_hotreload_close(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return PHASE_HR_ERR_BAD_HANDLE;
    hr_ensure_init();

    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];

    PhaseLoadedImage *old_img = NULL;
    PhaseHostSchema  *old_schema = NULL;
    char *old_path = NULL;
    size_t old_path_cap = 0;
    int defer = (tl_hr_step_depth > 0u);

    pthread_mutex_lock(&g_hr_table_mu);
    pthread_mutex_lock(&slot->mu);
    if (!slot->in_use || slot->generation != want_gen) {
        pthread_mutex_unlock(&slot->mu);
        pthread_mutex_unlock(&g_hr_table_mu);
        return PHASE_HR_ERR_BAD_HANDLE;
    }
    old_img = slot->image;
    old_schema = slot->schema;
    old_path = slot->active_path;
    old_path_cap = slot->active_path_cap;

    slot->in_use = 0;
    slot->generation = ((slot->generation + 1ULL) & 0x007FFFFFFFFFFFFFULL);
    if (slot->generation == 0ULL) slot->generation = 1ULL;
    slot->image = NULL;
    slot->schema = NULL;
    slot->last_swap_us = 0.0;
    slot->last_error = 0;
    slot->active_path = NULL;
    slot->active_path_cap = 0;

    atomic_store_explicit(&slot->active_gen, 0ULL, memory_order_seq_cst);
    atomic_store_explicit(&slot->active_image, NULL, memory_order_seq_cst);
    atomic_store_explicit(&slot->active_schema, NULL, memory_order_seq_cst);
    atomic_store_explicit(&slot->reload_epoch, 0ULL, memory_order_release);
    atomic_store_explicit(&slot->active_plugin_version, 0u, memory_order_release);

    if (defer) {
        if (old_img) {
            old_img->next_retired = slot->deferred_imgs;
            slot->deferred_imgs = old_img;
            old_img = NULL;
        }
        if (old_schema) {
            old_schema->next_retired = slot->deferred_schemas;
            slot->deferred_schemas = old_schema;
            old_schema = NULL;
        }
        atomic_store_explicit(&slot->has_deferred, 1u, memory_order_release);
    } else {
        hr_drain_readers(slot);
    }
    g_hr_free_mask |= (1ULL << slot_idx);
    pthread_mutex_unlock(&slot->mu);
    pthread_mutex_unlock(&g_hr_table_mu);

    if (old_path) hr_free(old_path, old_path_cap);
    if (old_img) hr_image_release(old_img);
    if (old_schema) hr_schema_release(old_schema);
    if (!defer && atomic_load_explicit(&slot->has_deferred, memory_order_acquire) != 0u) {
        hr_flush_deferred(slot);
    }
    return PHASE_HR_OK;
}

/* ============================================================================
 * O(1) Hash-Indexed Field Lookup & Zero-Allocation State Migration
 * ============================================================================ */

int32_t phase_hotreload_lookup_field(
    int64_t handle,
    const char *field_name,
    size_t field_name_len,
    PhaseAbiFieldDesc *out_field
) {
    if (!field_name || field_name_len == 0u || field_name_len > PHASE_HOTRELOAD_MAX_NAME || !out_field) {
        return PHASE_HR_ERR_INVALID_ARG;
    }
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return PHASE_HR_ERR_BAD_HANDLE;
    hr_ensure_init();

    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    uint32_t stripe = hr_thread_stripe();
    atomic_fetch_add_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_seq_cst);
    uint64_t cur_gen = atomic_load_explicit(&slot->active_gen, memory_order_acquire);
    PhaseHostSchema *schema = atomic_load_explicit(&slot->active_schema, memory_order_acquire);
    if (__builtin_expect(cur_gen != want_gen || !schema, 0)) {
        atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
        return PHASE_HR_ERR_BAD_HANDLE;
    }

    uint64_t h = phase_hotreload_fnv1a64(field_name, field_name_len);
    const PhaseAbiFieldDesc *f = hr_schema_lookup_hash(schema, field_name, field_name_len, h);
    int32_t rc = PHASE_HR_ERR_FIELD_MISMATCH;
    if (f) {
        *out_field = *f;
        rc = PHASE_HR_OK;
    }
    atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
    return rc;
}

int32_t phase_hotreload_migrate_state(
    int64_t handle,
    const void *src_buf,
    size_t src_size,
    void *dst_buf,
    size_t dst_size,
    const PhaseAbiFieldDesc *dst_fields,
    uint32_t dst_field_count,
    uint64_t dst_schema_hash
) {
    if (!src_buf || !dst_buf || !dst_fields ||
        dst_field_count == 0u || dst_field_count > PHASE_HOTRELOAD_MAX_FIELDS) {
        return PHASE_HR_ERR_INVALID_ARG;
    }
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return PHASE_HR_ERR_BAD_HANDLE;
    hr_ensure_init();

    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    uint32_t stripe = hr_thread_stripe();
    atomic_fetch_add_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_seq_cst);
    uint64_t cur_gen = atomic_load_explicit(&slot->active_gen, memory_order_acquire);
    PhaseHostSchema *schema = atomic_load_explicit(&slot->active_schema, memory_order_acquire);
    if (__builtin_expect(cur_gen != want_gen || !schema, 0)) {
        atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
        return PHASE_HR_ERR_BAD_HANDLE;
    }

    /* O(1) Fast Path: identical 64-bit FNV-1a schema hash + matching buffer size */
    if (dst_schema_hash != 0ULL && dst_schema_hash == schema->schema_hash && src_size == dst_size) {
        if (src_buf != dst_buf && src_size > 0u) {
            memcpy(dst_buf, src_buf, src_size);
        }
        atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
        return (int32_t)dst_field_count;
    }

    /* O(F) Zero-Allocation Remap Path using O(1) open-addressing field hash index */
    const uint8_t *src_bytes = (const uint8_t *)src_buf;
    uint8_t *dst_bytes = (uint8_t *)dst_buf;
    int32_t migrated = 0;

    for (uint32_t d = 0; d < dst_field_count; ++d) {
        const PhaseAbiFieldDesc *df = &dst_fields[d];
        if (!df->name) {
            atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
            return PHASE_HR_ERR_BAD_FIELDS;
        }
        size_t nlen = strnlen(df->name, PHASE_HOTRELOAD_MAX_NAME + 1u);
        if (nlen == 0u || nlen > PHASE_HOTRELOAD_MAX_NAME) {
            atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
            return PHASE_HR_ERR_BAD_FIELDS;
        }
        uint64_t h = phase_hotreload_fnv1a64(df->name, nlen);
        const PhaseAbiFieldDesc *sf = hr_schema_lookup_hash(schema, df->name, nlen, h);
        if (!sf) continue;
        if (sf->size != df->size || sf->type_tag != df->type_tag) continue;
        if ((size_t)sf->offset + (size_t)sf->size > src_size ||
            (size_t)df->offset + (size_t)df->size > dst_size) {
            continue;
        }
        if (df->size > 0u) {
            memmove(dst_bytes + df->offset, src_bytes + sf->offset, df->size);
        }
        migrated++;
    }

    atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
    return migrated;
}

/* ============================================================================
 * Inspection Helpers
 * ============================================================================ */

uint64_t phase_hotreload_epoch(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return 0ULL;
    hr_ensure_init();
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    if (atomic_load_explicit(&slot->active_gen, memory_order_acquire) != want_gen) return 0ULL;
    return atomic_load_explicit(&slot->reload_epoch, memory_order_acquire);
}

double phase_hotreload_last_swap_us(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return -1.0;
    hr_ensure_init();
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    pthread_mutex_lock(&slot->mu);
    double us = (slot->in_use && slot->generation == want_gen) ? slot->last_swap_us : -1.0;
    pthread_mutex_unlock(&slot->mu);
    return us;
}

int32_t phase_hotreload_last_error(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return PHASE_HR_ERR_BAD_HANDLE;
    hr_ensure_init();
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    pthread_mutex_lock(&slot->mu);
    int32_t e = (slot->in_use && slot->generation == want_gen) ? slot->last_error : PHASE_HR_ERR_BAD_HANDLE;
    pthread_mutex_unlock(&slot->mu);
    return e;
}

uint32_t phase_hotreload_plugin_version(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return 0u;
    hr_ensure_init();
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    if (atomic_load_explicit(&slot->active_gen, memory_order_acquire) != want_gen) return 0u;
    return atomic_load_explicit(&slot->active_plugin_version, memory_order_acquire);
}

uint64_t phase_hotreload_handle_schema_hash(int64_t handle) {
    size_t slot_idx = 0;
    uint64_t want_gen = 0;
    if (!hr_decode_handle(handle, &slot_idx, &want_gen)) return 0ULL;
    hr_ensure_init();
    PhaseHotReloadSlot *slot = &g_hr_slots[slot_idx];
    uint32_t stripe = hr_thread_stripe();
    atomic_fetch_add_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_seq_cst);
    uint64_t cur_gen = atomic_load_explicit(&slot->active_gen, memory_order_acquire);
    PhaseHostSchema *schema = atomic_load_explicit(&slot->active_schema, memory_order_acquire);
    uint64_t sh = (cur_gen == want_gen && schema) ? schema->schema_hash : 0ULL;
    atomic_fetch_sub_explicit(&slot->reader_stripes[stripe].count, 1u, memory_order_release);
    return sh;
}
