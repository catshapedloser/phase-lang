#ifndef PHASE_HOTRELOAD_H
#define PHASE_HOTRELOAD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase v2 Milestone V2.3 — First-Class Native ABI-Hashed Live Hot-Reload
 * (`phasec build --dylib` + `runtime/phase_hotreload.{h,c}`)
 *
 * Security & Correctness Architecture:
 *   - Compiler-reflected `soa table` / `struct` / `region` field layout table
 *     exported via `pthread_once`-initialized `phase_plugin_describe()`.
 *   - Two-layer cryptographic ABI verification (Castagnoli CRC-32C + FIPS 180-4
 *     SHA-256) recomputed independently on the host over the plugin's exported
 *     field table BEFORE invoking any plugin function pointer.
 *   - Catches forged hashes, bad offsets, bad sizes, bad alignments, bad step
 *     signatures, missing symbol, and corrupt Mach-O/ELF images cleanly while
 *     preserving 100% of live `soa table` state in host 128B `region` arenas.
 *   - Lock-free `step()` hot path using Dekker-fenced atomic image acquisition
 *     + refcounted plugin images (invoked completely outside all locks so
 *     re-entrant self-swap/self-close never deadlocks), with `dlopen`/`dlclose`
 *     serialized via a dedicated internal loader mutex.
 *   - Immutable refcounted host schema with O(1) open-addressing hash-indexed
 *     field lookup and 64-bit FNV-1a schema-hash zero-allocation migration.
 * ============================================================================ */

#define PHASE_HOTRELOAD_MAGIC          0x50484142u /* "PHAB" */
#define PHASE_HOTRELOAD_ABI_VERSION    2u
#define PHASE_HOTRELOAD_REGION_ALIGN   128u        /* Apple Silicon L1/L2 cacheline */
#define PHASE_HOTRELOAD_MAX_FIELDS     256u
#define PHASE_HOTRELOAD_MAX_NAME       256u
#define PHASE_HOTRELOAD_MAX_HANDLES    64u

#define PHASE_PLUGIN_DESCRIBE_SYM      "phase_plugin_describe"

/* Deterministic error codes (negative on failure, 0 on success) */
#define PHASE_HR_OK                     0
#define PHASE_HR_ERR_INVALID_ARG       -1
#define PHASE_HR_ERR_OOM               -2
#define PHASE_HR_ERR_DLOPEN            -3
#define PHASE_HR_ERR_NO_SYMBOL         -4
#define PHASE_HR_ERR_NULL_DESC         -5
#define PHASE_HR_ERR_NULL_FN           -6
#define PHASE_HR_ERR_BAD_MAGIC         -7
#define PHASE_HR_ERR_BAD_VERSION       -8
#define PHASE_HR_ERR_BAD_FIELDS        -9
#define PHASE_HR_ERR_FORGED_HASH       -10
#define PHASE_HR_ERR_LAYOUT_DRIFT      -11
#define PHASE_HR_ERR_ALIGN_DRIFT       -12
#define PHASE_HR_ERR_SIG_MISMATCH      -13
#define PHASE_HR_ERR_DIGEST_MISMATCH   -14
#define PHASE_HR_ERR_FIELD_MISMATCH    -15
#define PHASE_HR_ERR_TABLE_FULL        -16
#define PHASE_HR_ERR_BAD_HANDLE        -17
#define PHASE_HR_ERR_TYPE_MISMATCH     -18

/* Exact C-ABI / LLVM-IR matched layout structs (zero implicit compiler padding) */
typedef struct {
    const char *name;      /* byte offset 0  */
    uint32_t    offset;    /* byte offset 8  */
    uint32_t    size;      /* byte offset 12 */
    uint32_t    align;     /* byte offset 16 */
    uint32_t    type_tag;  /* byte offset 20 */
} PhaseAbiFieldDesc;       /* sizeof = 24, align = 8 */

typedef struct {
    uint32_t magic;                  /* byte offset 0  */
    uint32_t abi_version;            /* byte offset 4  */
    uint32_t world_size;             /* byte offset 8  */
    uint32_t world_align;            /* byte offset 12 */
    uint32_t region_cacheline_align; /* byte offset 16 */
    uint32_t field_count;            /* byte offset 20 */
    uint64_t fn_sig_hash;            /* byte offset 24 */
    uint32_t layout_crc32c;          /* byte offset 32 */
    uint8_t  layout_sha256[32];      /* byte offset 36 */
    uint32_t _pad;                   /* byte offset 68 */
} PhaseAbiManifest;                  /* sizeof = 72, align = 8 */

typedef void (*PhasePluginStepFn)(void *world, float dt, uint64_t frame_id);

typedef struct {
    PhaseAbiManifest         abi;            /* byte offset 0   */
    const PhaseAbiFieldDesc *fields;         /* byte offset 72  */
    uint32_t                 plugin_version; /* byte offset 80  */
    uint32_t                 _pad;           /* byte offset 84  */
    const char              *plugin_name;    /* byte offset 88  */
    PhasePluginStepFn        step_fn;        /* byte offset 96  */
} PhasePluginDescriptor;                     /* sizeof = 104, align = 8 */

typedef const PhasePluginDescriptor *(*PhasePluginDescribeFn)(void);

/* Hashing & Manifest Helpers (Built-in FIPS 180-4 SHA-256 + Castagnoli CRC-32C) */
uint32_t phase_hotreload_crc32c(uint32_t init_crc, const uint8_t *data, size_t len);
void     phase_hotreload_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]);
uint64_t phase_hotreload_fnv1a64(const void *data, size_t len);

/* Fast 64-bit FNV-1a schema hash over manifest layout metadata + field table.
 * Returns 0 on invalid input. */
uint64_t phase_hotreload_schema_hash(
    const PhaseAbiManifest *m,
    const PhaseAbiFieldDesc *fields,
    uint32_t field_count
);

/* Compute and fill `layout_crc32c`, `layout_sha256`, and `field_count` on `m`.
 * Returns PHASE_HR_OK on success, negative error code if fields are malformed. */
int32_t phase_hotreload_finalize_manifest(
    PhaseAbiManifest *m,
    const PhaseAbiFieldDesc *fields,
    uint32_t field_count
);

/* Two-layer host-side verification of a plugin descriptor against host ABI + fields. */
int32_t phase_hotreload_verify_descriptor(
    const PhaseAbiManifest *host_abi,
    const PhaseAbiFieldDesc *host_fields,
    const PhasePluginDescriptor *desc
);

/* Atomic leak counters */
int64_t phase_hotreload_live_allocs(void);
int64_t phase_hotreload_live_bytes(void);

/* Native Phase Hot-Reload Runtime API */
int64_t phase_hotreload_open(
    const char *path,
    size_t path_len,
    const PhaseAbiFieldDesc *host_fields,
    uint32_t field_count,
    uint32_t world_size,
    uint32_t world_align,
    uint32_t region_align,
    uint64_t fn_sig_hash
);

int32_t phase_hotreload_swap(
    int64_t handle,
    const char *path,
    size_t path_len
);

int32_t phase_hotreload_step(
    int64_t handle,
    void *world_ptr,
    uint64_t expected_sig_hash,
    float dt,
    uint64_t frame_id
);

int32_t phase_hotreload_close(int64_t handle);

/* O(1) hash-indexed field/state-slot lookup & zero-allocation state migration */
int32_t phase_hotreload_lookup_field(
    int64_t handle,
    const char *field_name,
    size_t field_name_len,
    PhaseAbiFieldDesc *out_field
);

int32_t phase_hotreload_migrate_state(
    int64_t handle,
    const void *src_buf,
    size_t src_size,
    void *dst_buf,
    size_t dst_size,
    const PhaseAbiFieldDesc *dst_fields,
    uint32_t dst_field_count,
    uint64_t dst_schema_hash
);

/* Inspection helpers */
uint64_t phase_hotreload_epoch(int64_t handle);
double   phase_hotreload_last_swap_us(int64_t handle);
int32_t  phase_hotreload_last_error(int64_t handle);
uint32_t phase_hotreload_plugin_version(int64_t handle);
uint64_t phase_hotreload_handle_schema_hash(int64_t handle);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_HOTRELOAD_H */
