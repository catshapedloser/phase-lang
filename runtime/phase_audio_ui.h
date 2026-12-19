#ifndef PHASE_AUDIO_UI_H
#define PHASE_AUDIO_UI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase Audio DSP & 120Hz Native UI Engine (pure C11 + ARM64 NEON).
 * Zero-GC, zero heap allocations on real-time audio and frame-render paths.
 */

/* -------------------------------------------------------------------------
 * 1. Lock-Free SPSC Real-Time Audio Ring Buffer (128 B cache-line padded)
 * ------------------------------------------------------------------------- */
typedef struct phase_audio_spsc {
    _Alignas(128) uint64_t write_idx; /* owned by producer */
    _Alignas(128) uint64_t read_idx;  /* owned by consumer */
    size_t cap;                       /* power-of-two float capacity */
    size_t mask;
    float *buf;
} phase_audio_spsc_t;

bool phase_audio_spsc_init(phase_audio_spsc_t *q, float *backing, size_t cap_pow2);
size_t phase_audio_spsc_push(phase_audio_spsc_t *q, const float *src, size_t n);
size_t phase_audio_spsc_pop(phase_audio_spsc_t *q, float *dst, size_t n);
size_t phase_audio_spsc_available(const phase_audio_spsc_t *q);

/* -------------------------------------------------------------------------
 * 2. Real-Time Multi-Voice DSP Graph (4-Stage Biquad + Soft-Clipper)
 * ------------------------------------------------------------------------- */
#define PHASE_DSP_MAX_VOICES 64u
#define PHASE_DSP_NUM_BIQUADS 4u

typedef struct phase_biquad {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} phase_biquad_t;

typedef struct phase_dsp_graph {
    float sample_rate;
    uint32_t num_voices;
    float phase[PHASE_DSP_MAX_VOICES];
    float phase_inc[PHASE_DSP_MAX_VOICES];
    float gain[PHASE_DSP_MAX_VOICES];
    phase_biquad_t eq_l[PHASE_DSP_NUM_BIQUADS];
    phase_biquad_t eq_r[PHASE_DSP_NUM_BIQUADS];
    float master_gain;
    float last_peak;
} phase_dsp_graph_t;

void phase_biquad_set_lowpass(phase_biquad_t *bq, float fs, float fc, float q);
void phase_dsp_init(phase_dsp_graph_t *g, float sample_rate, uint32_t num_voices);
void phase_dsp_process_scalar(
    phase_dsp_graph_t *g,
    float *out_l,
    float *out_r,
    size_t frames
);
void phase_dsp_process_simd(
    phase_dsp_graph_t *g,
    float *out_l,
    float *out_r,
    size_t frames
);

/* -------------------------------------------------------------------------
 * 3. 120 Hz Reactive Native UI Layout & Minimal-Diff Engine
 * ------------------------------------------------------------------------- */
typedef enum phase_ui_dir {
    PHASE_UI_ROW = 0,
    PHASE_UI_COL = 1
} phase_ui_dir_t;

typedef enum phase_ui_op {
    PHASE_UI_OP_MOVE    = 1,
    PHASE_UI_OP_RESIZE  = 2,
    PHASE_UI_OP_RECOLOR = 4
} phase_ui_op_t;

typedef struct phase_ui_node {
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    uint8_t dir;
    uint8_t dirty;
    uint16_t pad_px;
    float gap_px;
    float flex_grow;
    float pref_w;
    float pref_h;
    float x, y, w, h;
    uint32_t color_rgba;
    uint64_t prev_hash;
} phase_ui_node_t;

typedef struct phase_ui_patch {
    uint32_t node_idx;
    uint32_t ops;
    float x, y, w, h;
    uint32_t color_rgba;
} phase_ui_patch_t;

typedef struct phase_ui_tree {
    phase_ui_node_t *nodes;
    size_t count;
    size_t cap;
} phase_ui_tree_t;

void phase_ui_tree_init(phase_ui_tree_t *t, phase_ui_node_t *backing, size_t cap);
int32_t phase_ui_add_node(
    phase_ui_tree_t *t,
    int32_t parent,
    uint8_t dir,
    float pref_w,
    float pref_h,
    float flex_grow,
    uint16_t pad_px,
    float gap_px,
    uint32_t color_rgba
);
void phase_ui_layout(phase_ui_tree_t *t, float root_w, float root_h);
size_t phase_ui_diff(phase_ui_tree_t *t, phase_ui_patch_t *out_patches, size_t max_patches);

#ifdef __cplusplus
}
#endif

#endif /* PHASE_AUDIO_UI_H */
