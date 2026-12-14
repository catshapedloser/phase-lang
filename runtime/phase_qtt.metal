#include <metal_stdlib>
using namespace metal;

struct PhaseQttSample3DParams {
    uint n_queries;
    uint width;
    uint height;
    uint depth;
};

static inline float phase_qtt_safe_coord(float u) {
    /* Bit-level IEEE-754 NaN check (immune to fast-math elision even under options:nil) */
    uint bits = as_type<uint>(u);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0.0f;
    return clamp(u, 0.0f, 1.0f);
}

static inline float3 phase_qtt_safe_uvw(float3 uvw) {
    return float3(phase_qtt_safe_coord(uvw.x),
                  phase_qtt_safe_coord(uvw.y),
                  phase_qtt_safe_coord(uvw.z));
}

kernel void phase_msl_qtt_sample_nearest(
    texture3d<float, access::sample> vol [[texture(0)]],
    device const float4 *coords [[buffer(0)]],
    device float4 *out_rgba [[buffer(1)]],
    constant PhaseQttSample3DParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_queries || p.width == 0u || p.height == 0u || p.depth == 0u) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    float3 uvw = phase_qtt_safe_uvw(coords[gid].xyz);
    out_rgba[gid] = vol.sample(s, uvw);
}

kernel void phase_msl_qtt_sample_trilinear_hw(
    texture3d<float, access::sample> vol [[texture(0)]],
    device const float4 *coords [[buffer(0)]],
    device float4 *out_rgba [[buffer(1)]],
    constant PhaseQttSample3DParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_queries || p.width == 0u || p.height == 0u || p.depth == 0u) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float3 uvw = phase_qtt_safe_uvw(coords[gid].xyz);
    out_rgba[gid] = vol.sample(s, uvw);
}

kernel void phase_msl_qtt_sample_trilinear_sw(
    texture3d<float, access::read> vol [[texture(0)]],
    device const float4 *coords [[buffer(0)]],
    device float4 *out_rgba [[buffer(1)]],
    constant PhaseQttSample3DParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_queries || p.width == 0u || p.height == 0u || p.depth == 0u) return;
    float3 uvw = phase_qtt_safe_uvw(coords[gid].xyz);
    float3 dims = float3(float(p.width), float(p.height), float(p.depth));
    float3 fpos = clamp(uvw * dims - float3(0.5f), float3(0.0f), dims - float3(1.0f));
    float3 fl = floor(fpos);
    float3 t = fpos - fl;
    int3 max_idx = int3(int(p.width) - 1, int(p.height) - 1, int(p.depth) - 1);
    int3 i0 = clamp(int3(fl), int3(0), max_idx);
    int3 i1 = clamp(i0 + int3(1), int3(0), max_idx);
    float4 c000 = vol.read(uint3(i0.x, i0.y, i0.z));
    float4 c100 = vol.read(uint3(i1.x, i0.y, i0.z));
    float4 c010 = vol.read(uint3(i0.x, i1.y, i0.z));
    float4 c110 = vol.read(uint3(i1.x, i1.y, i0.z));
    float4 c001 = vol.read(uint3(i0.x, i0.y, i1.z));
    float4 c101 = vol.read(uint3(i1.x, i0.y, i1.z));
    float4 c011 = vol.read(uint3(i0.x, i1.y, i1.z));
    float4 c111 = vol.read(uint3(i1.x, i1.y, i1.z));
    float4 c00 = mix(c000, c100, t.x);
    float4 c10 = mix(c010, c110, t.x);
    float4 c01 = mix(c001, c101, t.x);
    float4 c11 = mix(c011, c111, t.x);
    float4 c0 = mix(c00, c10, t.y);
    float4 c1 = mix(c01, c11, t.y);
    out_rgba[gid] = mix(c0, c1, t.z);
}
