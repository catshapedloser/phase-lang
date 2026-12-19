// Phase Language - WebGPU Compute Shader (Wave 41)
// Exact counterpart of runtime/phase_portable_kernel.c:phase_portable_saxpy_relu

struct Params {
    a: f32,
    count: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> buf_x: array<f32>;
@group(0) @binding(2) var<storage, read> buf_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let v = params.a * buf_x[i] + buf_y[i];
    buf_out[i] = max(v, 0.0);
}
