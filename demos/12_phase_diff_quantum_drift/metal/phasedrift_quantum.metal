#include <metal_stdlib>
using namespace metal;

struct SceneUniforms {
  uint width;
  uint height;
  uint frame_idx;
  uint palette_id; // 0=NeoTouge Twilight Rain, 1=Alpine Aurora Midnight Ice, 2=Orbital Cyber Skyway
  uint act_mode;
  float t_sec;
  float cam_x, cam_y, cam_z;
  float cam_yaw, cam_roll;
  float hero_x, hero_y, hero_z;
  float hero_yaw, hero_steer, hero_kmh, hero_slip_deg;
  float drift_score, warp_phase;
  float ghost_x, ghost_y, ghost_z, ghost_yaw;
  float r1_x, r1_y, r1_z, r1_yaw;
  float r2_x, r2_y, r2_z, r2_yaw;
  float qt_x[40];
  float qt_z[40];
};

static inline float smin(float a, float b, float k) {
  float h = clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return mix(b, a, h) - k * h * (1.0f - h);
}

static inline float sdBox(float3 p, float3 b) {
  float3 q = abs(p) - b;
  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f);
}

static inline float sdRoundBox(float3 p, float3 b, float r) {
  float3 q = abs(p) - b;
  return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - r;
}

static inline float sdCylinderX(float3 p, float r, float h) {
  float2 d = abs(float2(length(p.yz), p.x)) - float2(r, h);
  return min(max(d.x, d.y), 0.0f) + length(max(d, 0.0f));
}

static inline float2 rot2(float2 p, float a) {
  float c = cos(a), s = sin(a);
  return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}

static inline float trackX(float z) {
  return 10.5f * sin(z * 0.042f) + 3.8f * sin(z * 0.092f);
}

static inline float trackY(float z) {
  return 2.0f * sin(z * 0.032f);
}

static inline float hash12(float2 p) {
  float3 p3 = fract(float3(p.xyx) * 0.1031f);
  p3 += dot(p3, p3.yzx + 33.33f);
  return fract((p3.x + p3.y) * p3.z);
}

static inline float noise2(float2 p) {
  float2 i = floor(p);
  float2 f = fract(p);
  f = f * f * (3.0f - 2.0f * f);
  return mix(mix(hash12(i), hash12(i + float2(1.0f, 0.0f)), f.x),
             mix(hash12(i + float2(0.0f, 1.0f)), hash12(i + float2(1.0f, 1.0f)), f.x), f.y);
}

static inline float fbmRidged(float2 p) {
  float v = 0.0f, a = 0.55f;
  for (int i = 0; i < 4; ++i) {
    float n = 1.0f - abs(noise2(p) * 2.0f - 1.0f);
    v += a * n * n;
    p = p * 2.15f + float2(13.7f, 7.3f);
    a *= 0.48f;
  }
  return v;
}

// Sculpted Fastback Widebody Supercar with Deep Carved Wheel Wells & Tight Crisp Bevels
// mat: 1=paint, 2=smoked glass, 3=carbon/diffuser, 4=rubber tire, 5=alloy rim, 6=brake caliper, 7=crimson LED, 8=flame
struct CarHit {
  float d;
  int mat;
};

static inline CarHit mapCar(float3 wp, float3 cpos, float yaw, float steer, float t_sec) {
  float3 q = wp - cpos;
  q.xz = rot2(q.xz, -yaw);

  float bnd = length(q - float3(0.0f, 0.55f, 0.0f)) - 3.1f;
  if (bnd > 0.6f) return { bnd, 0 };

  // Tightly beveled sculpted lower body (r = 0.04f, no soapbar!)
  float3 p_body = q - float3(0.0f, 0.43f, 0.0f);
  float nose_taper = mix(0.94f, 1.03f, smoothstep(2.0f, -1.5f, p_body.z));
  float hood_drop = smoothstep(0.45f, 2.25f, p_body.z) * 0.14f;
  float3 b_ext = float3(0.96f * nose_taper, 0.23f - hood_drop * 0.35f, 2.16f);
  float d_body = sdRoundBox(p_body + float3(0.0f, hood_drop * 0.45f, 0.0f), b_ext, 0.045f);

  // Crisp flared widebody fenders
  float3 p_ar = float3(abs(q.x) - 0.96f, q.y - 0.39f, q.z + 1.32f);
  float3 p_af = float3(abs(q.x) - 0.94f, q.y - 0.38f, q.z - 1.34f);
  float d_arch = min(sdRoundBox(p_ar, float3(0.16f, 0.21f, 0.50f), 0.04f),
                     sdRoundBox(p_af, float3(0.15f, 0.20f, 0.46f), 0.04f));
  d_body = smin(d_body, d_arch, 0.06f);

  // Carve deep dark wheel wells so tires sit visibly planted!
  float d_well_r = sdCylinderX(float3(abs(q.x) - 1.02f, q.y - 0.33f, q.z + 1.32f), 0.40f, 0.24f);
  float d_well_f = sdCylinderX(float3(abs(q.x) - 1.01f, q.y - 0.33f, q.z - 1.34f), 0.39f, 0.24f);
  d_body = max(d_body, -min(d_well_r, d_well_f));

  // Sleek fastback smoked-mirror glass canopy
  float3 p_cab = q - float3(0.0f, 0.84f, -0.22f);
  float cab_taper = mix(0.84f, 0.65f, clamp((p_cab.y + 0.1f) * 2.5f, 0.0f, 1.0f));
  float fastback = smoothstep(-0.2f, -1.55f, p_cab.z) * 0.20f;
  float d_cab = sdRoundBox(float3(p_cab.x / cab_taper, p_cab.y + fastback, p_cab.z),
                           float3(0.75f, 0.19f, 1.05f), 0.045f);
  float d_shell = smin(d_body, d_cab, 0.03f);

  // Carbon splitter, side skirts, recessed rear diffuser & swan-neck GT wing
  float d_trim = sdRoundBox(q - float3(0.0f, 0.14f, 0.02f), float3(1.06f, 0.035f, 2.23f), 0.015f);
  float d_diff = sdBox(q - float3(0.0f, 0.24f, -2.18f), float3(0.72f, 0.10f, 0.08f));
  float d_wing_b = sdRoundBox(q - float3(0.0f, 1.15f, -1.96f), float3(1.10f, 0.022f, 0.18f), 0.01f);
  float d_wing_u = sdBox(float3(abs(q.x) - 0.46f, q.y - 0.88f, q.z + 1.90f), float3(0.025f, 0.27f, 0.09f));
  d_trim = min(min(d_trim, d_diff), min(d_wing_b, d_wing_u));

  // Razor-sharp split crimson LED tail-lights
  float d_oled = sdRoundBox(float3(abs(q.x) - 0.56f, q.y - 0.53f, q.z + 2.21f), float3(0.28f, 0.028f, 0.025f), 0.008f);
  float d_cbar = sdRoundBox(q - float3(0.0f, 0.53f, -2.21f), float3(0.84f, 0.012f, 0.02f), 0.005f);
  d_oled = min(d_oled, d_cbar);

  // 4 Planted Cambered Tires + Metallic Alloy Rims + Glowing Brake Calipers
  float3 pw_r = float3(abs(q.x) - 0.99f, q.y - 0.33f, q.z + 1.32f);
  pw_r.xy = rot2(pw_r.xy, -0.09f);
  float d_wr = sdCylinderX(pw_r, 0.33f, 0.16f);
  float d_rim_r = sdCylinderX(pw_r, 0.21f, 0.168f);
  float d_cal_r = sdCylinderX(pw_r, 0.13f, 0.175f);

  float3 pw_f = float3(abs(q.x) - 0.98f, q.y - 0.32f, q.z - 1.34f);
  float sx = q.x >= 0.0f ? 1.0f : -1.0f;
  pw_f.xz = rot2(pw_f.xz, -steer * sx);
  pw_f.xy = rot2(pw_f.xy, -0.08f);
  float d_wf = sdCylinderX(pw_f, 0.32f, 0.15f);
  float d_rim_f = sdCylinderX(pw_f, 0.20f, 0.158f);
  float d_cal_f = sdCylinderX(pw_f, 0.12f, 0.165f);

  float d_tire = min(d_wr, d_wf);
  float d_rim  = min(d_rim_r, d_rim_f);
  float d_cal  = min(d_cal_r, d_cal_f);

  // Twin orange-blue shock-diamond turbo exhaust flames
  float fl = 0.34f + 0.12f * sin(t_sec * 42.0f);
  float3 p_fl = float3(abs(q.x) - 0.44f, q.y - 0.21f, q.z + 2.28f + fl * 0.5f);
  float d_flame = sdRoundBox(p_fl, float3(0.048f, 0.042f, fl * 0.5f), 0.03f);

  CarHit res = { d_shell, (q.y > 0.68f && q.z > -1.40f && q.z < 0.78f) ? 2 : 1 };
  if (d_trim < res.d)  { res.d = d_trim; res.mat = 3; }
  if (d_tire < res.d)  { res.d = d_tire; res.mat = 4; }
  if (d_rim < res.d)   { res.d = d_rim;  res.mat = 5; }
  if (d_cal < res.d)   { res.d = d_cal;  res.mat = 6; }
  if (d_oled < res.d)  { res.d = d_oled; res.mat = 7; }
  if (d_flame < res.d) { res.d = d_flame; res.mat = 8; }
  return res;
}

struct WorldHit {
  float d;
  int mat;
};

static inline WorldHit mapWorld(float3 p, constant SceneUniforms& u) {
  float tx = trackX(p.z);
  float ty = trackY(p.z);
  float dx = p.x - tx;
  float dy = p.y - ty;
  float road_w = 6.6f;

  float d_road = max(abs(dx) - road_w, max(dy, -dy - 0.8f));
  float d_rail_l = sdBox(float3(dx + road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));
  float d_rail_r = sdBox(float3(dx - road_w, dy - 0.40f, 0.0f), float3(0.16f, 0.40f, 1e4f));

  // Multi-octave FBM ridged mountain cliff on left (World 0 & 1; Orbital Skyway 2 has open space!)
  float d_cliff = 1e4f;
  if (u.palette_id != 2u) {
    float ridge = fbmRidged(float2(p.z * 0.045f, p.y * 0.10f)) * 6.5f;
    float cliff_wall = (road_w + 5.5f + ridge) + dx;
    d_cliff = max(cliff_wall, p.y - (ty + 15.0f + ridge * 1.1f));
  }

  // Sleek curved highway gantries every 34m
  float gz = fmod(p.z + 17.0f, 34.0f) - 17.0f;
  float d_gan_l = sdBox(float3(dx + road_w + 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));
  float d_gan_r = sdBox(float3(dx - road_w - 0.1f, dy - 2.9f, gz), float3(0.20f, 2.9f, 0.20f));
  float d_gan_t = sdBox(float3(dx, dy - 5.8f, gz), float3(road_w + 0.3f, 0.20f, 0.24f));
  float d_gantry = min(d_gan_t, min(d_gan_l, d_gan_r));

  WorldHit hit = { d_road, 10 };
  if (d_rail_l < hit.d) { hit.d = d_rail_l; hit.mat = 11; }
  if (d_rail_r < hit.d) { hit.d = d_rail_r; hit.mat = 12; }
  if (d_cliff  < hit.d) { hit.d = d_cliff;  hit.mat = 13; }
  if (d_gantry < hit.d) { hit.d = d_gantry; hit.mat = 14; }

  CarHit ch = mapCar(p, float3(u.hero_x, u.hero_y, u.hero_z), u.hero_yaw, u.hero_steer, u.t_sec);
  if (ch.d < hit.d) { hit.d = ch.d; hit.mat = ch.mat; }
  CarHit cr1 = mapCar(p, float3(u.r1_x, u.r1_y, u.r1_z), u.r1_yaw, -0.22f, u.t_sec);
  if (cr1.d < hit.d) { hit.d = cr1.d; hit.mat = cr1.mat + 30; }
  CarHit cr2 = mapCar(p, float3(u.r2_x, u.r2_y, u.r2_z), u.r2_yaw, 0.18f, u.t_sec);
  if (cr2.d < hit.d) { hit.d = cr2.d; hit.mat = cr2.mat + 40; }
  CarHit cg = mapCar(p, float3(u.ghost_x, u.ghost_y, u.ghost_z), u.ghost_yaw, u.hero_steer, u.t_sec);
  if (cg.d < hit.d) { hit.d = cg.d; hit.mat = cg.mat + 20; }
  return hit;
}

static inline float3 calcNormal(float3 p, constant SceneUniforms& u) {
  float2 e = float2(0.012f, 0.0f);
  float d = mapWorld(p, u).d;
  return normalize(float3(
    d - mapWorld(p - e.xyy, u).d,
    d - mapWorld(p - e.yxy, u).d,
    d - mapWorld(p - e.yyx, u).d
  ));
}

static inline float3 skyGradient(float3 rd, uint pal, float t_sec) {
  float h = clamp(rd.y * 1.55f + 0.06f, 0.0f, 1.0f);
  // High-contrast dramatic twilight palettes (NO muddy peach!)
  float3 zenith = pal == 1u ? float3(0.015f, 0.045f, 0.08f) :
                  (pal == 2u ? float3(0.012f, 0.010f, 0.045f) : float3(0.022f, 0.030f, 0.085f));
  float3 mid    = pal == 1u ? float3(0.035f, 0.22f, 0.28f) :
                  (pal == 2u ? float3(0.12f, 0.04f, 0.26f) : float3(0.11f, 0.065f, 0.22f));
  float3 horiz  = pal == 1u ? float3(0.10f, 0.55f, 0.52f) :
                  (pal == 2u ? float3(0.45f, 0.12f, 0.65f) : float3(0.75f, 0.20f, 0.16f));
  float3 col = h < 0.35f ? mix(horiz, mid, h / 0.35f) : mix(mid, zenith, pow((h - 0.35f) / 0.65f, 0.75f));

  // Crisp stars near zenith
  if (rd.y > 0.16f) {
    float2 suv = floor(rd.xy * 260.0f);
    if (hash12(suv) > 0.994f) col += float3(0.7f, 0.8f, 1.0f) * smoothstep(0.16f, 0.45f, rd.y);
  }

  // World-specific sky hero: Sunset Sun (0) / Aurora Ribbons (1) / Orbital Planet Curve (2)
  if (pal == 0u) {
    float3 sdir = normalize(float3(0.35f, 0.14f, 0.92f));
    float sd = max(dot(rd, sdir), 0.0f);
    col += float3(1.0f, 0.35f, 0.12f) * pow(sd, 28.0f) * 0.9f;
    col += float3(1.0f, 0.78f, 0.42f) * smoothstep(0.9965f, 0.9988f, sd) * 1.4f;
  } else if (pal == 1u && rd.y > 0.05f) {
    float aur = sin(rd.x * 7.5f + t_sec * 0.5f + noise2(rd.xy * 4.0f) * 3.0f);
    col += float3(0.10f, 0.95f, 0.62f) * exp(-abs(aur) * 3.5f) * smoothstep(0.05f, 0.35f, rd.y) * 0.55f;
  } else if (pal == 2u) {
    float3 pdir = normalize(float3(0.32f, 0.24f, 0.91f));
    float pd = length(rd - pdir);
    if (pd < 0.22f) {
      float rim = smoothstep(0.16f, 0.22f, pd);
      col = mix(float3(0.18f, 0.08f, 0.38f), float3(0.45f, 0.85f, 1.0f), rim);
    }
  }
  return col;
}

static inline float3 skyBackground(float3 rd, uint pal, float t_sec) {
  float3 col = skyGradient(rd, pal, t_sec);
  // Grounded Neo-Tokyo Bay Skyline + Dark Shimmering Bay Water (only for pal 0, grounded at horizon!)
  if (pal == 0u && rd.y > -0.06f && rd.y < 0.11f) {
    if (rd.y < 0.0f) {
      // Shimmering bay water reflecting city lights
      float rip = sin(rd.x * 90.0f + t_sec * 3.0f) * 0.5f + 0.5f;
      col = float3(0.015f, 0.02f, 0.045f) + float3(0.28f, 0.12f, 0.18f) * rip * 0.25f;
    } else {
      float bx = rd.x * 26.0f + 12.0f;
      float bid = floor(bx);
      float bh = 0.015f + 0.068f * hash12(float2(bid, 4.7f));
      if (rd.y < bh) {
        col = mix(float3(0.025f, 0.028f, 0.055f), col, 0.30f); // atmospheric haze over towers
        float2 wuv = float2(fract(bx) * 5.0f, rd.y * 150.0f);
        if (fract(wuv.x) > 0.38f && fract(wuv.y) > 0.44f && hash12(floor(wuv) + bid) > 0.62f) {
          float warm = hash12(float2(bid, floor(wuv.y)));
          col += (warm > 0.45f ? float3(1.0f, 0.65f, 0.22f) : float3(0.20f, 0.82f, 1.0f)) * 0.55f;
        }
      }
    }
  }
  return col;
}

static inline float3 acesFilm(float3 x) {
  float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

kernel void phasedrift_ultra_kernel(
  device uchar* out_rgb [[buffer(0)]],
  constant SceneUniforms& u [[buffer(1)]],
  uint2 gid [[thread_position_in_grid]]
) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  float2 res = float2(float(u.width), float(u.height));
  float2 uv = (float2(float(gid.x), float(u.height - 1u - gid.y)) - 0.5f * res) / res.y;

  float3 ro = float3(u.cam_x, u.cam_y, u.cam_z);
  float3 rd = normalize(float3(uv.x, uv.y - 0.08f, 1.35f));
  rd.xy = rot2(rd.xy, u.cam_roll);
  rd.xz = rot2(rd.xz, u.cam_yaw);

  float t = 0.0f;
  WorldHit hit = { 1e5f, 0 };
  for (int i = 0; i < 84; ++i) {
    float3 p = ro + rd * t;
    hit = mapWorld(p, u);
    if (hit.d < 0.010f || t > 110.0f) break;
    t += hit.d * 0.82f;
  }

  float3 sky = skyBackground(rd, u.palette_id, u.t_sec);
  float3 col = sky;

  if (t < 110.0f) {
    float3 p = ro + rd * t;
    float3 n = calcNormal(p, u);
    float3 sun_dir = normalize(float3(0.35f, 0.35f, 0.86f));
    float3 half_v = normalize(sun_dir - rd);
    float ndl = max(dot(n, sun_dir), 0.0f);
    float fres = pow(1.0f - max(dot(n, -rd), 0.0f), 4.0f);

    // Strong Dark Contact AO Shadow under every car
    float ao = 1.0f;
    if (hit.mat == 10) {
      ao *= smoothstep(0.85f, 2.35f, length(p.xz - float2(u.hero_x, u.hero_z)));
      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u.r1_x, u.r1_z)));
      ao *= smoothstep(0.85f, 2.25f, length(p.xz - float2(u.r2_x, u.r2_z)));
      ao = mix(0.18f, 1.0f, ao);
    }

    int bm = hit.mat >= 40 ? hit.mat - 40 : (hit.mat >= 30 ? hit.mat - 30 : (hit.mat >= 20 ? hit.mat - 20 : hit.mat));
    bool is_ghost = (hit.mat >= 20 && hit.mat < 30);
    bool is_r1 = (hit.mat >= 30 && hit.mat < 40);
    bool is_r2 = (hit.mat >= 40);

    if (bm == 10) {
      // Carbon-Black Rain-Slick Asphalt + Crisp Lane Lines + Apex Curbs + Vertical Tail Reflections
      float rip = noise2(p.xz * 3.2f) * 0.03f;
      float3 nr = normalize(n + float3(rip, 0.0f, rip));
      float3 refl_col = skyGradient(reflect(rd, nr), u.palette_id, u.t_sec) * 0.38f;
      float dx = p.x - trackX(p.z);
      float tail_ref = exp(-abs(p.x - u.hero_x) * 1.4f) * smoothstep(u.hero_z, u.hero_z - 15.0f, p.z) * smoothstep(u.hero_z - 22.0f, u.hero_z - 2.0f, p.z);
      refl_col += float3(1.0f, 0.08f, 0.24f) * tail_ref * 1.15f;
      refl_col += float3(0.10f, 0.85f, 1.0f) * exp(-abs(dx + 6.4f) * 1.5f) * 0.42f;
      refl_col += float3(1.0f, 0.14f, 0.52f) * exp(-abs(dx - 6.4f) * 1.5f) * 0.42f;

      float lane = smoothstep(0.10f, 0.05f, abs(dx)) * step(0.55f, fract(p.z * 0.16f));
      float curb = step(5.95f, abs(dx)) * (step(0.5f, fract(p.z * 0.4f)) > 0.5f ? 1.0f : 0.0f);
      float3 asp = float3(0.025f, 0.028f, 0.040f) + float3(0.9f, 0.78f, 0.35f) * lane * 0.7f;
      if (abs(dx) > 5.95f) asp = mix(float3(0.85f, 0.85f, 0.90f), float3(0.90f, 0.12f, 0.18f), curb) * 0.55f;
      col = mix(asp * ao, refl_col * ao, 0.34f + 0.38f * fres);

      // 4 Translucent Quantum Superposition Future Trajectory Ribbons fanning ahead of the hero car
      float3 qt_cols[4] = {
        float3(0.10f, 0.98f, 0.88f), // Rank 1: Optimal Apex Quantum Line (Bright Cyan-Mint)
        float3(0.18f, 0.65f, 1.00f), // Rank 2: Electric Blue Line
        float3(0.72f, 0.25f, 1.00f), // Rank 3: Violet Superposition
        float3(1.00f, 0.58f, 0.14f)  // Rank 4: Amber Outer Line
      };
      for (int k = 0; k < 4; ++k) {
        float min_d2 = 1e9f;
        float best_s = 0.0f;
        for (int s = 0; s < 9; ++s) {
          float2 a = float2(u.qt_x[k * 10 + s], u.qt_z[k * 10 + s]);
          float2 b = float2(u.qt_x[k * 10 + s + 1], u.qt_z[k * 10 + s + 1]);
          float2 pa = p.xz - a;
          float2 ba = b - a;
          float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4f), 0.0f, 1.0f);
          float d2 = dot(pa - ba * h, pa - ba * h);
          if (d2 < min_d2) { min_d2 = d2; best_s = (float(s) + h) / 9.0f; }
        }
        float d = sqrt(min_d2);
        float core = exp(-d * (k == 0 ? 4.2f : 5.8f)) * 2.2f;
        float halo = exp(-d * 1.5f) * 0.45f;
        float pulse = 0.75f + 0.25f * sin(best_s * 22.0f - u.t_sec * 6.0f);
        float fade = smoothstep(1.0f, 0.02f, best_s) * (k == 0 ? 1.75f : 1.15f);
        col += qt_cols[k] * (core + halo) * pulse * fade;
      }
    } else if (bm == 11) {
      col = float3(0.08f, 0.82f, 1.0f) * (0.35f + 0.65f * ndl);
    } else if (bm == 12) {
      col = float3(0.95f, 0.14f, 0.48f) * (0.35f + 0.65f * ndl);
    } else if (bm == 13) {
      // Multi-Octave FBM Ridged Dark Slate Cliff + Sunset Rim Light
      float strata = 0.70f + 0.30f * fbmRidged(float2(p.z * 0.12f, p.y * 0.25f));
      float3 rock = (u.palette_id == 1u ? float3(0.10f, 0.18f, 0.26f) : float3(0.055f, 0.052f, 0.075f)) * strata;
      col = rock * (0.22f + 0.78f * ndl) + float3(0.55f, 0.18f, 0.16f) * fres * 0.35f;
    } else if (bm == 14) {
      float3 gc = float3(0.10f, 0.11f, 0.16f) * (0.35f + 0.65f * ndl);
      if (p.y - trackY(p.z) > 5.5f) gc += float3(0.25f, 0.95f, 0.88f) * 0.75f;
      col = gc;
    } else if (bm == 1) {
      float3 paint = is_ghost ? float3(0.12f, 0.88f, 1.0f) :
                     (is_r1 ? float3(0.95f, 0.58f, 0.08f) :
                     (is_r2 ? float3(0.52f, 0.18f, 0.92f) :
                     (u.palette_id == 1u ? float3(0.12f, 0.62f, 0.95f) :
                     (u.palette_id == 2u ? float3(0.65f, 0.18f, 0.95f) : float3(0.84f, 0.06f, 0.18f)))));
      float spec = pow(max(dot(n, half_v), 0.0f), 64.0f);
      float3 env = skyGradient(reflect(rd, n), u.palette_id, u.t_sec);
      col = paint * (0.20f + 0.80f * ndl) + env * (0.20f + 0.60f * fres) + float3(1.0f, 0.92f, 0.85f) * spec * 1.1f;
      if (is_ghost) col = mix(sky, col + float3(0.15f, 0.90f, 1.0f) * fres, 0.58f);
    } else if (bm == 2) {
      // Sleek Dark Smoked-Mirror Glass Canopy (albedo ~ 0.03, strong Fresnel sky reflection!)
      float3 env = skyGradient(reflect(rd, n), u.palette_id, u.t_sec);
      col = mix(float3(0.025f, 0.03f, 0.05f), env * 1.15f, 0.45f + 0.52f * fres);
    } else if (bm == 3) {
      col = float3(0.04f, 0.042f, 0.055f) * (0.3f + 0.7f * ndl);
    } else if (bm == 4) {
      col = float3(0.028f, 0.028f, 0.032f) * (0.35f + 0.65f * ndl); // Chunky dark rubber tire
    } else if (bm == 5) {
      col = float3(0.45f, 0.48f, 0.56f) * (0.35f + 0.65f * ndl) + float3(0.35f) * fres; // Metallic alloy rim
    } else if (bm == 6) {
      col = float3(1.0f, 0.42f, 0.08f) * 1.45f; // Glowing orange brake caliper
    } else if (bm == 7) {
      col = is_ghost ? float3(0.20f, 0.95f, 1.0f) * 2.0f : float3(1.0f, 0.06f, 0.22f) * 2.4f; // Razor split crimson LED
    } else if (bm == 8) {
      col = float3(1.0f, 0.55f, 0.18f) * 1.8f; // Turbo flame
    }

    float fog = 1.0f - exp(-t * t * 0.000085f);
    col = mix(col, skyGradient(rd, u.palette_id, u.t_sec), clamp(fog, 0.0f, 0.80f));
  }

  // Volumetric Rear Tire-Smoke Puffs + Holographic Ghost Light-Ribbon + Molten Sparks
  float smoke1 = exp(-length((uv - float2(0.08f, -0.34f)) * float2(1.4f, 3.2f)) * 4.5f) * 0.28f;
  float smoke2 = exp(-length((uv - float2(0.22f, -0.31f)) * float2(1.6f, 3.6f)) * 4.2f) * 0.22f;
  col += float3(0.65f, 0.68f, 0.78f) * (smoke1 + smoke2);
  // Subtle red OLED bloom halo
  col += float3(1.0f, 0.08f, 0.22f) * exp(-length(uv - float2(0.14f, -0.24f)) * 9.0f) * 0.20f;
  // Luminous cyan Quantum Ghost light-ribbon
  float q_rib = exp(-abs(uv.y + 0.06f - 0.04f * sin(uv.x * 12.0f + u.t_sec * 4.0f)) * 42.0f) * smoothstep(0.35f, 0.02f, abs(uv.x + 0.10f));
  col += float3(0.15f, 0.90f, 1.0f) * q_rib * 0.55f;

  col = pow(acesFilm(col), float3(1.0f / 2.2f));

  // Minimalist Dark-Glass HUD
  uint px = gid.x, py = gid.y;
  bool in_hud_l = (px >= 28u && px < 380u && py >= 22u && py < 74u);
  bool in_hud_r = (px >= u.width - 300u && px < u.width - 28u && py >= 22u && py < 74u);
  if (in_hud_l || in_hud_r) {
    col = mix(col, float3(0.025f, 0.035f, 0.065f), 0.76f);
    if (in_hud_l && py >= 52u && py < 62u && px >= 44u && px < 364u) {
      uint seg = (px - 44u) / 18u;
      if ((px - 44u) % 18u < 13u) {
        bool lit = seg < 14u;
        col = lit ? (seg > 11u ? float3(1.0f, 0.22f, 0.38f) : float3(0.22f, 0.95f, 0.75f)) : float3(0.12f, 0.15f, 0.22f);
      }
    }
  }

  uint idx = (py * u.width + px) * 3u;
  out_rgb[idx]      = uchar(clamp(col.x * 255.0f, 0.0f, 255.0f));
  out_rgb[idx + 1u] = uchar(clamp(col.y * 255.0f, 0.0f, 255.0f));
  out_rgb[idx + 2u] = uchar(clamp(col.z * 255.0f, 0.0f, 255.0f));
}
