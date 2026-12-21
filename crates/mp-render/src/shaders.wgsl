// WGSL shaders for Munich Pixel headless orthographic isometric renderer.
// Includes:
// 1. Shadow depth pass (vs_shadow)
// 2. Main architectural shaded G-buffer pass (vs_main / fs_main)
// 3. 2x supersampled edge-outline + crop resolve pass (vs_resolve / fs_resolve)

struct CameraUniform {
    // View-projection matrix (column-major) mapping origin-relative meters -> NDC
    view_proj: mat4x4<f32>,
    // Light view-projection matrix mapping origin-relative meters -> shadow NDC
    light_view_proj: mat4x4<f32>,
    // xyz = unit vector toward sun, w = shadow_texel_size (1.0 / shadow_size)
    sun_dir_texel: vec4<f32>,
    // xyz = camera forward unit vector (looking from camera into scene), w = dop20_enabled (0 or 1)
    cam_fwd_flags: vec4<f32>,
    // xy = dop20 origin_rel min (e, n), zw = dop20 inverse extent (1/w, 1/h)
    dop20_uv_xform: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

// Optional draped ground / bridge-deck textures (1x1 white fallback when disabled)
@group(0) @binding(1)
var dop20_tex: texture_2d<f32>;
@group(0) @binding(2)
var dop20_sampler: sampler;
@group(0) @binding(3)
var bridge_tex: texture_2d<f32>;

// Shadow map (comparison texture)
@group(1) @binding(0)
var shadow_tex: texture_depth_2d;
@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

struct VertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Packed attrdata: x = surface_kind (0=ground,1=wall,2=roof), y = building_category, z = roof_type, w = building_hash
    @location(2) attr: vec4<u32>,
};

// ---------------- PASS 1: SHADOW MAP ----------------

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4<f32> {
    return cam.light_view_proj * vec4<f32>(in.pos, 1.0);
}

// ---------------- PASS 2: MAIN ARCHITECTURAL SHADED PASS ----------------

struct MainVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) attr: vec4<u32>,
    @location(3) light_clip: vec4<f32>,
};

struct MainFsOut {
    @location(0) color: vec4<f32>,
    @location(1) normal_id: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> MainVsOut {
    var out: MainVsOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_normal = in.normal;
    out.attr = in.attr;
    out.light_clip = cam.light_view_proj * vec4<f32>(in.pos, 1.0);
    return out;
}

fn hash_u32_to_f32(h: u32) -> f32 {
    var x = h;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return f32(x & 0x00ffffffu) / 16777215.0;
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = fract(sin(dot(i + vec2<f32>(0.0, 0.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    let b = fract(sin(dot(i + vec2<f32>(1.0, 0.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    let c = fract(sin(dot(i + vec2<f32>(0.0, 1.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    let d = fract(sin(dot(i + vec2<f32>(1.0, 1.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn munich_wall_color(category: u32, h1: f32, h2: f32, pos: vec3<f32>) -> vec3<f32> {
    var base: vec3<f32>;
    if (category == 7u) {
        // CityGML 3D bridge sides / stone piers / arches: Bavarian limestone ashlar masonry
        base = mix(vec3<f32>(0.76, 0.72, 0.65), vec3<f32>(0.82, 0.78, 0.70), h1);
        let course = select(1.0, 0.92, fract(pos.z / 1.15) < 0.16);
        let micro = 0.96 + 0.08 * value_noise_2d(pos.xy * 0.35 + vec2<f32>(pos.z * 0.4, 0.0));
        return clamp(base * course * micro, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (category == 8u) {
        // River weirs, embankments, dams: weathered darker river stone / concrete
        base = mix(vec3<f32>(0.62, 0.60, 0.56), vec3<f32>(0.70, 0.68, 0.63), h1);
        let micro = 0.95 + 0.10 * value_noise_2d(pos.xy * 0.4);
        return clamp(base * micro, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (category == 4u) {
        // Churches: warm Munich cathedral brick / limestone ochre
        base = mix(vec3<f32>(0.76, 0.62, 0.49), vec3<f32>(0.84, 0.78, 0.66), h1);
    } else if (category == 6u) {
        // Historic monuments & palaces (Residenz, Maximilianeum): warm Bavarian cream-ochre
        base = mix(vec3<f32>(0.89, 0.82, 0.65), vec3<f32>(0.91, 0.87, 0.76), h1);
    } else if (category == 3u) {
        // Civic buildings: warm limestone / soft sandstone
        base = mix(vec3<f32>(0.84, 0.80, 0.72), vec3<f32>(0.89, 0.84, 0.70), h1);
    } else {
        // Classic Munich Altstadt & Gründerzeit plaster palette
        let idx = u32(floor(h1 * 7.0)) % 7u;
        if (idx == 0u) {
            base = vec3<f32>(0.91, 0.87, 0.78); // warm cream
        } else if (idx == 1u) {
            base = vec3<f32>(0.89, 0.79, 0.56); // Bavarian ochre yellow
        } else if (idx == 2u) {
            base = vec3<f32>(0.88, 0.77, 0.65); // soft apricot plaster
        } else if (idx == 3u) {
            base = vec3<f32>(0.82, 0.80, 0.76); // warm stone gray
        } else if (idx == 4u) {
            base = vec3<f32>(0.85, 0.73, 0.67); // muted rose-terracotta
        } else if (idx == 5u) {
            base = vec3<f32>(0.80, 0.82, 0.76); // pale sage plaster
        } else {
            base = vec3<f32>(0.87, 0.83, 0.73); // sandstone beige
        }
        // Subtle brightness jitter per building
        base = base * (0.94 + 0.11 * h2);
    }

    // Subtle horizontal storey modulation (~3.4m floor height) so tall facades carry rhythm
    let floor_phase = fract(pos.z / 3.4);
    let band = select(1.0, 0.94, floor_phase > 0.30 && floor_phase < 0.72);
    let micro = 0.97 + 0.06 * value_noise_2d(pos.xy * 0.25 + vec2<f32>(pos.z * 0.2, 0.0));
    return clamp(base * band * micro, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn munich_roof_color(category: u32, roof_type: u32, h1: f32, h2: f32, pos: vec3<f32>, normal_z: f32) -> vec3<f32> {
    var base: vec3<f32>;

    if (category == 8u) {
        // River weir / embankment top slab: weathered pale river stone
        base = mix(vec3<f32>(0.68, 0.66, 0.62), vec3<f32>(0.75, 0.73, 0.68), h1);
        let grain = 0.95 + 0.10 * value_noise_2d(pos.xy * 0.35);
        return clamp(base * grain, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Churches, domes, cones, or historic landmarks -> patina copper green or dark slate
    if (category == 4u || roof_type == 3600u || roof_type == 3700u) {
        if (h1 < 0.68 || roof_type == 3700u) {
            base = mix(vec3<f32>(0.34, 0.56, 0.49), vec3<f32>(0.42, 0.63, 0.55), h2); // copper patina
        } else {
            base = mix(vec3<f32>(0.30, 0.34, 0.39), vec3<f32>(0.38, 0.42, 0.47), h2); // dark slate
        }
    } else if (roof_type == 1000u || normal_z > 0.985) {
        // Flat roofs: warm gravel / slate-gray membrane
        base = mix(vec3<f32>(0.56, 0.54, 0.51), vec3<f32>(0.68, 0.66, 0.62), h1);
        let gravel = 0.94 + 0.12 * value_noise_2d(pos.xy * 0.35);
        base = base * gravel;
    } else if (roof_type == 3400u || category == 6u) {
        // Mansard / palace roofs: mix of slate gray and deep terracotta
        if (h1 < 0.45) {
            base = mix(vec3<f32>(0.36, 0.39, 0.43), vec3<f32>(0.46, 0.49, 0.52), h2);
        } else {
            base = mix(vec3<f32>(0.66, 0.32, 0.23), vec3<f32>(0.76, 0.39, 0.27), h2);
        }
    } else {
        // Classic Bavarian terracotta pitched clay tile roofs (Satteldach 3100, Walmdach 3200, etc.)
        let idx = u32(floor(h1 * 5.0)) % 5u;
        if (idx == 0u) {
            base = vec3<f32>(0.73, 0.34, 0.24); // classic terracotta red
        } else if (idx == 1u) {
            base = vec3<f32>(0.78, 0.40, 0.27); // sunlit clay orange-red
        } else if (idx == 2u) {
            base = vec3<f32>(0.64, 0.30, 0.22); // aged deep brick tile
        } else if (idx == 3u) {
            base = vec3<f32>(0.70, 0.38, 0.28); // weathered sienna
        } else {
            base = vec3<f32>(0.58, 0.33, 0.27); // darker muted clay
        }
        // Subtle horizontal tile course striping along roof elevation
        let course = 0.96 + 0.06 * sin(pos.z * 7.5);
        let mottle = 0.95 + 0.10 * value_noise_2d(pos.xy * 0.22);
        base = base * course * mottle * (0.94 + 0.12 * h2);
    }

    return clamp(base, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_shadow_pcf(light_clip: vec4<f32>, ndotl: f32) -> f32 {
    let ndc = light_clip.xyz / light_clip.w;
    // WebGPU shadow texture UV: x in [0,1], y flipped (ndc.y = +1 is v = 0)
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let texel = cam.sun_dir_texel.w;
    let bias = max(0.00045 * (1.0 - ndotl), 0.00018);
    let depth = ndc.z - bias;

    // Deterministic 3x3 PCF kernel on world-snapped shadow map
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel;
            sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, uv + offset, depth);
        }
    }
    return sum / 9.0;
}

fn munich_foliage_color(category: u32, h1: f32, h2: f32, pos: vec3<f32>, n_z: f32) -> vec3<f32> {
    var base: vec3<f32>;
    if (category == 1u) {
        // Bavarian spruce / conifer
        base = mix(vec3<f32>(0.13, 0.28, 0.16), vec3<f32>(0.21, 0.37, 0.20), h1);
    } else {
        // Munich chestnut / linden / maple summer greens
        let idx = u32(floor(h1 * 5.0)) % 5u;
        if (idx == 0u) {
            base = vec3<f32>(0.23, 0.44, 0.17); // lush park green
        } else if (idx == 1u) {
            base = vec3<f32>(0.30, 0.50, 0.20); // sunlit linden green
        } else if (idx == 2u) {
            base = vec3<f32>(0.19, 0.38, 0.16); // deep chestnut green
        } else if (idx == 3u) {
            base = vec3<f32>(0.36, 0.52, 0.21); // warm yellow-green crown
        } else {
            base = vec3<f32>(0.25, 0.43, 0.21); // soft olive-green
        }
        base = base * (0.92 + 0.16 * h2);
    }
    // Subtle leafy dapple and crown-top lift for classic isometric canopy volume
    let dapple = 0.90 + 0.20 * value_noise_2d(pos.xy * 0.75 + vec2<f32>(pos.z * 0.55, 0.0));
    let crown_lift = 0.85 + 0.28 * clamp(n_z * 0.5 + 0.5, 0.0, 1.0);
    return clamp(base * dapple * crown_lift, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: MainVsOut) -> MainFsOut {
    var n = normalize(in.world_normal);
    // Ensure flipped CityGML faces always orient their shading normal toward the orthographic camera
    let view_dir = -normalize(cam.cam_fwd_flags.xyz);
    if (dot(n, view_dir) < 0.0) {
        n = -n;
    }

    let surface_kind = in.attr.x;
    let category = in.attr.y;
    let roof_type = in.attr.z;
    let b_hash = in.attr.w;

    let h1 = hash_u32_to_f32(b_hash);
    let h2 = hash_u32_to_f32(b_hash ^ 0x9e3779b9u);

    var albedo: vec3<f32>;
    var is_water = false;
    if (surface_kind == 0u) {
        // Ground / streets / parks / Isar river
        if (cam.cam_fwd_flags.w > 0.5) {
            let uv = (in.world_pos.xy - cam.dop20_uv_xform.xy) * cam.dop20_uv_xform.zw;
            let tex = textureSampleLevel(dop20_tex, dop20_sampler, uv, 0.0).rgb;
            if (tex.b > tex.r * 1.45 && tex.g > tex.r * 1.30) {
                is_water = true;
                let ripple = 0.94 + 0.12 * value_noise_2d(in.world_pos.xy * vec2<f32>(0.22, 0.55));
                albedo = tex * ripple;
            } else {
                let grain = 0.975 + 0.05 * value_noise_2d(in.world_pos.xy * 0.28);
                albedo = tex * grain;
            }
        } else {
            let cobble = 0.96 + 0.08 * value_noise_2d(in.world_pos.xy * 0.18);
            let macro_v = 0.96 + 0.07 * value_noise_2d(in.world_pos.xy * 0.03);
            albedo = vec3<f32>(0.73, 0.71, 0.66) * cobble * macro_v;
        }
    } else if (surface_kind == 2u) {
        if (category == 7u && cam.cam_fwd_flags.w > 0.5) {
            // CityGML 3D bridge deck: drape dedicated OSM bridge-deck road/sidewalk/tram texture!
            let uv = (in.world_pos.xy - cam.dop20_uv_xform.xy) * cam.dop20_uv_xform.zw;
            let tex = textureSampleLevel(bridge_tex, dop20_sampler, uv, 0.0).rgb;
            let grain = 0.975 + 0.05 * value_noise_2d(in.world_pos.xy * 0.28);
            albedo = tex * grain;
        } else {
            albedo = munich_roof_color(category, roof_type, h1, h2, in.world_pos, n.z);
            if (cam.cam_fwd_flags.w > 1.5) {
                let uv = (in.world_pos.xy - cam.dop20_uv_xform.xy) * cam.dop20_uv_xform.zw;
                let ortho = textureSampleLevel(dop20_tex, dop20_sampler, uv, 0.0).rgb;
                albedo = mix(albedo, ortho, 0.65);
            }
        }
    } else if (surface_kind == 4u) {
        albedo = munich_foliage_color(category, h1, h2, in.world_pos, n.z);
    } else if (surface_kind == 5u) {
        albedo = mix(vec3<f32>(0.26, 0.18, 0.12), vec3<f32>(0.36, 0.26, 0.18), h1);
    } else {
        albedo = munich_wall_color(category, h1, h2, in.world_pos);
    }

    // Lighting: warm directional sun + cool Bavarian sky / warm ground bounce hemisphere
    let sun_dir = normalize(cam.sun_dir_texel.xyz);
    let shade_n = select(n, vec3<f32>(0.0, 0.0, 1.0), is_water);
    let ndotl = max(dot(shade_n, sun_dir), 0.0);
    let shadow = sample_shadow_pcf(in.light_clip, ndotl);

    // Subtle directional differentiation on vertical walls even in shadow (classic iso readability)
    let side_fill = 0.5 + 0.5 * dot(shade_n, normalize(vec3<f32>(-0.6, 0.7, 0.35)));
    let sky_factor = clamp(shade_n.z * 0.5 + 0.5, 0.0, 1.0);
    let sky_col = vec3<f32>(0.68, 0.76, 0.88);
    let bounce_col = vec3<f32>(0.54, 0.50, 0.45);
    let ambient = mix(bounce_col, sky_col, sky_factor) * (0.46 + 0.14 * side_fill);

    let sun_col = vec3<f32>(1.04, 0.98, 0.88);
    let direct = sun_col * ndotl * (0.12 + 0.88 * shadow) * 0.78;

    var lit = albedo * (ambient + direct);
    if (is_water) {
        // Gentle specular sky glint across Isar ripples
        let glint = smoothstep(0.72, 0.96, value_noise_2d(in.world_pos.xy * vec2<f32>(0.35, 0.85)));
        lit = lit + vec3<f32>(0.10, 0.16, 0.18) * glint * (0.3 + 0.7 * shadow);
    }

    // Convert linear -> sRGB for crisp, accurate PNG output
    let srgb = pow(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));

    var out: MainFsOut;
    out.color = vec4<f32>(srgb, 1.0);
    // Pack normal in [-1,1] and normalized building/tree ID for crease/outline pass
    let id_tag = f32(b_hash & 0x0000ffffu) / 65535.0;
    out.normal_id = vec4<f32>(shade_n.x, shade_n.y, shade_n.z, id_tag);
    return out;
}

// ---------------- PASS 3: CREASE OUTLINE + 2x SSAA RESOLVE & CROP ----------------

struct ResolveUniform {
    // x = pad pixels in high-res buffer (16), y = ssaa factor (2), z = edge strength, w = unused
    params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> r_uni: ResolveUniform;
@group(0) @binding(1)
var hi_color: texture_2d<f32>;
@group(0) @binding(2)
var hi_normal_id: texture_2d<f32>;
@group(0) @binding(3)
var hi_depth: texture_depth_2d;

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    // Fullscreen triangle
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn sample_creased_hi(coord: vec2<i32>) -> vec3<f32> {
    let col = textureLoad(hi_color, coord, 0).rgb;
    let nid = textureLoad(hi_normal_id, coord, 0);
    let d0 = textureLoad(hi_depth, coord, 0);
    let n0 = nid.xyz;
    let id0 = nid.w;

    var edge = 0.0;
    let offsets = array<vec2<i32>, 4>(
        vec2<i32>(1, 0),
        vec2<i32>(-1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(0, -1),
    );

    for (var i = 0; i < 4; i = i + 1) {
        let nc = coord + offsets[i];
        let nid_n = textureLoad(hi_normal_id, nc, 0);
        let dn = textureLoad(hi_depth, nc, 0);

        // Normal discontinuity (roof ridges, wall corners, eaves)
        let ndot = dot(n0, nid_n.xyz);
        if (ndot < 0.82) {
            edge = max(edge, 0.55);
        }
        // Depth discontinuity (building silhouette over street/neighbor)
        let dz = abs(d0 - dn);
        if (dz > 0.0018) {
            edge = max(edge, 0.85);
        }
        // Building ID boundary (adjacent row houses along a street)
        if (abs(id0 - nid_n.w) > 0.00001) {
            edge = max(edge, 0.45);
        }
    }

    let strength = r_uni.params.z * edge;
    // Darken crease slightly toward warm charcoal for architectural clarity
    let outline_col = col * 0.62;
    return mix(col, outline_col, strength);
}

@fragment
fn fs_resolve(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pad = i32(r_uni.params.x);
    let base = vec2<i32>(i32(frag_pos.x) * 2 + pad, i32(frag_pos.y) * 2 + pad);

    // 2x2 supersampled box filter over crease-enhanced high-res pixels
    let c00 = sample_creased_hi(base + vec2<i32>(0, 0));
    let c10 = sample_creased_hi(base + vec2<i32>(1, 0));
    let c01 = sample_creased_hi(base + vec2<i32>(0, 1));
    let c11 = sample_creased_hi(base + vec2<i32>(1, 1));

    let avg = (c00 + c10 + c01 + c11) * 0.25;
    return vec4<f32>(avg, 1.0);
}
