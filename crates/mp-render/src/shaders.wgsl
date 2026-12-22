// WGSL shaders for Munich Pixel headless orthographic isometric renderer.
// Includes:
// 1. Shadow depth pass (vs_shadow)
// 2. Main architectural shaded G-buffer pass (vs_main / fs_main) with 8 Munich facade archetypes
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
    // Packed attrdata: x = surface_kind (0=ground,1=wall,2=roof,4=foliage,5=trunk,6=balc_slab,7=balc_rail,8=balc_door),
    // y = building_category, z = roof_type, w = building_hash
    @location(2) attr: vec4<u32>,
    // Wall local facade metrics: [u_along_wall, panel_width, z_above_ground, eave_above_ground]
    // Balcony door metrics: [u_01, door_w, v_01, door_h]
    @location(3) facade: vec4<f32>,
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
    @location(4) facade: vec4<f32>,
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
    out.facade = in.facade;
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

// ---------------- SHARED ARCHITECTURAL LAYOUT (MATCHES facades.rs) ----------------

fn select_archetype(category: u32, roof_type: u32, b_hash: u32) -> u32 {
    if (category == 4u) {
        return 7u;
    }
    let h = hash_u32_to_f32(b_hash ^ 0x99887766u);
    if (category == 6u || (category == 3u && h < 0.72)) {
        return 5u;
    }
    if (category == 5u || (category == 2u && roof_type == 1000u)) {
        return select(3u, 4u, h < 0.65);
    }
    if (roof_type == 1000u) {
        if (h < 0.48) {
            return 3u;
        } else if (h < 0.78) {
            return 4u;
        } else {
            return 6u;
        }
    }
    if (roof_type == 3400u) {
        if (h < 0.45) {
            return 5u;
        } else if (h < 0.80) {
            return 0u;
        } else {
            return 2u;
        }
    }
    if (h < 0.28) {
        return 0u;
    } else if (h < 0.50) {
        return 1u;
    } else if (h < 0.68) {
        return 2u;
    } else if (h < 0.83) {
        return 3u;
    } else if (h < 0.93) {
        return 5u;
    } else {
        return 6u;
    }
}

fn floor_params(b_hash: u32, eave_h: f32) -> vec2<f32> {
    let fh1 = hash_u32_to_f32(b_hash ^ 0x13579bdfu);
    let fh2 = hash_u32_to_f32(b_hash ^ 0x2468ace0u);
    let floor_h = 3.6 + fh1 * 0.55;
    let ground_h = select(0.0, 4.1 + fh2 * 0.55, eave_h >= 7.5);
    return vec2<f32>(ground_h, floor_h);
}

fn bay_layout(archetype: u32, b_hash: u32, panel_w: f32) -> vec3<f32> {
    let fh3 = hash_u32_to_f32(b_hash ^ 0x55aa33ccu);
    var target_bay = 4.5;
    var margin = 0.95;
    if (archetype == 0u) {
        target_bay = 4.0 + fh3 * 0.7;
        margin = 0.95;
    } else if (archetype == 1u) {
        target_bay = 4.4 + fh3 * 0.8;
        margin = 0.95;
    } else if (archetype == 2u) {
        target_bay = 6.0 + fh3 * 1.2;
        margin = 1.15;
    } else if (archetype == 3u) {
        target_bay = 5.4 + fh3 * 1.0;
        margin = 1.05;
    } else if (archetype == 4u) {
        target_bay = 4.5 + fh3 * 0.8;
        margin = 0.70;
    } else if (archetype == 5u) {
        target_bay = 4.4 + fh3 * 0.8;
        margin = 1.05;
    } else if (archetype == 6u) {
        target_bay = 5.8 + fh3 * 1.3;
        margin = 1.20;
    } else {
        target_bay = 5.5 + fh3 * 1.4;
        margin = 1.20;
    }
    let usable = panel_w - 2.0 * margin;
    if (usable < 1.2) {
        return vec3<f32>(0.0, target_bay, panel_w * 0.5);
    }
    let n_bays = max(1.0, round(usable / target_bay));
    let eff_bay = usable / n_bays;
    return vec3<f32>(n_bays, eff_bay, margin);
}

// Luminous daytime sky-reflective glazing (NEVER flat pitch-black holes!)
fn window_glass_color(u_01: f32, v_01: f32, cell_h: f32, is_modern: bool, pos: vec3<f32>) -> vec3<f32> {
    let v = clamp(v_01, 0.0, 1.0);
    var glass: vec3<f32>;
    if (is_modern) {
        glass = mix(vec3<f32>(0.125, 0.215, 0.305), vec3<f32>(0.270, 0.405, 0.525), v);
        let sheen = 0.5 + 0.5 * sin((pos.x + pos.y + pos.z * 1.35) * 0.42);
        glass = glass + vec3<f32>(0.045, 0.065, 0.080) * sheen;
    } else {
        glass = mix(vec3<f32>(0.095, 0.145, 0.210), vec3<f32>(0.205, 0.300, 0.410), v);
    }

    // Subtle per-window residential life: sheer pale curtains/blinds, warm room tint, or shaded room
    if (cell_h > 0.77) {
        // Pale cream sheer curtain or partially drawn upper venetian blind
        let in_blind = v > 0.54 || (cell_h > 0.89 && (u_01 < 0.30 || u_01 > 0.70));
        if (in_blind) {
            glass = mix(glass, vec3<f32>(0.54, 0.52, 0.47), 0.76);
        }
    } else if (cell_h > 0.62) {
        // Soft sunlit warm interior tone
        glass = mix(glass, vec3<f32>(0.29, 0.24, 0.18), 0.42);
    } else if (cell_h < 0.20) {
        // Deeper cool shaded interior slate-blue (still distinctly blue-slate, never pure black)
        glass = glass * 0.68;
    }

    // Subtle upper lintel recess shadow
    if (v > 0.86) {
        glass = glass * 0.78;
    }
    return clamp(glass, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Helper: draw a classic rectangular or arched window with crisp white outer frame + mullions.
// Returns vec4(rgb, kind): kind=0 wall untouched, kind=1 glass, kind=2 opaque frame/mullion/lintel.
fn draw_mullioned_window(
    du: f32,
    dz: f32,
    win_w: f32,
    win_h: f32,
    arched: bool,
    mullion_mode: u32, // 0=crossbar, 1=3-pane horizontal, 2=double vertical, 3=church tracery
    frame_col: vec3<f32>,
    stone_col: vec3<f32>,
    cell_h: f32,
    pos: vec3<f32>,
) -> vec4<f32> {
    let hw = win_w * 0.5;
    let frame_t = 0.22;

    // Protruding stone sill below & cornice lintel cap above (only for non-arched or subtle for arched)
    if (dz >= -0.26 && dz < 0.0 && abs(du) <= hw + 0.30) {
        return vec4<f32>(stone_col * 0.94, 2.0);
    }
    if (!arched && dz > win_h && dz <= win_h + 0.30 && abs(du) <= hw + 0.34) {
        return vec4<f32>(stone_col, 2.0);
    }

    // Check inside outer opening (including optional semicircular/pointed arch top)
    var in_outer = false;
    var in_glass = false;
    if (arched) {
        let arch_r = hw;
        let arch_z0 = max(0.0, win_h - arch_r);
        if (dz >= 0.0 && dz <= arch_z0 && abs(du) <= hw) {
            in_outer = true;
            in_glass = abs(du) <= hw - frame_t && dz >= frame_t;
        } else if (dz > arch_z0 && dz <= win_h + 0.02) {
            let rx = du / max(arch_r, 0.01);
            let ry = (dz - arch_z0) / max(arch_r, 0.01);
            let r2 = rx * rx + ry * ry;
            if (r2 <= 1.0) {
                in_outer = true;
                let inner_r = max(0.2, (arch_r - frame_t) / max(arch_r, 0.01));
                in_glass = r2 <= inner_r * inner_r;
            }
        }
        // Subtle stone architrave surround outside the arch
        if (!in_outer && dz >= 0.0 && dz <= win_h + 0.24) {
            let arch_z0_s = max(0.0, win_h - hw);
            if (dz <= arch_z0_s && abs(du) <= hw + 0.22) {
                return vec4<f32>(stone_col, 2.0);
            } else if (dz > arch_z0_s) {
                let r_ext = hw + 0.22;
                let rx = du / r_ext;
                let ry = (dz - arch_z0_s) / r_ext;
                if (rx * rx + ry * ry <= 1.0) {
                    return vec4<f32>(stone_col, 2.0);
                }
            }
        }
    } else {
        if (dz >= 0.0 && dz <= win_h && abs(du) <= hw) {
            in_outer = true;
            in_glass = abs(du) <= hw - frame_t && dz >= frame_t && dz <= win_h - frame_t;
        }
    }

    if (!in_outer) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    if (!in_glass) {
        return vec4<f32>(frame_col, 2.0);
    }

    let u_01 = clamp((du + hw) / max(win_w, 0.01), 0.0, 1.0);
    let v_01 = clamp(dz / max(win_h, 0.01), 0.0, 1.0);

    // Crisp inner white mullions (thick enough to survive 2x SSAA cleanly!)
    if (mullion_mode == 0u) {
        // Classic Munich Kreuzstockfenster: vertical center bar + upper horizontal transom
        let on_v = abs(du) < 0.12;
        let on_h = abs(v_01 - 0.64) * win_h < 0.11;
        if (on_v || on_h) {
            return vec4<f32>(frame_col, 2.0);
        }
    } else if (mullion_mode == 1u) {
        // Wide postwar 3-pane landscape window: two vertical dividers at 1/3 and 2/3
        let third = win_w / 3.0;
        if (abs(abs(du) - third * 0.5) < 0.13) {
            return vec4<f32>(frame_col, 2.0);
        }
    } else if (mullion_mode == 2u) {
        // Slender tall window: single horizontal transom + subtle center divider
        if (abs(v_01 - 0.58) * win_h < 0.11 || abs(du) < 0.10) {
            return vec4<f32>(frame_col, 2.0);
        }
    } else if (mullion_mode == 3u) {
        // Church lancet leaded tracery
        let on_v = abs(du) < 0.10;
        let on_h = fract(dz / 1.35) < 0.11;
        if (on_v || on_h) {
            return vec4<f32>(stone_col * 0.85, 2.0);
        }
        let church_glass = mix(vec3<f32>(0.11, 0.17, 0.25), vec3<f32>(0.24, 0.23, 0.20), 0.35 * sin(dz * 1.7 + cell_h * 6.0) * 0.5 + 0.25);
        return vec4<f32>(church_glass, 1.0);
    }

    let glass = window_glass_color(u_01, v_01, cell_h, false, pos);
    return vec4<f32>(glass, 1.0);
}

fn munich_wall_color(
    category: u32,
    roof_type: u32,
    b_hash: u32,
    h1: f32,
    h2: f32,
    pos: vec3<f32>,
    n: vec3<f32>,
    facade: vec4<f32>,
) -> vec4<f32> {
    var base: vec3<f32>;
    if (category == 7u) {
        // CityGML 3D bridge sides / stone piers / arches: Bavarian limestone ashlar masonry
        base = mix(vec3<f32>(0.76, 0.72, 0.65), vec3<f32>(0.82, 0.78, 0.70), h1);
        let course = select(1.0, 0.92, fract(pos.z / 1.15) < 0.16);
        let micro = 0.96 + 0.08 * value_noise_2d(pos.xy * 0.35 + vec2<f32>(pos.z * 0.4, 0.0));
        return vec4<f32>(clamp(base * course * micro, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
    } else if (category == 8u) {
        // River weirs, embankments, dams: weathered darker river stone / concrete
        base = mix(vec3<f32>(0.62, 0.60, 0.56), vec3<f32>(0.70, 0.68, 0.63), h1);
        let micro = 0.95 + 0.10 * value_noise_2d(pos.xy * 0.4);
        return vec4<f32>(clamp(base * micro, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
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
            base = vec3<f32>(0.83, 0.81, 0.77); // warm stone gray
        } else if (idx == 4u) {
            base = vec3<f32>(0.85, 0.73, 0.67); // muted rose-terracotta
        } else if (idx == 5u) {
            base = vec3<f32>(0.80, 0.83, 0.76); // pale sage plaster
        } else {
            base = vec3<f32>(0.87, 0.83, 0.73); // sandstone beige
        }
        base = base * (0.94 + 0.11 * h2);
    }

    let micro = 0.975 + 0.05 * value_noise_2d(pos.xy * 0.25 + vec2<f32>(pos.z * 0.2, 0.0));
    var col = base * micro;
    var is_win = 0.0;

    let u_local = facade.x;
    let panel_w = facade.y;
    let z_above = facade.z;
    let eave_h = facade.w;

    // Skip non-vertical walls or tiny wall slivers
    if (abs(n.z) >= 0.20 || panel_w < 2.2 || eave_h < 3.0) {
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
    }

    let arch = select_archetype(category, roof_type, b_hash);
    let fp = floor_params(b_hash, eave_h);
    let ground_h = fp.x;
    let floor_h = fp.y;

    let frame_col = vec3<f32>(0.96, 0.94, 0.90);
    let stone_col = mix(base, vec3<f32>(0.94, 0.92, 0.86), 0.68);
    let plinth_col = mix(base * 0.82, vec3<f32>(0.58, 0.56, 0.52), 0.42);

    // Subtle cornice right under the roof eaves
    if (abs(z_above - (eave_h - 0.18)) < 0.20) {
        col = mix(col, stone_col, 0.65);
    }

    // ---------------- ARCHETYPE 7: CHURCH / SACRED LANCET WINDOWS ----------------
    if (arch == 7u) {
        if (z_above < 1.1) {
            col = plinth_col;
        }
        if (eave_h >= 7.5 && panel_w >= 4.2) {
            let bl = bay_layout(7u, b_hash, panel_w);
            let n_bays = bl.x;
            let eff_bay = bl.y;
            let u_start = bl.z;
            if (n_bays >= 1.0 && u_local >= u_start && u_local <= panel_w - u_start) {
                let bay_idx = clamp(floor((u_local - u_start) / eff_bay), 0.0, n_bays - 1.0);
                let du = (u_local - u_start) - (bay_idx + 0.5) * eff_bay;
                let lancet_z0 = 3.2;
                let lancet_h = clamp(eave_h - 4.4, 3.0, 6.2);
                let cell_seed = b_hash ^ (u32(bay_idx + 10.0) * 0x85ebca6bu);
                let cell_h = hash_u32_to_f32(cell_seed);
                let res = draw_mullioned_window(
                    du, z_above - lancet_z0, 1.55, lancet_h, true, 3u, frame_col, stone_col, cell_h, pos
                );
                if (res.w > 0.5) {
                    col = res.rgb;
                    is_win = select(0.0, 1.0, res.w < 1.5);
                }
            }
        }
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
    }

    // ---------------- GABLE ATTIC ZONE (ABOVE EAVES) ----------------
    if (z_above >= eave_h - 0.25) {
        if (panel_w >= 5.8) {
            let du_mid = u_local - panel_w * 0.5;
            let dz_attic = z_above - (eave_h + 0.65);
            let cell_h = hash_u32_to_f32(b_hash ^ 0x77113355u);
            let res = draw_mullioned_window(
                du_mid, dz_attic, 1.45, 1.65, arch == 5u, 0u, frame_col, stone_col, cell_h, pos
            );
            if (res.w > 0.5) {
                col = res.rgb;
                is_win = select(0.0, 1.0, res.w < 1.5);
            }
        }
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
    }

    // ---------------- GROUND FLOOR (SOCKELGESCHOSS / SHOPFRONTS / ARCADES) ----------------
    if (ground_h > 0.0 && z_above < ground_h) {
        // Distinct darker limestone/granite plinth along bottom & pale Gesims cornice at top
        if (z_above < 0.72) {
            col = plinth_col;
        } else if (z_above > ground_h - 0.30) {
            col = mix(col, stone_col, 0.72);
        } else if (arch == 5u || arch == 0u) {
            // Subtle rusticated stone base courses on Gründerzeit & Neoclassical buildings
            let rust = select(1.0, 0.93, fract(z_above / 0.68) < 0.14);
            col = mix(col, plinth_col * 1.15, 0.25) * rust;
        }

        // Modern commercial/office lobby: tall glazed ground strip between structural stone piers
        if (arch == 4u) {
            let margin = 0.70;
            if (u_local >= margin && u_local <= panel_w - margin && z_above >= 0.45 && z_above <= ground_h - 0.45) {
                let u_rel = u_local - margin;
                let pier_mod = fract(u_rel / 4.8);
                let mull_mod = fract(u_rel / 1.6);
                if (pier_mod < 0.13) {
                    col = stone_col * 0.92;
                } else if (mull_mod < 0.12 || z_above < 0.68 || z_above > ground_h - 0.68) {
                    col = vec3<f32>(0.82, 0.84, 0.86);
                } else {
                    let v_01 = (z_above - 0.45) / max(ground_h - 0.90, 0.1);
                    let cell_h = hash_u32_to_f32(b_hash ^ (u32(floor(u_rel / 1.6)) * 0x9e3779b1u));
                    col = window_glass_color(mull_mod, v_01, cell_h, true, pos);
                    is_win = 1.0;
                }
            }
            return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
        }

        // Shopfront / Arcade / Residential Ground Bays
        let bl = bay_layout(arch, b_hash, panel_w);
        let n_bays = bl.x;
        let eff_bay = bl.y;
        let u_start = bl.z;
        if (n_bays >= 1.0 && u_local >= u_start && u_local <= panel_w - u_start) {
            let bay_idx = clamp(floor((u_local - u_start) / eff_bay), 0.0, n_bays - 1.0);
            let du = (u_local - u_start) - (bay_idx + 0.5) * eff_bay;
            let cell_seed = b_hash ^ (u32(bay_idx + 50.0) * 0x85ebca6bu) ^ 0x11223344u;
            let cell_h = hash_u32_to_f32(cell_seed);

            let has_shops = (category == 2u) || (arch == 5u) || (hash_u32_to_f32(b_hash ^ 0x44332211u) < 0.52);
            if (has_shops) {
                let shop_w = min(eff_bay * 0.70, select(2.85, 2.40, arch == 5u));
                let shop_z0 = select(0.55, 0.35, arch == 5u);
                let shop_h = clamp(ground_h - shop_z0 - 0.55, 2.2, 3.25);
                let is_arched_shop = (arch == 5u) || (arch == 0u) || (arch == 1u && h2 > 0.45);
                let res = draw_mullioned_window(
                    du, z_above - shop_z0, shop_w, shop_h, is_arched_shop, 2u, frame_col, stone_col, cell_h, pos
                );
                if (res.w > 0.5) {
                    col = res.rgb;
                    is_win = select(0.0, 1.0, res.w < 1.5);
                }

                // Crisp striped heritage shopfront/cafe awning on ~40% of Altstadt/Commercial shopfronts
                let has_awning = (arch == 0u || arch == 1u || arch == 2u)
                    && hash_u32_to_f32(b_hash ^ 0x77aa5511u) < 0.42;
                let awn_z0 = shop_z0 + shop_h - 0.62;
                let awn_z1 = shop_z0 + shop_h + 0.04;
                if (has_awning && abs(du) <= shop_w * 0.5 + 0.14 && z_above >= awn_z0 && z_above <= awn_z1) {
                    let awn_pick = u32(floor(hash_u32_to_f32(b_hash ^ 0x336699ccu) * 4.0)) % 4u;
                    var awn_main = vec3<f32>(0.52, 0.16, 0.16); // heritage burgundy
                    if (awn_pick == 1u) {
                        awn_main = vec3<f32>(0.15, 0.34, 0.21); // Bavarian forest green
                    } else if (awn_pick == 2u) {
                        awn_main = vec3<f32>(0.16, 0.24, 0.38); // classic Munich navy
                    } else if (awn_pick == 3u) {
                        awn_main = vec3<f32>(0.68, 0.44, 0.16); // warm golden ochre
                    }
                    let stripe = fract((du + 10.0) * 1.8) < 0.45;
                    col = select(awn_main, vec3<f32>(0.93, 0.91, 0.85), stripe);
                    is_win = 0.0;
                }
            } else {
                // Quiet residential ground floor: one timber entrance portal + elevated calm windows
                let door_bay = floor(n_bays * 0.5);
                if (abs(bay_idx - door_bay) < 0.1 && abs(du) <= 0.85 && z_above <= 2.95) {
                    if (abs(du) > 0.66 || z_above > 2.72) {
                        col = stone_col;
                    } else {
                        // Warm carved Bavarian oak entrance door
                        col = mix(vec3<f32>(0.24, 0.16, 0.11), vec3<f32>(0.34, 0.22, 0.14), h2);
                    }
                } else {
                    let res = draw_mullioned_window(
                        du, z_above - 1.35, 1.55, 1.95, false, 0u, frame_col, stone_col, cell_h, pos
                    );
                    if (res.w > 0.5) {
                        col = res.rgb;
                        is_win = select(0.0, 1.0, res.w < 1.5);
                    }
                }
            }
        }
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
    }

    // ---------------- UPPER FLOORS ----------------
    let z_upper = z_above - ground_h;
    let total_upper_h = max(eave_h - ground_h, 0.1);
    let n_upper_floors = max(1.0, floor((total_upper_h - 0.25) / floor_h));
    let floor_idx = floor(z_upper / floor_h);
    if (floor_idx < 0.0 || floor_idx >= n_upper_floors) {
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
    }
    let z_in_floor = z_upper - floor_idx * floor_h;

    // Subtle horizontal stringcourses / continuous sills on specific archetypes
    if ((arch == 0u || arch == 5u) && z_in_floor < 0.20) {
        col = mix(col, stone_col, 0.42);
    } else if (arch == 3u && z_in_floor >= 0.92 && z_in_floor <= 1.18) {
        // Postwar continuous pale concrete sill band
        col = mix(col, vec3<f32>(0.90, 0.89, 0.86), 0.65);
    }

    // ---- ARCHETYPE 4: MODERN COMMERCIAL / OFFICE RIBBON GLASS ----
    if (arch == 4u) {
        let margin = 0.70;
        let band_z0 = 1.10;
        let band_h = min(2.05, floor_h - 1.45);
        // Subtle architectural spandrel panel joint between floors
        if (z_in_floor < 0.14) {
            col = col * 0.90;
        }
        if (u_local >= margin && u_local <= panel_w - margin && z_in_floor >= band_z0 && z_in_floor <= band_z0 + band_h) {
            let u_rel = u_local - margin;
            let mull_w = 1.75;
            let m_idx = floor(u_rel / mull_w);
            let u_in_m = u_rel - m_idx * mull_w;
            let on_frame = z_in_floor < band_z0 + 0.18
                || z_in_floor > band_z0 + band_h - 0.18
                || u_in_m < 0.13
                || u_in_m > mull_w - 0.13;
            if (on_frame) {
                col = vec3<f32>(0.84, 0.86, 0.88); // crisp anodized light aluminium mullion
            } else {
                let v_01 = (z_in_floor - band_z0) / max(band_h, 0.1);
                let u_01 = u_in_m / mull_w;
                let cell_seed = b_hash ^ (u32(m_idx + 100.0) * 0x85ebca6bu) ^ (u32(floor_idx + 10.0) * 0xc2b2ae35u);
                let cell_h = hash_u32_to_f32(cell_seed);
                col = window_glass_color(u_01, v_01, cell_h, true, pos);
                is_win = 1.0;
            }
        }
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
    }

    // ---- BAY-BASED ARCHITECTURAL ARCHETYPES (0, 1, 2, 3, 5, 6) ----
    let bl = bay_layout(arch, b_hash, panel_w);
    let n_bays = bl.x;
    let eff_bay = bl.y;
    let u_start = bl.z;
    if (n_bays < 1.0 || u_local < u_start || u_local > panel_w - u_start) {
        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
    }

    let bay_idx = clamp(floor((u_local - u_start) / eff_bay), 0.0, n_bays - 1.0);
    let du = (u_local - u_start) - (bay_idx + 0.5) * eff_bay;
    let cell_seed = b_hash
        ^ (u32(bay_idx + 100.0) * 0x85ebca6bu)
        ^ (u32(floor_idx + 10.0) * 0xc2b2ae35u);
    let cell_h = hash_u32_to_f32(cell_seed);

    if (arch == 0u) {
        // Classic Munich Gründerzeit Kreuzstockfenster
        let win_w = min(1.72, eff_bay * 0.52);
        let win_h = min(2.22, floor_h - 1.25);
        let res = draw_mullioned_window(
            du, z_in_floor - 0.95, win_w, win_h, false, 0u, frame_col, stone_col, cell_h, pos
        );
        if (res.w > 0.5) {
            col = res.rgb;
            is_win = select(0.0, 1.0, res.w < 1.5);
        }
    } else if (arch == 1u) {
        // Altstadt / Biedermeier Shuttered Townhouse
        let win_w = min(1.48, eff_bay * 0.42);
        let win_h = min(2.05, floor_h - 1.30);
        let z0 = 1.00;
        let res = draw_mullioned_window(
            du, z_in_floor - z0, win_w, win_h, false, 0u, frame_col, stone_col, cell_h, pos
        );
        if (res.w > 0.5) {
            col = res.rgb;
            is_win = select(0.0, 1.0, res.w < 1.5);
        } else if (z_in_floor >= z0 && z_in_floor <= z0 + win_h) {
            // Flanking Bavarian wooden shutters (muted sage, heritage forest green, or slate-blue)
            let hw = win_w * 0.5;
            if (abs(du) > hw && abs(du) <= hw + 0.64) {
                let s_pick = u32(floor(hash_u32_to_f32(b_hash ^ 0x51a2b3c4u) * 3.0)) % 3u;
                var sh_col = vec3<f32>(0.24, 0.40, 0.29); // muted Bavarian sage-green
                if (s_pick == 1u) {
                    sh_col = vec3<f32>(0.15, 0.30, 0.20); // deep heritage green
                } else if (s_pick == 2u) {
                    sh_col = vec3<f32>(0.24, 0.34, 0.44); // Bavarian dusty slate-blue
                }
                let louver = select(1.0, 0.88, fract(z_in_floor * 5.0) < 0.35);
                col = sh_col * louver;
            }
        }
    } else if (arch == 2u) {
        // Twin Paired Doppelfenster (Lehel / Maximilianstraße style)
        let sub_w = min(1.25, eff_bay * 0.26);
        let pair_gap = 0.46;
        let offset = (sub_w + pair_gap) * 0.5;
        let win_h = min(2.15, floor_h - 1.25);
        let z0 = 0.95;
        // Shared wide stone lintel & sill spanning both twin windows
        let pair_hw = offset + sub_w * 0.5;
        if (z_in_floor >= z0 - 0.24 && z_in_floor < z0 && abs(du) <= pair_hw + 0.26) {
            col = stone_col * 0.94;
        } else if (z_in_floor > z0 + win_h && z_in_floor <= z0 + win_h + 0.30 && abs(du) <= pair_hw + 0.32) {
            col = stone_col;
        } else {
            let du_sub = select(du + offset, du - offset, du >= 0.0);
            let sub_seed = cell_seed ^ select(0x13u, 0x79u, du >= 0.0);
            let sub_h = hash_u32_to_f32(sub_seed);
            let res = draw_mullioned_window(
                du_sub, z_in_floor - z0, sub_w, win_h, false, 2u, frame_col, stone_col, sub_h, pos
            );
            if (res.w > 0.5) {
                col = res.rgb;
                is_win = select(0.0, 1.0, res.w < 1.5);
            }
        }
    } else if (arch == 3u) {
        // Postwar / Mid-Century Horizontal 3-Pane Landscape Windows
        let win_w = min(3.15, eff_bay * 0.68);
        let win_h = min(1.62, floor_h - 1.55);
        let z0 = 1.18;
        let res = draw_mullioned_window(
            du, z_in_floor - z0, win_w, win_h, false, 1u, frame_col, stone_col, cell_h, pos
        );
        if (res.w > 0.5) {
            col = res.rgb;
            is_win = select(0.0, 1.0, res.w < 1.5);
        }
    } else if (arch == 5u) {
        // Grand Neoclassical Palais / Civic: pilasters + arched Piano Nobile + smaller Mezzanin top floor
        if (abs(du) > eff_bay * 0.5 - 0.28) {
            col = mix(col, stone_col, 0.45); // subtle vertical stone pilaster between bays
        }
        let is_mezzanin = (n_upper_floors >= 3.0) && (floor_idx >= n_upper_floors - 1.0);
        let win_w = min(select(1.75, 1.45, is_mezzanin), eff_bay * 0.52);
        let win_h = min(select(2.35, 1.38, is_mezzanin), floor_h - 1.15);
        let z0 = select(0.92, 1.25, is_mezzanin);
        let res = draw_mullioned_window(
            du, z_in_floor - z0, win_w, win_h, !is_mezzanin, 0u, frame_col, stone_col, cell_h, pos
        );
        if (res.w > 0.5) {
            col = res.rgb;
            is_win = select(0.0, 1.0, res.w < 1.5);
        }
    } else {
        // Archetype 6: Quiet Minimalist Stucco + Vertical Stairwell (Treppenhaus) Glass Strip
        let stair_bay = floor(n_bays * 0.5);
        let is_stairwell = (panel_w >= 9.5) && (abs(bay_idx - stair_bay) < 0.1);
        if (is_stairwell) {
            if (abs(du) <= 0.85) {
                if (abs(du) > 0.66 || fract(z_above / 1.65) < 0.13) {
                    col = frame_col;
                } else {
                    // Pale frosted architectural stairwell glass blocks
                    let v_st = fract(z_above / 1.65);
                    col = mix(vec3<f32>(0.24, 0.34, 0.42), vec3<f32>(0.36, 0.46, 0.54), v_st);
                    is_win = 1.0;
                }
            }
        } else {
            let win_w = min(1.55, eff_bay * 0.40);
            let win_h = min(2.00, floor_h - 1.35);
            let res = draw_mullioned_window(
                du, z_in_floor - 1.02, win_w, win_h, false, 0u, frame_col, stone_col, cell_h, pos
            );
            if (res.w > 0.5) {
                col = res.rgb;
                is_win = select(0.0, 1.0, res.w < 1.5);
            }
        }
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), is_win);
}

// Flush 3D double French balcony door behind every 3D balcony (`surface_kind == 8u`)
fn munich_balcony_door_color(b_hash: u32, pos: vec3<f32>, facade: vec4<f32>) -> vec4<f32> {
    let u_01 = clamp(facade.x, 0.0, 1.0);
    let v_01 = clamp(facade.z, 0.0, 1.0);
    let frame_col = vec3<f32>(0.96, 0.94, 0.90);

    // Crisp white outer doorframe, vertical double-door center stile, and upper transom bar
    let on_outer = u_01 < 0.11 || u_01 > 0.89 || v_01 < 0.08 || v_01 > 0.90;
    let on_center = abs(u_01 - 0.50) < 0.065;
    let on_transom = abs(v_01 - 0.74) < 0.055;
    if (on_outer || on_center || on_transom) {
        return vec4<f32>(frame_col, 0.0);
    }

    let cell_seed = b_hash ^ u32(abs(pos.z) * 10.0) * 0xc2b2ae35u;
    let cell_h = hash_u32_to_f32(cell_seed);
    let glass = window_glass_color(u_01, v_01, cell_h, false, pos);
    return vec4<f32>(glass, 1.0);
}

fn munich_balcony_color(surface_kind: u32, h1: f32, h2: f32, pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (surface_kind == 6u) {
        // Balcony floor slab: crisp pale concrete/stone edge, darker shaded top deck inside railing
        let slab = mix(vec3<f32>(0.78, 0.76, 0.72), vec3<f32>(0.88, 0.86, 0.82), h1);
        let top_mod = select(1.0, 0.45, n.z > 0.5);
        return clamp(slab * top_mod, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // surface_kind == 7u: Architectural balcony railing / parapet (NO flowers!)
    if (h2 < 0.58) {
        // Crisp dark charcoal wrought-iron railing
        let bar = select(0.62, 1.0, fract((pos.x + pos.y) * 2.5) < 0.55);
        let iron = vec3<f32>(0.075, 0.085, 0.105) * bar;
        return clamp(iron, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    // Clean solid pale stone/plaster balustrade parapet
    let parapet = mix(vec3<f32>(0.86, 0.84, 0.79), vec3<f32>(0.93, 0.91, 0.86), h1);
    let cap_lift = select(1.0, 1.08, n.z > 0.5);
    return clamp(parapet * cap_lift, vec3<f32>(0.0), vec3<f32>(1.0));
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
    var is_window = false;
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
    } else if (surface_kind == 6u || surface_kind == 7u) {
        albedo = munich_balcony_color(surface_kind, h1, h2, in.world_pos, n);
    } else if (surface_kind == 8u) {
        let door_res = munich_balcony_door_color(b_hash, in.world_pos, in.facade);
        albedo = door_res.rgb;
        is_window = door_res.w > 0.5;
    } else {
        let wall_res = munich_wall_color(category, roof_type, b_hash, h1, h2, in.world_pos, n, in.facade);
        albedo = wall_res.rgb;
        is_window = wall_res.w > 0.5;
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

    var lit: vec3<f32>;
    if (is_window) {
        // Luminous sky-reflective glass: consistent architectural slate-blue on BOTH sunlit & shaded faces
        lit = albedo * (vec3<f32>(0.78, 0.85, 0.96) + direct * 0.28)
            + vec3<f32>(0.024, 0.042, 0.062) * (0.65 + 0.35 * side_fill);
    } else {
        lit = albedo * (ambient + direct);
    }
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
