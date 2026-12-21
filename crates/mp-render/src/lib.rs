use std::path::Path;

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use image::{ImageBuffer, Rgba};
use mp_core::{IsoProjection, MunichConfig, QuadrantCoord, UtmBounds, Vec3};
use mp_geo::{
    MeshVertex, TerrainGrid, load_bridge_atlas_for_utm_bounds, load_chunks_for_utm_bounds,
    load_foliage_chunks_for_utm_bounds, load_ground_atlas_for_utm_bounds, load_terrain,
};
use wgpu::util::DeviceExt;

const SHADOW_MAP_SIZE: u32 = 2048;
/// World-space meters per shadow map texel (exact power of 2, snapped globally for pixel-exact tile seams).
const SHADOW_TEXEL_M: f64 = 0.5;
/// Padding in final output pixels on each side of the high-res buffer (guarantees edge kernels
/// see identical neighbors right up to the tile border).
const RESOLVE_PAD_OUT_PX: u32 = 8;
const SSAA: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    meta: [u32; 4],
}

impl From<&MeshVertex> for GpuVertex {
    fn from(v: &MeshVertex) -> Self {
        Self {
            pos: v.pos,
            normal: v.normal,
            meta: [
                v.surface_kind as u32,
                v.building_category as u32,
                v.roof_type as u32,
                v.building_hash,
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    sun_dir_texel: [f32; 4],
    cam_fwd_flags: [f32; 4],
    dop20_uv_xform: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResolveUniform {
    params: [f32; 4],
}

pub struct RenderStats {
    pub adapter_name: String,
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub chunks_loaded: usize,
    pub triangles_rendered: usize,
}

pub struct TileRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    backend: String,
    shadow_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    cam_bgl: wgpu::BindGroupLayout,
    shadow_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    fallback_dop20_view: wgpu::TextureView,
    dop20_sampler: wgpu::Sampler,
}

impl TileRenderer {
    /// Initialize a headless `wgpu` renderer (prefers hardware Vulkan GPU, falls back to software).
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });

        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            Some(a) => a,
            None => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await
                .ok_or_else(|| anyhow!("no suitable wgpu GPU or software adapter found"))?,
        };

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend = format!("{:?}", info.backend);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("munich-pixel-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .context("failed to request wgpu device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("munich-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32x4,
                },
            ],
        };

        let shadow_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-pl-layout"),
            bind_group_layouts: &[&cam_bgl],
            push_constant_ranges: &[],
        });

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-pipeline"),
            layout: Some(&shadow_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: std::slice::from_ref(&vertex_layout),
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let main_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main-pl-layout"),
            bind_group_layouts: &[&cam_bgl, &shadow_bgl],
            push_constant_ranges: &[],
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("main-pipeline"),
            layout: Some(&main_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: std::slice::from_ref(&vertex_layout),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let resolve_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resolve-pl-layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });

        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("resolve-pipeline"),
            layout: Some(&resolve_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_resolve"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_resolve"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Reusable 2048x2048 shadow map texture & comparison sampler
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow-map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // 1x1 white fallback texture when no DOP20 GeoTIFF is loaded yet
        let fallback_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("dop20-fallback"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255u8, 255, 255, 255],
        );
        let fallback_dop20_view = fallback_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dop20_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dop20-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Self {
            device,
            queue,
            adapter_name,
            backend,
            shadow_pipeline,
            main_pipeline,
            resolve_pipeline,
            cam_bgl,
            shadow_bgl,
            resolve_bgl,
            shadow_view,
            shadow_sampler,
            fallback_dop20_view,
            dop20_sampler,
        })
    }

    pub fn adapter_info_string(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend)
    }

    /// Render a `2x2` generation tile (`1024x1024` by default) anchored at top-left quadrant `top_left`.
    pub fn render_tile_2x2(
        &self,
        cfg: &MunichConfig,
        cache_dir: impl AsRef<Path>,
        top_left: QuadrantCoord,
    ) -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, RenderStats)> {
        let proj = cfg.projection();
        let (min_u, max_u, min_v, max_v) = proj.tile_2x2_screen_rect(top_left);
        let out_size = cfg.grid.quadrant_px * 2;
        self.render_screen_rect(
            cfg,
            cache_dir.as_ref(),
            &proj,
            min_u,
            max_u,
            min_v,
            max_v,
            out_size,
            out_size,
        )
    }

    /// Render a single `512x512` quadrant `q`.
    pub fn render_quadrant(
        &self,
        cfg: &MunichConfig,
        cache_dir: impl AsRef<Path>,
        q: QuadrantCoord,
    ) -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, RenderStats)> {
        let proj = cfg.projection();
        let (min_u, max_u, min_v, max_v) = proj.quadrant_screen_rect(q);
        let out_size = cfg.grid.quadrant_px;
        self.render_screen_rect(
            cfg,
            cache_dir.as_ref(),
            &proj,
            min_u,
            max_u,
            min_v,
            max_v,
            out_size,
            out_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_screen_rect(
        &self,
        cfg: &MunichConfig,
        cache_dir: &Path,
        proj: &IsoProjection,
        min_u: f64,
        max_u: f64,
        min_v: f64,
        max_v: f64,
        out_w: u32,
        out_h: u32,
    ) -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, RenderStats)> {
        // Expand screen rect symmetrically by RESOLVE_PAD_OUT_PX so edge kernels match identically
        // across adjacent overlapping tiles.
        let mpp = (max_u - min_u) / (out_w as f64);
        let pad_m = (RESOLVE_PAD_OUT_PX as f64) * mpp;
        let pad_min_u = min_u - pad_m;
        let pad_max_u = max_u + pad_m;
        let pad_min_v = min_v - pad_m;
        let pad_max_v = max_v + pad_m;

        let hi_pad = RESOLVE_PAD_OUT_PX * SSAA;
        let hi_w = out_w * SSAA + 2 * hi_pad;
        let hi_h = out_h * SSAA + 2 * hi_pad;

        // Tile ground center in origin-relative meters (used to center ortho/shadow depth ranges so
        // tiles many kilometers from Marienplatz never depth-clip and keep full Depth32Float precision).
        let center_utm = proj.unproject_ground((min_u + max_u) * 0.5, (min_v + max_v) * 0.5);
        let center_rel = Vec3::new(
            center_utm.easting - proj.origin_e,
            center_utm.northing - proj.origin_n,
            0.0,
        );

        // Conservative UTM bounds for both camera view (up to 310m for Olympiaturm) and upwind shadow casters.
        let cam_utm =
            proj.screen_rect_utm_bounds(pad_min_u, pad_max_u, pad_min_v, pad_max_v, -25.0, 310.0);
        let query_utm = cam_utm.expand(240.0);
        // Leaner UTM bounds for draped ground & bridge textures (ground + bridge decks lie within ~[-25, 50]m).
        let ground_cam_utm =
            proj.screen_rect_utm_bounds(pad_min_u, pad_max_u, pad_min_v, pad_max_v, -25.0, 50.0);

        let chunks = load_chunks_for_utm_bounds(cache_dir, query_utm)
            .context("failed to load mesh chunks; run `munich-pixel ingest` first")?;
        let chunks_loaded = chunks.len();

        let terrain: Option<TerrainGrid> = load_terrain(cache_dir).ok();

        // Build combined GPU vertex/index buffers (buildings + global terrain).
        let mut vertices: Vec<GpuVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        // 1. Global terrain mesh first (catches shadows cleanly across streets, courtyards, Isar)
        if let Some(ref grid) = terrain {
            let (t_verts, t_idx) = grid.build_mesh_for_utm_bounds(query_utm);
            let base = vertices.len() as u32;
            vertices.extend(t_verts.iter().map(GpuVertex::from));
            indices.extend(t_idx.into_iter().map(|i| base + i));
        } else {
            append_flat_fallback_ground(cfg, query_utm, &mut vertices, &mut indices);
        }

        // 2. Building chunks (skip building GroundSurface polygons since global terrain covers ground)
        for chunk in &chunks {
            let base = vertices.len() as u32;
            vertices.extend(chunk.vertices.iter().map(GpuVertex::from));
            for tri in chunk.indices.chunks_exact(3) {
                let v0 = &chunk.vertices[tri[0] as usize];
                if v0.surface_kind == 0 {
                    continue;
                }
                indices.push(base + tri[0]);
                indices.push(base + tri[1]);
                indices.push(base + tri[2]);
            }
        }

        // 3. Optional OSM 3D foliage chunks (trees cast real shadows & occlude around buildings)
        let foliage_chunks = load_foliage_chunks_for_utm_bounds(cache_dir, query_utm)?;
        for chunk in &foliage_chunks {
            let base = vertices.len() as u32;
            vertices.extend(chunk.vertices.iter().map(GpuVertex::from));
            indices.extend(chunk.indices.iter().map(|&i| base + i));
        }

        let triangles_rendered = indices.len() / 3;

        let vb = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene-vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let ib = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene-ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        // Optional OSM stitched ground & bridge-deck atlases for visible camera area (globally aligned)
        let atlas_bounds = ground_cam_utm.expand(40.0);
        let ground_atlas = load_ground_atlas_for_utm_bounds(cache_dir, atlas_bounds)?;
        let (ground_tex_opt, ground_mode, uv_xform) = if let Some((
            rgba,
            atlas_w,
            atlas_h,
            rel_min_x,
            rel_min_y,
            span_x,
            span_y,
        )) = ground_atlas
        {
            let tex = self.device.create_texture_with_data(
                &self.queue,
                &wgpu::TextureDescriptor {
                    label: Some("osm-ground-atlas"),
                    size: wgpu::Extent3d {
                        width: atlas_w,
                        height: atlas_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &rgba,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (
                Some((tex, view)),
                1.0f32, // 1.0 = OSM ground texture (ground + 3D bridge decks, not building roofs)
                [rel_min_x, rel_min_y, 1.0 / span_x, 1.0 / span_y],
            )
        } else {
            (None, 0.0f32, [0.0, 0.0, 1.0, 1.0])
        };

        let bridge_atlas = load_bridge_atlas_for_utm_bounds(cache_dir, atlas_bounds)?;
        let bridge_tex_opt = bridge_atlas.map(|(rgba, atlas_w, atlas_h, _, _, _, _)| {
            let tex = self.device.create_texture_with_data(
                &self.queue,
                &wgpu::TextureDescriptor {
                    label: Some("osm-bridge-atlas"),
                    size: wgpu::Extent3d {
                        width: atlas_w,
                        height: atlas_h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &rgba,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        });

        // Build deterministic camera & world-snapped light view-projection matrices.
        let cam_center_z = center_rel.dot(proj.forward);
        let view_proj = build_ortho_vp(
            proj.right,
            proj.up,
            proj.forward,
            pad_min_u,
            pad_max_u,
            pad_min_v,
            pad_max_v,
            cam_center_z - 1200.0,
            cam_center_z + 1200.0,
        );

        let sun_dir = sun_direction(cfg.camera.sun_azimuth_deg, cfg.camera.sun_elevation_deg);
        let light_fwd = Vec3::new(-sun_dir.x, -sun_dir.y, -sun_dir.z);
        let light_right = light_fwd.cross(Vec3::new(0.0, 0.0, 1.0)).normalize();
        let light_up = light_right.cross(light_fwd).normalize();

        // Tile ground center in origin-relative meters, snapped to global shadow texel grid!
        let lc_x = (center_rel.dot(light_right) / SHADOW_TEXEL_M).round() * SHADOW_TEXEL_M;
        let lc_y = (center_rel.dot(light_up) / SHADOW_TEXEL_M).round() * SHADOW_TEXEL_M;
        let light_center_z = center_rel.dot(light_fwd);
        let shadow_half_span = (SHADOW_MAP_SIZE as f64) * SHADOW_TEXEL_M * 0.5;

        let light_view_proj = build_ortho_vp(
            light_right,
            light_up,
            light_fwd,
            lc_x - shadow_half_span,
            lc_x + shadow_half_span,
            lc_y - shadow_half_span,
            lc_y + shadow_half_span,
            light_center_z - 1200.0,
            light_center_z + 1200.0,
        );

        let cam_uniform = CameraUniform {
            view_proj,
            light_view_proj,
            sun_dir_texel: [
                sun_dir.x as f32,
                sun_dir.y as f32,
                sun_dir.z as f32,
                1.0 / (SHADOW_MAP_SIZE as f32),
            ],
            cam_fwd_flags: [
                proj.forward.x as f32,
                proj.forward.y as f32,
                proj.forward.z as f32,
                ground_mode,
            ],
            dop20_uv_xform: uv_xform,
        };

        let cam_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("camera-ubo"),
                contents: bytemuck::bytes_of(&cam_uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let ground_view_ref = ground_tex_opt
            .as_ref()
            .map(|(_, v)| v)
            .unwrap_or(&self.fallback_dop20_view);
        let bridge_view_ref = bridge_tex_opt
            .as_ref()
            .map(|(_, v)| v)
            .unwrap_or(ground_view_ref);

        let cam_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bg"),
            layout: &self.cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(ground_view_ref),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.dop20_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bridge_view_ref),
                },
            ],
        });

        let shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-bg"),
            layout: &self.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });

        // High-res G-buffer targets (2x SSAA + symmetric border pad)
        let hi_color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-color"),
            size: wgpu::Extent3d {
                width: hi_w,
                height: hi_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hi_normal_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-normal-id"),
            size: wgpu::Extent3d {
                width: hi_w,
                height: hi_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hi_depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-depth"),
            size: wgpu::Extent3d {
                width: hi_w,
                height: hi_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let hi_color_view = hi_color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hi_normal_view = hi_normal_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hi_depth_view = hi_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Final cropped output target (out_w x out_h)
        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("out-color"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let resolve_uni = ResolveUniform {
            params: [hi_pad as f32, SSAA as f32, 0.55, 0.0],
        };
        let resolve_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resolve-ubo"),
                contents: bytemuck::bytes_of(&resolve_uni),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let resolve_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve-bg"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resolve_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hi_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hi_normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&hi_depth_view),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile-render-encoder"),
            });

        // Pass 1: Shadow depth map
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow-pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if !indices.is_empty() {
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &cam_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
            }
        }

        // Pass 2: Main shaded G-buffer pass (2x SSAA + symmetric border pad)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main-pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hi_color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.72,
                                g: 0.70,
                                b: 0.65,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &hi_normal_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 1.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &hi_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if !indices.is_empty() {
                pass.set_pipeline(&self.main_pipeline);
                pass.set_bind_group(0, &cam_bg, &[]);
                pass.set_bind_group(1, &shadow_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..indices.len() as u32, 0, 0..1);
            }
        }

        // Pass 3: Crease-outline + 2x2 SSAA resolve & exact crop to out_w x out_h
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("resolve-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &resolve_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Copy final RGBA image back to CPU staging buffer
        let unpadded_bytes_per_row = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let staging_size = (padded_bytes_per_row * out_h) as wgpu::BufferAddress;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("GPU readback channel closed")?
            .context("failed to map GPU readback buffer")?;

        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((out_w * out_h * 4) as usize);
        for row in 0..out_h {
            let start = (row * padded_bytes_per_row) as usize;
            let end = start + (unpadded_bytes_per_row as usize);
            pixels.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();

        let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(out_w, out_h, pixels)
            .ok_or_else(|| anyhow!("failed to build ImageBuffer from GPU readback"))?;

        Ok((
            img,
            RenderStats {
                adapter_name: self.adapter_name.clone(),
                backend: self.backend.clone(),
                width: out_w,
                height: out_h,
                chunks_loaded,
                triangles_rendered,
            },
        ))
    }
}

/// Computes the unit vector pointing FROM the ground TOWARD the sun.
fn sun_direction(azimuth_deg: f64, elevation_deg: f64) -> Vec3 {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    Vec3::new(az.sin() * el.cos(), az.cos() * el.cos(), el.sin()).normalize()
}

/// Builds a column-major WebGPU orthographic view-projection matrix (`z in [0, 1]`).
#[allow(clippy::too_many_arguments)]
fn build_ortho_vp(
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    min_u: f64,
    max_u: f64,
    min_v: f64,
    max_v: f64,
    near_d: f64,
    far_d: f64,
) -> [[f32; 4]; 4] {
    let sx = 2.0 / (max_u - min_u);
    let sy = 2.0 / (max_v - min_v);
    let sz = 1.0 / (far_d - near_d);

    let tx = -(max_u + min_u) / (max_u - min_u);
    let ty = -(max_v + min_v) / (max_v - min_v);
    let tz = -near_d / (far_d - near_d);

    // Row 0: sx * right.x, sx * right.y, sx * right.z, tx
    // Row 1: sy * up.x,    sy * up.y,    sy * up.z,    ty
    // Row 2: sz * fwd.x,   sz * fwd.y,   sz * fwd.z,   tz
    // Row 3: 0,            0,            0,            1
    // Stored column-major for WGSL mat4x4<f32>:
    [
        [
            (sx * right.x) as f32,
            (sy * up.x) as f32,
            (sz * forward.x) as f32,
            0.0,
        ],
        [
            (sx * right.y) as f32,
            (sy * up.y) as f32,
            (sz * forward.y) as f32,
            0.0,
        ],
        [
            (sx * right.z) as f32,
            (sy * up.z) as f32,
            (sz * forward.z) as f32,
            0.0,
        ],
        [tx as f32, ty as f32, tz as f32, 1.0],
    ]
}

fn append_flat_fallback_ground(
    cfg: &MunichConfig,
    bounds: UtmBounds,
    vertices: &mut Vec<GpuVertex>,
    indices: &mut Vec<u32>,
) {
    let x0 = (bounds.min_e - cfg.map.origin_easting) as f32;
    let x1 = (bounds.max_e - cfg.map.origin_easting) as f32;
    let y0 = (bounds.min_n - cfg.map.origin_northing) as f32;
    let y1 = (bounds.max_n - cfg.map.origin_northing) as f32;
    let base = vertices.len() as u32;
    for &(x, y) in &[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
        vertices.push(GpuVertex {
            pos: [x, y, -0.2],
            normal: [0.0, 0.0, 1.0],
            meta: [0, 0, 0, 0],
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Compares the overlapping region of two adjacent `2x2` renders and returns `(max_channel_diff, mean_abs_diff)`.
pub fn compare_overlap_horizontal(
    left_tile: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    right_tile: &ImageBuffer<Rgba<u8>, Vec<u8>>,
) -> (u8, f64) {
    let half_w = left_tile.width() / 2;
    let h = left_tile.height();
    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    let mut count = 0u64;

    for y in 0..h {
        for x in 0..half_w {
            let p_a = left_tile.get_pixel(x + half_w, y).0;
            let p_b = right_tile.get_pixel(x, y).0;
            for c in 0..3 {
                let d = p_a[c].abs_diff(p_b[c]);
                max_diff = max_diff.max(d);
                sum_diff += d as u64;
                count += 1;
            }
        }
    }

    (max_diff, sum_diff as f64 / count.max(1) as f64)
}

/// Compares the vertical overlapping region between `(qx, qy)` and `(qx, qy+1)`.
pub fn compare_overlap_vertical(
    top_tile: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    bottom_tile: &ImageBuffer<Rgba<u8>, Vec<u8>>,
) -> (u8, f64) {
    let w = top_tile.width();
    let half_h = top_tile.height() / 2;
    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    let mut count = 0u64;

    for y in 0..half_h {
        for x in 0..w {
            let p_a = top_tile.get_pixel(x, y + half_h).0;
            let p_b = bottom_tile.get_pixel(x, y).0;
            for c in 0..3 {
                let d = p_a[c].abs_diff(p_b[c]);
                max_diff = max_diff.max(d);
                sum_diff += d as u64;
                count += 1;
            }
        }
    }

    (max_diff, sum_diff as f64 / count.max(1) as f64)
}
