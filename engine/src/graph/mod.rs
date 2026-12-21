pub mod compiler;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::gpu_context::aligned_bytes_per_row;
use crate::ipc::{PixelFormat, ShaderError, SharedPixelBuffer};
use crate::passes::blit::BlitPass;
use crate::passes::edge_detect::EdgeDetectPass;
use crate::passes::forward_alpha::ForwardAlphaPass;
use crate::passes::gbuffer::{GBufferPass, GBufferTargets};
use crate::passes::npr_lighting::NprLightingPass;
use crate::passes::shadows::ShadowsPass;
use crate::passes::stylize::StylizePass;
use crate::passes::taa::TaaPass;
use crate::scene::SceneState;
use compiler::{compile_builtin_with_common, validate_wgsl, CustomWgslPass};

const COMMON_WGSL_FALLBACK: &str = include_str!("../../shaders/common.wgsl");
const GBUFFER_WGSL_FALLBACK: &str = include_str!("../../shaders/gbuffer.wgsl");
const SHADOWS_WGSL_FALLBACK: &str = include_str!("../../shaders/shadows.wgsl");
const LIGHTING_WGSL_FALLBACK: &str = include_str!("../../shaders/npr_lighting.wgsl");
const EDGE_WGSL_FALLBACK: &str = include_str!("../../shaders/edge_detect.wgsl");
const STYLIZE_WGSL_FALLBACK: &str = include_str!("../../shaders/stylize.wgsl");
const FORWARD_ALPHA_WGSL_FALLBACK: &str = include_str!("../../shaders/forward_alpha.wgsl");
const TAA_WGSL_FALLBACK: &str = include_str!("../../shaders/taa.wgsl");
const ANIME_PRESET_FALLBACK: &str = include_str!("../../shaders/presets/anime.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceDecl {
    pub name: String,
    pub format: String,
    #[serde(default = "default_scale")]
    pub scale: f32,
}

fn default_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassNode {
    pub id: String,
    pub kind: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub inputs: HashMap<String, String>,
    #[serde(default)]
    pub outputs: HashMap<String, String>,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub wgsl_path: Option<String>,
}

fn default_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderGraphDef {
    pub name: String,
    #[serde(default)]
    pub resources: Vec<ResourceDecl>,
    pub passes: Vec<PassNode>,
    pub final_output: String,
    #[serde(default)]
    pub aovs: HashMap<String, String>,
}

/// Topologically sort enabled passes while handling both out-of-order producers and in-place passes.
pub fn toposort_passes(passes: &[PassNode]) -> Result<Vec<usize>, String> {
    let n = passes.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indegree = vec![0usize; n];
    let mut edges_seen: HashSet<(usize, usize)> = HashSet::new();

    // Map each resource to all enabled writer pass indices in declaration order.
    let mut writers: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, p) in passes.iter().enumerate() {
        if !p.enabled {
            continue;
        }
        for res_name in p.outputs.values() {
            writers.entry(res_name.clone()).or_default().push(idx);
        }
    }

    let mut add_edge = |u: usize, v: usize| {
        if u != v && edges_seen.insert((u, v)) {
            adj[u].push(v);
            indegree[v] += 1;
        }
    };

    for (idx, p) in passes.iter().enumerate() {
        if !p.enabled {
            continue;
        }
        let own_outputs: HashSet<&String> = p.outputs.values().collect();
        for res_name in p.inputs.values() {
            if let Some(wlist) = writers.get(res_name) {
                if own_outputs.contains(res_name) {
                    // In-place read-modify-write: depend on the writer immediately preceding idx.
                    if let Some(&prev) = wlist.iter().rev().find(|&&w| w < idx) {
                        add_edge(prev, idx);
                    }
                } else {
                    // Depend on latest writer before idx, or the final writer if declared later (out-of-order graph).
                    let prod = wlist
                        .iter()
                        .rev()
                        .find(|&&w| w < idx)
                        .or_else(|| wlist.last());
                    if let Some(&u) = prod {
                        add_edge(u, idx);
                    }
                }
            }
        }
        for res_name in p.outputs.values() {
            if let Some(wlist) = writers.get(res_name) {
                if let Some(&prev) = wlist.iter().rev().find(|&&w| w < idx) {
                    add_edge(prev, idx);
                }
            }
        }
    }

    // Kahn's algorithm preserving declaration priority
    let mut queue = VecDeque::new();
    for (idx, p) in passes.iter().enumerate() {
        if p.enabled && indegree[idx] == 0 {
            queue.push_back(idx);
        }
    }

    let mut order = Vec::new();
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    let enabled_count = passes.iter().filter(|p| p.enabled).count();
    if order.len() != enabled_count {
        return Err("Render graph contains a dependency cycle".to_string());
    }
    Ok(order)
}

pub struct TransientTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
}

pub struct ResourcePool {
    pub width: u32,
    pub height: u32,
    pub textures: HashMap<String, TransientTexture>,
}

impl ResourcePool {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            textures: HashMap::new(),
        }
    }

    pub fn ensure(&mut self, device: &wgpu::Device, width: u32, height: u32, graph: &RenderGraphDef) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width != w || self.height != h {
            self.textures.clear();
            self.width = w;
            self.height = h;
        }

        let mut needed: HashMap<String, wgpu::TextureFormat> = HashMap::new();
        for res in &graph.resources {
            needed.insert(res.name.clone(), parse_format(&res.format));
        }
        // Enforce pass-required output formats so mismatched declarations cannot panic pipelines.
        for p in &graph.passes {
            if !p.enabled {
                continue;
            }
            let ensure_out = |needed: &mut HashMap<String, wgpu::TextureFormat>,
                              name: &str,
                              fmt: wgpu::TextureFormat| {
                if !matches!(
                    name,
                    "g_albedo" | "g_normal" | "g_ids" | "g_motion" | "g_depth" | "shadow_atlas"
                ) {
                    needed.insert(name.to_string(), fmt);
                }
            };
            match p.kind.as_str() {
                "npr_lighting" => {
                    let lit = p.outputs.get("lit_color").map(|s| s.as_str()).unwrap_or("lit_color");
                    let mask = p
                        .outputs
                        .get("shadow_mask")
                        .map(|s| s.as_str())
                        .unwrap_or("shadow_mask");
                    ensure_out(&mut needed, lit, wgpu::TextureFormat::Rgba16Float);
                    ensure_out(&mut needed, mask, wgpu::TextureFormat::Rgba8Unorm);
                }
                "edge_detect" => {
                    let col = p.outputs.get("color").map(|s| s.as_str()).unwrap_or("outlined");
                    let edges = p.outputs.get("edge_mask").map(|s| s.as_str()).unwrap_or("edges");
                    ensure_out(&mut needed, col, wgpu::TextureFormat::Rgba16Float);
                    ensure_out(&mut needed, edges, wgpu::TextureFormat::Rgba8Unorm);
                }
                "stylize" => {
                    let col = p.outputs.get("color").map(|s| s.as_str()).unwrap_or("stylized");
                    ensure_out(&mut needed, col, wgpu::TextureFormat::Rgba16Float);
                }
                "forward_alpha" => {
                    let col = p
                        .outputs
                        .get("color")
                        .or_else(|| p.inputs.get("color"))
                        .map(|s| s.as_str())
                        .unwrap_or("outlined");
                    ensure_out(&mut needed, col, wgpu::TextureFormat::Rgba16Float);
                }
                "taa" => {
                    let col = p
                        .outputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or(&graph.final_output);
                    ensure_out(&mut needed, col, wgpu::TextureFormat::Rgba16Float);
                }
                "custom_wgsl" => {
                    let col = p.outputs.get("color").map(|s| s.as_str()).unwrap_or("final");
                    ensure_out(&mut needed, col, wgpu::TextureFormat::Rgba16Float);
                }
                _ => {
                    for (slot, res_name) in &p.outputs {
                        if matches!(
                            res_name.as_str(),
                            "g_albedo" | "g_normal" | "g_ids" | "g_motion" | "g_depth" | "shadow_atlas"
                        ) {
                            continue;
                        }
                        needed.entry(res_name.clone()).or_insert_with(|| match slot.as_str() {
                            "shadow_mask" | "edge_mask" => wgpu::TextureFormat::Rgba8Unorm,
                            _ => wgpu::TextureFormat::Rgba16Float,
                        });
                    }
                }
            }
        }
        if !matches!(
            graph.final_output.as_str(),
            "g_albedo" | "g_normal" | "g_ids" | "g_motion" | "g_depth"
        ) {
            needed
                .entry(graph.final_output.clone())
                .or_insert(wgpu::TextureFormat::Rgba16Float);
        }

        for (name, fmt) in needed {
            let recreate = match self.textures.get(&name) {
                Some(t) => t.format != fmt,
                None => true,
            };
            if recreate {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&name),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: fmt,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.textures.insert(
                    name,
                    TransientTexture {
                        texture: tex,
                        view,
                        format: fmt,
                    },
                );
            }
        }
    }
}

fn parse_format(s: &str) -> wgpu::TextureFormat {
    match s {
        "Rgba8Unorm" => wgpu::TextureFormat::Rgba8Unorm,
        "Rgba8UnormSrgb" => wgpu::TextureFormat::Rgba8UnormSrgb,
        "Rgba32Float" => wgpu::TextureFormat::Rgba32Float,
        "Rg16Float" => wgpu::TextureFormat::Rg16Float,
        "Rg32Uint" => wgpu::TextureFormat::Rg32Uint,
        "Depth32Float" => wgpu::TextureFormat::Depth32Float,
        _ => wgpu::TextureFormat::Rgba16Float,
    }
}

pub struct RenderGraphExecutor {
    shader_dir: Option<PathBuf>,
    common_wgsl: String,
    gbuffer_pass: GBufferPass,
    shadows_pass: ShadowsPass,
    lighting_pass: NprLightingPass,
    edge_pass: EdgeDetectPass,
    stylize_pass: StylizePass,
    forward_alpha_pass: ForwardAlphaPass,
    pub taa_pass: TaaPass,
    blit_pass: BlitPass,
    staging_buffers: Vec<wgpu::Buffer>,
    staging_buf_size: u64,
    gbuffer_targets: Option<GBufferTargets>,
    pool: ResourcePool,
    custom_passes: HashMap<String, CustomWgslPass>,
    failed_custom_shaders: HashSet<String>,
    graph: RenderGraphDef,
    sorted_order: Vec<usize>,
    persistent_errors: HashMap<String, ShaderError>,
}

impl RenderGraphExecutor {
    pub fn new(device: &wgpu::Device, shader_dir: Option<PathBuf>) -> Result<Self, String> {
        let common_wgsl = read_shader(&shader_dir, "common.wgsl", COMMON_WGSL_FALLBACK);
        let gbuf_src = read_shader(&shader_dir, "gbuffer.wgsl", GBUFFER_WGSL_FALLBACK);
        let shad_src = read_shader(&shader_dir, "shadows.wgsl", SHADOWS_WGSL_FALLBACK);
        let light_src = compile_builtin_with_common(
            device,
            &common_wgsl,
            "npr_lighting.wgsl",
            &read_shader(&shader_dir, "npr_lighting.wgsl", LIGHTING_WGSL_FALLBACK),
        )
        .map_err(|e| e.message)?;
        let edge_src = compile_builtin_with_common(
            device,
            &common_wgsl,
            "edge_detect.wgsl",
            &read_shader(&shader_dir, "edge_detect.wgsl", EDGE_WGSL_FALLBACK),
        )
        .map_err(|e| e.message)?;
        let stylize_src = compile_builtin_with_common(
            device,
            &common_wgsl,
            "stylize.wgsl",
            &read_shader(&shader_dir, "stylize.wgsl", STYLIZE_WGSL_FALLBACK),
        )
        .map_err(|e| e.message)?;
        let fwd_src = compile_builtin_with_common(
            device,
            &common_wgsl,
            "forward_alpha.wgsl",
            &read_shader(&shader_dir, "forward_alpha.wgsl", FORWARD_ALPHA_WGSL_FALLBACK),
        )
        .map_err(|e| e.message)?;
        let taa_src = read_shader(&shader_dir, "taa.wgsl", TAA_WGSL_FALLBACK);

        let gbuffer_pass = GBufferPass::new(device, &gbuf_src)?;
        let shadows_pass = ShadowsPass::new(device, &shad_src)?;
        let lighting_pass = NprLightingPass::new(device, &light_src)?;
        let edge_pass = EdgeDetectPass::new(device, &edge_src)?;
        let stylize_pass = StylizePass::new(device, &stylize_src)?;
        let forward_alpha_pass = ForwardAlphaPass::new(device, &fwd_src)?;
        let taa_pass = TaaPass::new(device, &taa_src)?;
        let blit_pass = BlitPass::new(device);

        let default_json = shader_dir
            .as_ref()
            .map(|d| d.join("presets").join("anime.json"))
            .and_then(|p| std::fs::read_to_string(p).ok())
            .unwrap_or_else(|| ANIME_PRESET_FALLBACK.to_string());
        let graph: RenderGraphDef = serde_json::from_str(&default_json)
            .map_err(|e| format!("Failed to parse default anime preset: {e}"))?;
        let sorted_order = toposort_passes(&graph.passes)?;

        Ok(Self {
            shader_dir,
            common_wgsl,
            gbuffer_pass,
            shadows_pass,
            lighting_pass,
            edge_pass,
            stylize_pass,
            forward_alpha_pass,
            taa_pass,
            blit_pass,
            staging_buffers: Vec::new(),
            staging_buf_size: 0,
            gbuffer_targets: None,
            pool: ResourcePool::new(),
            custom_passes: HashMap::new(),
            failed_custom_shaders: HashSet::new(),
            graph,
            sorted_order,
            persistent_errors: HashMap::new(),
        })
    }

    pub fn current_errors(&self) -> Vec<ShaderError> {
        let mut keys: Vec<&String> = self.persistent_errors.keys().collect();
        keys.sort();
        keys.into_iter()
            .filter_map(|k| self.persistent_errors.get(k).cloned())
            .collect()
    }

    pub fn set_graph(&mut self, device: &wgpu::Device, graph_json: &str) -> Result<(), String> {
        let graph: RenderGraphDef =
            serde_json::from_str(graph_json).map_err(|e| format!("Invalid graph JSON: {e}"))?;
        let order = toposort_passes(&graph.passes)?;

        // Pre-compile any custom_wgsl passes declared in the graph
        self.persistent_errors.retain(|k, _| !k.starts_with("custom:"));
        self.failed_custom_shaders.clear();
        for p in &graph.passes {
            if p.enabled && p.kind == "custom_wgsl" {
                if let Some(ref rel) = p.wgsl_path {
                    let err_key = format!("custom:{rel}");
                    if let Err(err) = self.compile_custom_shader(device, rel) {
                        self.persistent_errors.insert(err_key, err);
                        self.failed_custom_shaders.insert(rel.clone());
                    }
                }
            }
        }

        self.graph = graph;
        self.sorted_order = order;
        self.taa_pass.reset_history();
        Ok(())
    }

    fn resolve_shader_path(&self, rel_or_abs: &str) -> PathBuf {
        let p = Path::new(rel_or_abs);
        if p.is_absolute() && p.is_file() {
            return p.to_path_buf();
        }
        if let Some(ref dir) = self.shader_dir {
            let cand = dir.join(rel_or_abs);
            if cand.is_file() {
                return cand;
            }
            let cand_custom = dir.join("custom").join(rel_or_abs);
            if cand_custom.is_file() {
                return cand_custom;
            }
        }
        p.to_path_buf()
    }

    fn compile_custom_shader(
        &mut self,
        device: &wgpu::Device,
        rel_or_abs: &str,
    ) -> Result<(), ShaderError> {
        let path = self.resolve_shader_path(rel_or_abs);
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_or_abs)
            .to_string();
        let src = std::fs::read_to_string(&path).map_err(|e| ShaderError {
            file: label.clone(),
            line: 1,
            column: 1,
            message: format!("Failed to read shader '{}': {e}", path.display()),
        })?;
        let compiled = CustomWgslPass::compile(device, &self.common_wgsl, &label, &src)?;
        self.custom_passes.insert(rel_or_abs.to_string(), compiled);
        Ok(())
    }

    pub fn handle_changed_shaders(
        &mut self,
        device: &wgpu::Device,
        changed_paths: &[PathBuf],
    ) -> (bool, Vec<ShaderError>) {
        if changed_paths.is_empty() {
            return (false, self.current_errors());
        }
        let mut any_reloaded = false;

        let changed_names: HashSet<String> = changed_paths
            .iter()
            .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(|s| s.to_string()))
            .collect();

        let common_changed = changed_names.contains("common.wgsl");
        if common_changed {
            self.common_wgsl = read_shader(&self.shader_dir, "common.wgsl", COMMON_WGSL_FALLBACK);
            any_reloaded = true;
        }

        let recompile_gbuffer = changed_names.contains("gbuffer.wgsl");
        let recompile_shadows = changed_names.contains("shadows.wgsl");
        let recompile_lighting = common_changed || changed_names.contains("npr_lighting.wgsl");
        let recompile_edge = common_changed || changed_names.contains("edge_detect.wgsl");
        let recompile_stylize = common_changed || changed_names.contains("stylize.wgsl");
        let recompile_fwd = common_changed || changed_names.contains("forward_alpha.wgsl");
        let recompile_taa = changed_names.contains("taa.wgsl");

        if recompile_gbuffer {
            let s = read_shader(&self.shader_dir, "gbuffer.wgsl", GBUFFER_WGSL_FALLBACK);
            match validate_wgsl("gbuffer.wgsl", &s, 0).and_then(|_| {
                GBufferPass::new(device, &s).map_err(|m| ShaderError {
                    file: "gbuffer.wgsl".into(),
                    line: 1,
                    column: 1,
                    message: m,
                })
            }) {
                Ok(p) => {
                    self.gbuffer_pass = p;
                    self.persistent_errors.remove("builtin:gbuffer.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors.insert("builtin:gbuffer.wgsl".into(), e);
                }
            }
        }
        if recompile_shadows {
            let s = read_shader(&self.shader_dir, "shadows.wgsl", SHADOWS_WGSL_FALLBACK);
            match validate_wgsl("shadows.wgsl", &s, 0).and_then(|_| {
                ShadowsPass::new(device, &s).map_err(|m| ShaderError {
                    file: "shadows.wgsl".into(),
                    line: 1,
                    column: 1,
                    message: m,
                })
            }) {
                Ok(p) => {
                    self.shadows_pass = p;
                    self.persistent_errors.remove("builtin:shadows.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors.insert("builtin:shadows.wgsl".into(), e);
                }
            }
        }
        if recompile_lighting {
            let raw = read_shader(&self.shader_dir, "npr_lighting.wgsl", LIGHTING_WGSL_FALLBACK);
            match compile_builtin_with_common(device, &self.common_wgsl, "npr_lighting.wgsl", &raw)
                .and_then(|f| {
                    NprLightingPass::new(device, &f).map_err(|m| ShaderError {
                        file: "npr_lighting.wgsl".into(),
                        line: 1,
                        column: 1,
                        message: m,
                    })
                }) {
                Ok(p) => {
                    self.lighting_pass = p;
                    self.persistent_errors.remove("builtin:npr_lighting.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors
                        .insert("builtin:npr_lighting.wgsl".into(), e);
                }
            }
        }
        if recompile_edge {
            let raw = read_shader(&self.shader_dir, "edge_detect.wgsl", EDGE_WGSL_FALLBACK);
            match compile_builtin_with_common(device, &self.common_wgsl, "edge_detect.wgsl", &raw)
                .and_then(|f| {
                    EdgeDetectPass::new(device, &f).map_err(|m| ShaderError {
                        file: "edge_detect.wgsl".into(),
                        line: 1,
                        column: 1,
                        message: m,
                    })
                }) {
                Ok(p) => {
                    self.edge_pass = p;
                    self.persistent_errors.remove("builtin:edge_detect.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors
                        .insert("builtin:edge_detect.wgsl".into(), e);
                }
            }
        }
        if recompile_stylize {
            let raw = read_shader(&self.shader_dir, "stylize.wgsl", STYLIZE_WGSL_FALLBACK);
            match compile_builtin_with_common(device, &self.common_wgsl, "stylize.wgsl", &raw)
                .and_then(|f| {
                    StylizePass::new(device, &f).map_err(|m| ShaderError {
                        file: "stylize.wgsl".into(),
                        line: 1,
                        column: 1,
                        message: m,
                    })
                }) {
                Ok(p) => {
                    self.stylize_pass = p;
                    self.persistent_errors.remove("builtin:stylize.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors
                        .insert("builtin:stylize.wgsl".into(), e);
                }
            }
        }
        if recompile_fwd {
            let raw = read_shader(
                &self.shader_dir,
                "forward_alpha.wgsl",
                FORWARD_ALPHA_WGSL_FALLBACK,
            );
            match compile_builtin_with_common(device, &self.common_wgsl, "forward_alpha.wgsl", &raw)
                .and_then(|f| {
                    ForwardAlphaPass::new(device, &f).map_err(|m| ShaderError {
                        file: "forward_alpha.wgsl".into(),
                        line: 1,
                        column: 1,
                        message: m,
                    })
                }) {
                Ok(p) => {
                    self.forward_alpha_pass = p;
                    self.persistent_errors.remove("builtin:forward_alpha.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors
                        .insert("builtin:forward_alpha.wgsl".into(), e);
                }
            }
        }
        if recompile_taa {
            let s = read_shader(&self.shader_dir, "taa.wgsl", TAA_WGSL_FALLBACK);
            match validate_wgsl("taa.wgsl", &s, 0).and_then(|_| {
                TaaPass::new(device, &s).map_err(|m| ShaderError {
                    file: "taa.wgsl".into(),
                    line: 1,
                    column: 1,
                    message: m,
                })
            }) {
                Ok(p) => {
                    self.taa_pass = p;
                    self.persistent_errors.remove("builtin:taa.wgsl");
                    any_reloaded = true;
                }
                Err(e) => {
                    self.persistent_errors.insert("builtin:taa.wgsl".into(), e);
                }
            }
        }

        // Recompile any custom shaders referenced in the graph or cache that match changed paths
        let mut custom_keys: HashSet<String> = self.custom_passes.keys().cloned().collect();
        custom_keys.extend(self.failed_custom_shaders.iter().cloned());
        for p in &self.graph.passes {
            if p.kind == "custom_wgsl" {
                if let Some(ref w) = p.wgsl_path {
                    custom_keys.insert(w.clone());
                }
            }
        }
        for key in custom_keys {
            let resolved = self.resolve_shader_path(&key);
            let matches = changed_paths.iter().any(|cp| {
                let cp_name = cp.file_name().and_then(|s| s.to_str()).unwrap_or("");
                cp == &resolved
                    || cp.file_name() == resolved.file_name()
                    || (!cp_name.is_empty() && key.ends_with(cp_name))
            });
            if matches || common_changed {
                let err_key = format!("custom:{key}");
                match self.compile_custom_shader(device, &key) {
                    Ok(()) => {
                        self.persistent_errors.remove(&err_key);
                        self.failed_custom_shaders.remove(&key);
                        any_reloaded = true;
                    }
                    Err(e) => {
                        self.persistent_errors.insert(err_key, e);
                        self.failed_custom_shaders.insert(key);
                    }
                }
            }
        }

        (any_reloaded, self.current_errors())
    }

    fn ensure_staging_buffers(&mut self, device: &wgpu::Device, count: usize, buf_size: u64) {
        if self.staging_buf_size != buf_size {
            self.staging_buffers.clear();
            self.staging_buf_size = buf_size;
        }
        while self.staging_buffers.len() < count {
            self.staging_buffers.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback_staging_cached"),
                size: buf_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_and_write_shm(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &mut SceneState,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        requested_aovs: &[String],
        reset_history: bool,
        shm: Option<&mut SharedPixelBuffer>,
        target_slot: u32,
        max_aovs: u32,
    ) -> Result<HashMap<String, u64>, String> {
        let w = width.max(1);
        let h = height.max(1);

        if reset_history {
            self.taa_pass.reset_history();
            scene.reset_history();
        }
        let has_shadows = self
            .graph
            .passes
            .iter()
            .any(|p| p.enabled && p.kind == "shadows");
        if !has_shadows && (scene.lights_dirty || scene.light_gpu_list.len() != scene.lights.len()) {
            let unshadowed = ShadowsPass::build_unshadowed_lights(&scene.lights);
            scene.update_light_buffer(device, queue, unshadowed);
        }
        let has_taa = self.graph.passes.iter().any(|p| p.enabled && p.kind == "taa");
        let jitter = self.taa_pass.next_jitter_ndc(w, h, has_taa);

        scene.sync_gpu_buffers(device, queue, w, h, jitter);
        let cam_u = scene.camera.build_uniform(w, h, jitter);
        let near = scene.camera.near;
        let far = scene.camera.far;
        let inv_proj = cam_u.inv_proj;

        let need_gbuf = match &self.gbuffer_targets {
            Some(t) => t.width != w || t.height != h,
            None => true,
        };
        if need_gbuf {
            self.gbuffer_targets = Some(GBufferTargets::new(device, w, h));
        }
        self.pool.ensure(device, w, h, &self.graph);

        // Ensure any custom shaders in the graph are compiled once before taking immutable borrows
        let custom_paths: Vec<String> = self
            .graph
            .passes
            .iter()
            .filter(|p| p.enabled && p.kind == "custom_wgsl")
            .filter_map(|p| p.wgsl_path.clone())
            .collect();
        for wgsl_rel in custom_paths {
            if !self.custom_passes.contains_key(&wgsl_rel)
                && !self.failed_custom_shaders.contains(&wgsl_rel)
            {
                let err_key = format!("custom:{wgsl_rel}");
                match self.compile_custom_shader(device, &wgsl_rel) {
                    Ok(()) => {
                        self.persistent_errors.remove(&err_key);
                    }
                    Err(err) => {
                        self.persistent_errors.insert(err_key, err);
                        self.failed_custom_shaders.insert(wgsl_rel);
                    }
                }
            }
        }

        let gbuf = self.gbuffer_targets.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("render_graph_encoder"),
        });

        let order = self.sorted_order.clone();
        for pass_idx in order {
            let p = &self.graph.passes[pass_idx];
            if !p.enabled {
                continue;
            }
            match p.kind.as_str() {
                "shadows" => {
                    self.shadows_pass
                        .prepare_and_execute(device, queue, &mut encoder, scene);
                }
                "gbuffer" => {
                    self.gbuffer_pass
                        .execute(device, &mut encoder, scene, gbuf);
                }
                "npr_lighting" => {
                    let lit_name = p
                        .outputs
                        .get("lit_color")
                        .map(|s| s.as_str())
                        .unwrap_or("lit_color");
                    let mask_name = p
                        .outputs
                        .get("shadow_mask")
                        .map(|s| s.as_str())
                        .unwrap_or("shadow_mask");
                    let lit_view = &self
                        .pool
                        .textures
                        .get(lit_name)
                        .ok_or_else(|| format!("Missing render target '{lit_name}'"))?
                        .view;
                    let mask_view = &self
                        .pool
                        .textures
                        .get(mask_name)
                        .ok_or_else(|| format!("Missing render target '{mask_name}'"))?
                        .view;
                    self.lighting_pass.execute(
                        device,
                        queue,
                        &mut encoder,
                        scene,
                        gbuf,
                        &self.shadows_pass,
                        lit_view,
                        mask_view,
                        &p.params,
                    );
                }
                "edge_detect" => {
                    let in_name = p
                        .inputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("lit_color");
                    let out_name = p
                        .outputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("outlined");
                    let edges_name = p
                        .outputs
                        .get("edge_mask")
                        .map(|s| s.as_str())
                        .unwrap_or("edges");
                    let in_view = resolve_view_from(&self.pool, gbuf, in_name);
                    let out_view = &self
                        .pool
                        .textures
                        .get(out_name)
                        .ok_or_else(|| format!("Missing render target '{out_name}'"))?
                        .view;
                    let edges_view = &self
                        .pool
                        .textures
                        .get(edges_name)
                        .ok_or_else(|| format!("Missing render target '{edges_name}'"))?
                        .view;
                    self.edge_pass.execute(
                        device,
                        queue,
                        &mut encoder,
                        scene,
                        gbuf,
                        in_view,
                        out_view,
                        edges_view,
                        &p.params,
                    );
                }
                "stylize" => {
                    let in_name = p
                        .inputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("lit_color");
                    let mask_name = p
                        .inputs
                        .get("shadow_mask")
                        .map(|s| s.as_str())
                        .unwrap_or("shadow_mask");
                    let out_name = p
                        .outputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("stylized");
                    let in_view = resolve_view_from(&self.pool, gbuf, in_name);
                    let mask_view = self
                        .pool
                        .textures
                        .get(mask_name)
                        .map(|t| &t.view)
                        .unwrap_or(&gbuf.albedo_view);
                    let out_view = &self
                        .pool
                        .textures
                        .get(out_name)
                        .ok_or_else(|| format!("Missing render target '{out_name}'"))?
                        .view;
                    self.stylize_pass.execute(
                        device,
                        queue,
                        &mut encoder,
                        scene,
                        gbuf,
                        in_view,
                        mask_view,
                        out_view,
                        &p.params,
                    );
                }
                "forward_alpha" => {
                    let in_name = p
                        .inputs
                        .get("color")
                        .or_else(|| p.outputs.get("color"))
                        .map(|s| s.as_str())
                        .unwrap_or("outlined");
                    let out_name = p
                        .outputs
                        .get("color")
                        .or_else(|| p.inputs.get("color"))
                        .map(|s| s.as_str())
                        .unwrap_or("outlined");
                    let out_view = &self
                        .pool
                        .textures
                        .get(out_name)
                        .ok_or_else(|| format!("Missing render target '{out_name}'"))?
                        .view;
                    if in_name != out_name {
                        let in_view = resolve_view_from(&self.pool, gbuf, in_name);
                        self.blit_pass
                            .encode_copy_to_rgba16f(device, &mut encoder, in_view, out_view);
                    }
                    self.forward_alpha_pass
                        .execute(device, &mut encoder, scene, gbuf, out_view);
                }
                "taa" => {
                    let in_name = p
                        .inputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("outlined");
                    let out_name = p
                        .outputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or(&self.graph.final_output);
                    let in_view = resolve_view_from(&self.pool, gbuf, in_name);
                    let out_t = self
                        .pool
                        .textures
                        .get(out_name)
                        .ok_or_else(|| format!("Missing render target '{out_name}'"))?;
                    self.taa_pass.execute(
                        device,
                        queue,
                        &mut encoder,
                        w,
                        h,
                        in_view,
                        &gbuf.motion_view,
                        &out_t.texture,
                        &out_t.view,
                        &p.params,
                    );
                }
                "custom_wgsl" => {
                    let in_name = p
                        .inputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("lit_color");
                    let out_name = p
                        .outputs
                        .get("color")
                        .map(|s| s.as_str())
                        .unwrap_or("final");
                    let in_view = resolve_view_from(&self.pool, gbuf, in_name);
                    let out_view = &self
                        .pool
                        .textures
                        .get(out_name)
                        .ok_or_else(|| format!("Missing render target '{out_name}'"))?
                        .view;
                    if let Some(ref wgsl_rel) = p.wgsl_path {
                        if let Some(cpass) = self.custom_passes.get(wgsl_rel) {
                            cpass.execute(
                                device,
                                queue,
                                &mut encoder,
                                scene,
                                gbuf,
                                in_view,
                                out_view,
                                &p.params,
                            );
                        } else {
                            // Safe format-converting passthrough on compile failure so graph remains intact.
                            self.blit_pass
                                .encode_copy_to_rgba16f(device, &mut encoder, in_view, out_view);
                        }
                    } else {
                        self.blit_pass
                            .encode_copy_to_rgba16f(device, &mut encoder, in_view, out_view);
                    }
                }
                _ => {}
            }
        }

        let Some(shm) = shm else {
            queue.submit(Some(encoder.finish()));
            scene.advance_history();
            return Ok(HashMap::new());
        };

        // Batched single-submit readback with GPU Y-flip and direct copy into shared memory.
        let aovs: Vec<String> = if requested_aovs.is_empty() {
            vec!["Combined".to_string()]
        } else {
            requested_aovs
                .iter()
                .take(max_aovs.max(1) as usize)
                .cloned()
                .collect()
        };
        let to_srgb = pixel_format == PixelFormat::Rgba8;
        let bpp = pixel_format.bytes_per_pixel() as u32;
        let row_bytes = (w as usize) * (bpp as usize);
        let byte_size = row_bytes * (h as usize);
        let padded_row = aligned_bytes_per_row(w, bpp);
        let buf_size = (padded_row as u64) * (h as u64);

        self.blit_pass
            .ensure_readback_target(device, w, h, pixel_format);
        self.ensure_staging_buffers(device, aovs.len(), buf_size);

        let gbuf = self.gbuffer_targets.as_ref().unwrap();
        for (idx, aov_name) in aovs.iter().enumerate() {
            let res_name = if aov_name == "Combined" {
                self.graph.final_output.as_str()
            } else if let Some(mapped) = self.graph.aovs.get(aov_name) {
                mapped.as_str()
            } else {
                match aov_name.as_str() {
                    "CuteNPR_Albedo" | "NPR_Albedo" => "g_albedo",
                    "CuteNPR_Normal" | "NPR_Normal" => "g_normal",
                    "CuteNPR_Depth" | "NPR_Depth" => "g_depth",
                    _ => self.graph.final_output.as_str(),
                }
            };

            let (color_view, depth_view, mode, srgb_flag) = match res_name {
                "g_depth" => (None, Some(&gbuf.depth_view), 2u32, false),
                "g_normal" => (Some(&gbuf.normal_view), None, 1u32, false),
                "g_motion" => (Some(&gbuf.motion_view), None, 0u32, false),
                "g_albedo" => (Some(&gbuf.albedo_view), None, 0u32, to_srgb),
                other => {
                    let v = self
                        .pool
                        .textures
                        .get(other)
                        .map(|t| &t.view)
                        .unwrap_or(&gbuf.albedo_view);
                    (Some(v), None, 0u32, to_srgb)
                }
            };

            let readback_tex = self.blit_pass.encode_readback_blit(
                device,
                queue,
                &mut encoder,
                idx,
                color_view,
                depth_view,
                mode,
                srgb_flag,
                true,
                near,
                far,
                inv_proj,
                pixel_format,
            );
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: readback_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.staging_buffers[idx],
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }

        queue.submit(Some(encoder.finish()));

        let mut receivers = Vec::with_capacity(aovs.len());
        for buf in self.staging_buffers.iter().take(aovs.len()) {
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            receivers.push(rx);
        }
        device.poll(wgpu::Maintain::Wait);

        let mut map_ok = Vec::with_capacity(aovs.len());
        let mut first_err: Option<String> = None;
        for rx in receivers {
            match rx.recv() {
                Ok(Ok(())) => map_ok.push(true),
                Ok(Err(e)) => {
                    map_ok.push(false);
                    if first_err.is_none() {
                        first_err = Some(format!("Readback map_async error: {e}"));
                    }
                }
                Err(e) => {
                    map_ok.push(false);
                    if first_err.is_none() {
                        first_err = Some(format!("Readback channel error: {e}"));
                    }
                }
            }
        }

        let mut aov_offsets = HashMap::with_capacity(aovs.len());
        let base = shm.slot_base_offset(target_slot);
        let stride = padded_row as usize;
        for (idx, aov_name) in aovs.iter().enumerate() {
            if !map_ok[idx] {
                continue;
            }
            if first_err.is_none() {
                let off = base + idx * byte_size;
                match shm.slice_mut(off, byte_size) {
                    Ok(dst) => {
                        let mapped = self.staging_buffers[idx].slice(..).get_mapped_range();
                        if stride == row_bytes {
                            dst.copy_from_slice(&mapped[..byte_size]);
                        } else {
                            for y in 0..(h as usize) {
                                let src_off = y * stride;
                                let dst_off = y * row_bytes;
                                dst[dst_off..dst_off + row_bytes]
                                    .copy_from_slice(&mapped[src_off..src_off + row_bytes]);
                            }
                        }
                        drop(mapped);
                        aov_offsets.insert(aov_name.clone(), off as u64);
                    }
                    Err(e) => {
                        first_err = Some(e);
                    }
                }
            }
            self.staging_buffers[idx].unmap();
        }

        if let Some(e) = first_err {
            return Err(e);
        }

        scene.advance_history();
        Ok(aov_offsets)
    }

    fn _unused_resolve_marker(&self) {}
}

fn resolve_view_from<'a>(
    pool: &'a ResourcePool,
    gbuf: &'a GBufferTargets,
    name: &str,
) -> &'a wgpu::TextureView {
    match name {
        "g_albedo" => &gbuf.albedo_view,
        "g_normal" => &gbuf.normal_view,
        "g_ids" => &gbuf.ids_view,
        "g_motion" => &gbuf.motion_view,
        _ => pool
            .textures
            .get(name)
            .map(|t| &t.view)
            .unwrap_or(&gbuf.albedo_view),
    }
}

fn read_shader(shader_dir: &Option<PathBuf>, filename: &str, fallback: &str) -> String {
    if let Some(ref dir) = shader_dir {
        let p = dir.join(filename);
        if let Ok(s) = std::fs::read_to_string(p) {
            return s;
        }
    }
    fallback.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_toposort_anime_preset() {
        let preset = include_str!("../../shaders/presets/anime.json");
        let graph: RenderGraphDef = serde_json::from_str(preset).unwrap();
        let order = toposort_passes(&graph.passes).unwrap();
        let ids: Vec<&str> = order.iter().map(|&i| graph.passes[i].id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["shadows", "gbuffer", "lighting", "edges", "alpha", "taa"]
        );
    }

    #[test]
    fn test_toposort_detects_cycle() {
        let passes = vec![
            PassNode {
                id: "a".into(),
                kind: "stylize".into(),
                enabled: true,
                inputs: HashMap::from([("color".into(), "b_out".into())]),
                outputs: HashMap::from([("color".into(), "a_out".into())]),
                params: Value::Null,
                wgsl_path: None,
            },
            PassNode {
                id: "b".into(),
                kind: "stylize".into(),
                enabled: true,
                inputs: HashMap::from([("color".into(), "a_out".into())]),
                outputs: HashMap::from([("color".into(), "b_out".into())]),
                params: Value::Null,
                wgsl_path: None,
            },
        ];
        let err = toposort_passes(&passes).unwrap_err();
        assert!(err.contains("cycle"), "Expected cycle error, got: {err}");
    }
}
