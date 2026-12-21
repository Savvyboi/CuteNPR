mod gpu_context;
mod graph;
mod ipc;
mod passes;
mod scene;
mod watcher;

use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use interprocess::local_socket::{prelude::*, GenericNamespaced, ListenerOptions};
#[cfg(not(target_os = "windows"))]
use interprocess::local_socket::GenericFilePath;

use gpu_context::GpuContext;
use graph::RenderGraphExecutor;
use ipc::{read_frame, write_frame, ClientMessage, PixelFormat, ServerMessage, SharedPixelBuffer};
use scene::SceneState;
use watcher::ShaderWatcher;

struct EngineRuntime {
    gpu: GpuContext,
    scene: SceneState,
    executor: RenderGraphExecutor,
    watcher: Option<ShaderWatcher>,
}

impl EngineRuntime {
    fn new(gpu: GpuContext, shader_dir: Option<PathBuf>) -> Result<Self, String> {
        let scene = SceneState::new(&gpu.device, &gpu.queue);
        let executor = RenderGraphExecutor::new(&gpu.device, shader_dir.clone())?;
        let watcher = shader_dir
            .as_ref()
            .filter(|p| p.is_dir())
            .and_then(|p| match ShaderWatcher::new(p) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("[npr-engine] Warning: {e}");
                    None
                }
            });
        Ok(Self {
            gpu,
            scene,
            executor,
            watcher,
        })
    }
}

struct SessionState {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    max_aovs: u32,
    shm: Option<SharedPixelBuffer>,
    scratch_pixels: Vec<u8>,
    scene_synced: bool,
}

impl SessionState {
    fn new() -> Self {
        Self {
            width: 1,
            height: 1,
            pixel_format: PixelFormat::Rgba8,
            max_aovs: 8,
            shm: None,
            scratch_pixels: Vec::new(),
            scene_synced: false,
        }
    }
}

fn spawn_stdin_watchdog() {
    std::thread::Builder::new()
        .name("stdin-watchdog".to_string())
        .spawn(|| {
            let mut stdin = std::io::stdin();
            let mut buf = [0u8; 64];
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) => {
                        eprintln!("[npr-engine] stdin EOF detected, exiting cleanly.");
                        std::process::exit(0);
                    }
                    Ok(_) => continue,
                    Err(e) => {
                        eprintln!("[npr-engine] stdin read error ({e}), exiting cleanly.");
                        std::process::exit(0);
                    }
                }
            }
        })
        .expect("Failed to spawn stdin watchdog thread");
}

fn parse_args() -> (String, Option<PathBuf>) {
    let args: Vec<String> = std::env::args().collect();
    let mut ipc_name = String::from("npr_engine_default");
    let mut shader_dir = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc" if i + 1 < args.len() => {
                ipc_name = args[i + 1].clone();
                i += 2;
            }
            "--shader-dir" if i + 1 < args.len() => {
                shader_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    (ipc_name, shader_dir)
}

fn bind_listener(ipc_name: &str) -> std::io::Result<interprocess::local_socket::Listener> {
    #[cfg(target_os = "windows")]
    {
        let name = ipc_name.to_ns_name::<GenericNamespaced>()?;
        ListenerOptions::new().name(name).create_sync()
    }
    #[cfg(not(target_os = "windows"))]
    {
        let sock_path = format!("/tmp/{ipc_name}.sock");
        let _ = std::fs::remove_file(&sock_path);
        let name = sock_path.to_fs_name::<GenericFilePath>()?;
        ListenerOptions::new().name(name).create_sync()
    }
}

fn handle_message(
    msg: ClientMessage,
    rt: &mut EngineRuntime,
    session: &mut SessionState,
) -> (ServerMessage, bool) {
    match msg {
        ClientMessage::InitSession {
            width,
            height,
            shm_name,
            pixel_format,
            max_aovs,
        } => {
            let width = width.max(1);
            let height = height.max(1);
            let max_aovs = max_aovs.max(1);
            match SharedPixelBuffer::open(&shm_name, width, height, pixel_format, max_aovs) {
                Ok(shm) => {
                    session.width = width;
                    session.height = height;
                    session.pixel_format = pixel_format;
                    session.max_aovs = max_aovs;
                    let byte_size = SharedPixelBuffer::image_byte_size(
                        session.width,
                        session.height,
                        pixel_format,
                    );
                    session.scratch_pixels.resize(byte_size, 0);
                    session.shm = Some(shm);
                    rt.executor.taa_pass.reset_history();
                    rt.scene.reset_history();
                    (
                        ServerMessage::Ack {
                            ok: true,
                            message: format!("Session initialized {width}x{height} ({pixel_format:?})"),
                        },
                        false,
                    )
                }
                Err(e) => (
                    ServerMessage::Ack {
                        ok: false,
                        message: e,
                    },
                    false,
                ),
            }
        }
        ClientMessage::UpdateMesh {
            mesh_id,
            geometry_hash,
            positions_f32,
            normals_f32,
            uvs_f32,
            indices_u32,
        } => match rt.scene.upsert_mesh(
            &rt.gpu.device,
            mesh_id,
            geometry_hash,
            &positions_f32,
            &normals_f32,
            &uvs_f32,
            &indices_u32,
        ) {
            Ok(()) => (
                ServerMessage::Ack {
                    ok: true,
                    message: "mesh updated".to_string(),
                },
                false,
            ),
            Err(e) => (
                ServerMessage::Ack {
                    ok: false,
                    message: e,
                },
                false,
            ),
        },
        ClientMessage::UpdateTexture {
            texture_id,
            hash,
            width,
            height,
            rgba8,
            is_srgb,
        } => match rt.scene.upsert_texture(
            &rt.gpu.device,
            &rt.gpu.queue,
            texture_id,
            hash,
            width,
            height,
            &rgba8,
            is_srgb,
        ) {
            Ok(()) => (
                ServerMessage::Ack {
                    ok: true,
                    message: "texture updated".to_string(),
                },
                false,
            ),
            Err(e) => (
                ServerMessage::Ack {
                    ok: false,
                    message: e,
                },
                false,
            ),
        },
        ClientMessage::UpdateInstances { instances } => {
            rt.scene.set_instances(instances);
            session.scene_synced = true;
            (
                ServerMessage::Ack {
                    ok: true,
                    message: "instances updated".to_string(),
                },
                false,
            )
        }
        ClientMessage::UpdateMaterial {
            material_id,
            base_color,
            emission_color,
            emission_strength,
            roughness,
            metallic,
            alpha,
            alpha_mode,
            alpha_clip_threshold,
            texture_id,
            normal_texture_id,
            normal_strength,
            roughness_texture_id,
            metallic_texture_id,
            ramp_params,
            custom_wgsl_path,
        } => {
            rt.scene.upsert_material(
                material_id,
                base_color,
                emission_color,
                emission_strength,
                roughness,
                metallic,
                alpha,
                alpha_mode,
                alpha_clip_threshold,
                texture_id,
                normal_texture_id,
                normal_strength,
                roughness_texture_id,
                metallic_texture_id,
                ramp_params,
                custom_wgsl_path,
            );
            (
                ServerMessage::Ack {
                    ok: true,
                    message: "material updated".to_string(),
                },
                false,
            )
        }
        ClientMessage::UpdateLights { lights } => {
            rt.scene.set_lights(lights);
            (
                ServerMessage::Ack {
                    ok: true,
                    message: "lights updated".to_string(),
                },
                false,
            )
        }
        ClientMessage::UpdateCamera {
            view_mat4,
            proj_mat4,
            near,
            far,
            is_ortho,
            jitter_xy,
            world_bg,
        } => {
            rt.scene.camera.update(
                view_mat4, proj_mat4, near, far, is_ortho, jitter_xy, world_bg,
            );
            session.scene_synced = true;
            (
                ServerMessage::Ack {
                    ok: true,
                    message: "camera updated".to_string(),
                },
                false,
            )
        }
        ClientMessage::SetRenderGraph { graph_json } => {
            match rt.executor.set_graph(&rt.gpu.device, &graph_json) {
                Ok(()) => (
                    ServerMessage::Ack {
                        ok: true,
                        message: "graph updated".to_string(),
                    },
                    false,
                ),
                Err(e) => (
                    ServerMessage::Ack {
                        ok: false,
                        message: e,
                    },
                    false,
                ),
            }
        }
        ClientMessage::RenderFrame {
            frame_id,
            target_slot,
            requested_aovs,
            reset_history,
        } => {
            let t0 = Instant::now();
            let w = session.width;
            let h = session.height;
            let byte_size = SharedPixelBuffer::image_byte_size(w, h, session.pixel_format);
            if session.scratch_pixels.len() != byte_size {
                session.scratch_pixels.resize(byte_size, 0);
            }

            let changed = rt
                .watcher
                .as_ref()
                .map(|w| w.drain_changed())
                .unwrap_or_default();
            let (hot_reloaded, mut shader_errors) =
                rt.executor.handle_changed_shaders(&rt.gpu.device, &changed);

            let mut aov_offsets = HashMap::new();

            if !session.scene_synced && rt.scene.instances.is_empty() {
                if let Err(e) = rt.gpu.render_fallback_gradient(
                    w,
                    h,
                    frame_id,
                    session.pixel_format,
                    &mut session.scratch_pixels,
                ) {
                    shader_errors.push(ipc::ShaderError {
                        file: "gpu_context.rs".to_string(),
                        line: 0,
                        column: 0,
                        message: e,
                    });
                } else if let Some(shm) = session.shm.as_mut() {
                    let offset = shm.slot_base_offset(target_slot);
                    if let Err(e) = shm.write_bytes(offset, &session.scratch_pixels) {
                        shader_errors.push(ipc::ShaderError {
                            file: "ipc.rs".to_string(),
                            line: 0,
                            column: 0,
                            message: e,
                        });
                    } else {
                        aov_offsets.insert("Combined".to_string(), offset as u64);
                    }
                }
            } else {
                match rt.executor.execute_and_readback(
                    &rt.gpu.device,
                    &rt.gpu.queue,
                    &mut rt.scene,
                    w,
                    h,
                    session.pixel_format,
                    &requested_aovs,
                    reset_history,
                    &mut session.scratch_pixels,
                ) {
                    Ok(aov_buffers) => {
                        if let Some(shm) = session.shm.as_mut() {
                            let base = shm.slot_base_offset(target_slot);
                            for (idx, (name, bytes)) in aov_buffers.into_iter().enumerate() {
                                if idx >= session.max_aovs as usize {
                                    break;
                                }
                                let off = base + idx * byte_size;
                                if let Err(e) = shm.write_bytes(off, &bytes) {
                                    shader_errors.push(ipc::ShaderError {
                                        file: "ipc.rs".to_string(),
                                        line: 0,
                                        column: 0,
                                        message: e,
                                    });
                                    break;
                                }
                                aov_offsets.insert(name, off as u64);
                            }
                        }
                    }
                    Err(e) => {
                        shader_errors.push(ipc::ShaderError {
                            file: "graph/mod.rs".to_string(),
                            line: 0,
                            column: 0,
                            message: e,
                        });
                    }
                }
            }

            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (
                ServerMessage::FrameReady {
                    frame_id,
                    slot: target_slot % 2,
                    render_time_ms: elapsed_ms,
                    shader_errors,
                    aov_offsets,
                    hot_reloaded,
                },
                false,
            )
        }
        ClientMessage::Shutdown {} => (
            ServerMessage::Ack {
                ok: true,
                message: "shutting down".to_string(),
            },
            true,
        ),
    }
}

fn main() {
    spawn_stdin_watchdog();
    let (ipc_name, shader_dir) = parse_args();

    let gpu = match GpuContext::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[cutenpr-engine] Fatal GPU init error: {e}");
            std::process::exit(1);
        }
    };

    let mut rt = match EngineRuntime::new(gpu, shader_dir) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[cutenpr-engine] Fatal runtime init error: {e}");
            std::process::exit(1);
        }
    };

    let listener = match bind_listener(&ipc_name) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[cutenpr-engine] Failed to bind IPC '{ipc_name}': {e}");
            std::process::exit(1);
        }
    };

    #[cfg(not(target_os = "windows"))]
    struct SocketCleanup(String);
    #[cfg(not(target_os = "windows"))]
    impl Drop for SocketCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _sock_cleanup = SocketCleanup(format!("/tmp/{ipc_name}.sock"));

    println!("READY");
    let _ = std::io::stdout().flush();

    let mut session = SessionState::new();

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let mut reader = BufReader::new(&stream);
                let mut writer = BufWriter::new(&stream);
                loop {
                    match read_frame(&mut reader) {
                        Ok(Some(msg)) => {
                            let (resp, should_exit) = handle_message(msg, &mut rt, &mut session);
                            if let Err(e) = write_frame(&mut writer, &resp) {
                                eprintln!("[cutenpr-engine] IPC write error: {e}");
                                break;
                            }
                            if should_exit {
                                return;
                            }
                        }
                        Ok(None) => {
                            eprintln!("[cutenpr-engine] Client disconnected.");
                            break;
                        }
                        Err(e) => {
                            eprintln!("[cutenpr-engine] IPC read error: {e}");
                            break;
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[cutenpr-engine] Accept error: {e}");
            }
        }
    }
}
