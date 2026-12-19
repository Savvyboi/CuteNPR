use std::collections::HashMap;
use std::io::{self, Read, Write};
use serde::{Deserialize, Serialize};
use shared_memory::{Shmem, ShmemConf};

pub const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PixelFormat {
    Rgba8,
    Rgba32f,
}

impl PixelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            PixelFormat::Rgba8 => 4,
            PixelFormat::Rgba32f => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlphaMode {
    #[default]
    Opaque,
    Clip,
    Blend,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RampParams {
    pub shadow_tint: [f32; 4],
    pub rim_color: [f32; 4],
    pub rim_threshold: f32,
    pub rim_intensity: f32,
    pub specular_threshold: f32,
    pub specular_intensity: f32,
    pub cel_bands: u32,
    pub cel_smoothness: f32,
    pub outline_color: [f32; 4],
    #[serde(default)]
    pub use_override: bool,
}

impl Default for RampParams {
    fn default() -> Self {
        Self {
            shadow_tint: [0.42, 0.45, 0.58, 1.0],
            rim_color: [1.0, 0.96, 0.88, 1.0],
            rim_threshold: 0.65,
            rim_intensity: 0.35,
            specular_threshold: 0.92,
            specular_intensity: 0.45,
            cel_bands: 2,
            cel_smoothness: 0.04,
            outline_color: [0.06, 0.05, 0.08, 1.0],
            use_override: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceData {
    pub obj_id: u64,
    pub mesh_id: u64,
    pub material_id: u64,
    pub transform_mat4: [f32; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LightKind {
    Sun,
    Point,
    Spot,
    Area,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightData {
    pub id: u64,
    pub kind: LightKind,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    #[serde(default)]
    pub spot_size: f32,
    #[serde(default)]
    pub spot_blend: f32,
    #[serde(default)]
    pub light_group: String,
    #[serde(default = "default_true")]
    pub cast_shadow: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum ClientMessage {
    InitSession {
        width: u32,
        height: u32,
        shm_name: String,
        pixel_format: PixelFormat,
        #[serde(default = "default_max_aovs")]
        max_aovs: u32,
    },
    UpdateMesh {
        mesh_id: u64,
        geometry_hash: u64,
        #[serde(with = "serde_bytes")]
        positions_f32: Vec<u8>,
        #[serde(with = "serde_bytes")]
        normals_f32: Vec<u8>,
        #[serde(with = "serde_bytes")]
        uvs_f32: Vec<u8>,
        #[serde(with = "serde_bytes")]
        indices_u32: Vec<u8>,
    },
    UpdateTexture {
        texture_id: u64,
        hash: u64,
        width: u32,
        height: u32,
        #[serde(with = "serde_bytes")]
        rgba8: Vec<u8>,
    },
    UpdateInstances {
        instances: Vec<InstanceData>,
    },
    UpdateMaterial {
        material_id: u64,
        base_color: [f32; 4],
        emission_color: [f32; 3],
        emission_strength: f32,
        roughness: f32,
        metallic: f32,
        alpha: f32,
        #[serde(default)]
        alpha_mode: AlphaMode,
        #[serde(default = "default_alpha_clip")]
        alpha_clip_threshold: f32,
        texture_id: Option<u64>,
        #[serde(default)]
        ramp_params: RampParams,
        #[serde(default)]
        custom_wgsl_path: Option<String>,
    },
    UpdateLights {
        lights: Vec<LightData>,
    },
    UpdateCamera {
        view_mat4: [f32; 16],
        proj_mat4: [f32; 16],
        near: f32,
        far: f32,
        is_ortho: bool,
        jitter_xy: [f32; 2],
        #[serde(default = "default_world_bg")]
        world_bg: [f32; 4],
    },
    SetRenderGraph {
        graph_json: String,
    },
    RenderFrame {
        frame_id: u64,
        target_slot: u32,
        #[serde(default)]
        requested_aovs: Vec<String>,
        #[serde(default)]
        reset_history: bool,
    },
    Shutdown {},
}

fn default_max_aovs() -> u32 {
    8
}

fn default_alpha_clip() -> f32 {
    0.5
}

fn default_world_bg() -> [f32; 4] {
    [0.22, 0.28, 0.38, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderError {
    pub file: String,
    pub line: u32,
    pub column: u32,
    pub message: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum ServerMessage {
    Ack {
        ok: bool,
        message: String,
    },
    FrameReady {
        frame_id: u64,
        slot: u32,
        render_time_ms: f64,
        shader_errors: Vec<ShaderError>,
        aov_offsets: HashMap<String, u64>,
        hot_reloaded: bool,
    },
}

pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Option<ClientMessage>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid frame size: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    let msg: ClientMessage = rmp_serde::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("MessagePack decode error: {e}")))?;
    Ok(Some(msg))
}

pub fn write_frame<W: Write>(writer: &mut W, msg: &ServerMessage) -> io::Result<()> {
    let payload = rmp_serde::to_vec_named(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("MessagePack encode error: {e}")))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Response frame too large: {} > {}", payload.len(), MAX_FRAME_BYTES),
        ));
    }
    let len = payload.len() as u32;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()?;
    Ok(())
}

pub struct SharedPixelBuffer {
    shmem: Shmem,
    pub width: u32,
    pub height: u32,
    pub pixel_format: PixelFormat,
    pub max_aovs: u32,
}

impl SharedPixelBuffer {
    pub fn open(
        shm_name: &str,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        max_aovs: u32,
    ) -> Result<Self, String> {
        let conf = ShmemConf::new();
        #[cfg(target_os = "windows")]
        let shmem = conf
            .os_id(shm_name)
            .allow_raw(true)
            .open()
            .map_err(|e| format!("Failed to open Windows shared memory '{shm_name}': {e}"))?;

        #[cfg(not(target_os = "windows"))]
        let shmem = {
            let os_name = if shm_name.starts_with('/') {
                shm_name.to_string()
            } else {
                format!("/{shm_name}")
            };
            conf.os_id(&os_name)
                .open()
                .map_err(|e| format!("Failed to open POSIX shared memory '{os_name}': {e}"))?
        };

        let width = width.max(1);
        let height = height.max(1);
        let max_aovs = max_aovs.max(1);
        let required = Self::slot_stride_checked(width, height, pixel_format, max_aovs)
            .and_then(|s| s.checked_mul(2))
            .ok_or_else(|| {
                format!(
                    "Shared memory size overflow for {width}x{height} ({pixel_format:?}, max_aovs={max_aovs})"
                )
            })?;
        if shmem.len() < required {
            return Err(format!(
                "Shared memory too small: got {} bytes, need at least {} bytes",
                shmem.len(),
                required
            ));
        }

        Ok(Self {
            shmem,
            width,
            height,
            pixel_format,
            max_aovs,
        })
    }

    pub fn image_byte_size_checked(width: u32, height: u32, pixel_format: PixelFormat) -> Option<usize> {
        (width.max(1) as usize)
            .checked_mul(height.max(1) as usize)?
            .checked_mul(pixel_format.bytes_per_pixel())
    }

    pub fn image_byte_size(width: u32, height: u32, pixel_format: PixelFormat) -> usize {
        Self::image_byte_size_checked(width, height, pixel_format).unwrap_or(0)
    }

    pub fn slot_stride_checked(
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
        max_aovs: u32,
    ) -> Option<usize> {
        Self::image_byte_size_checked(width, height, pixel_format)?
            .checked_mul(max_aovs.max(1) as usize)
    }

    pub fn slot_stride(width: u32, height: u32, pixel_format: PixelFormat, max_aovs: u32) -> usize {
        Self::slot_stride_checked(width, height, pixel_format, max_aovs).unwrap_or(0)
    }

    pub fn slot_base_offset(&self, slot: u32) -> usize {
        let slot_idx = (slot % 2) as usize;
        slot_idx * Self::slot_stride(self.width, self.height, self.pixel_format, self.max_aovs)
    }

    pub fn write_bytes(&mut self, byte_offset: usize, data: &[u8]) -> Result<(), String> {
        let end = byte_offset.saturating_add(data.len());
        let cap = self.shmem.len();
        if end > cap {
            return Err(format!(
                "Shared memory write out of bounds: {end} > {cap}"
            ));
        }
        unsafe {
            let slice = self.shmem.as_slice_mut();
            slice[byte_offset..end].copy_from_slice(data);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_frame_roundtrip_named_maps() {
        let msg = ServerMessage::FrameReady {
            frame_id: 7,
            slot: 1,
            render_time_ms: 1.25,
            shader_errors: vec![ShaderError {
                file: "test.wgsl".to_string(),
                line: 10,
                column: 4,
                message: "syntax error".to_string(),
            }],
            aov_offsets: HashMap::from([("Combined".to_string(), 0)]),
            hot_reloaded: false,
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        let len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, buf.len() - 4);
        let decoded: serde_json::Value = rmp_serde::from_slice(&buf[4..]).unwrap();
        assert_eq!(decoded["type"], "FrameReady");
        assert_eq!(decoded["frame_id"], 7);
        assert_eq!(decoded["shader_errors"][0]["line"], 10);
    }

    #[test]
    fn test_client_message_decode() {
        let json = serde_json::json!({
            "type": "RenderFrame",
            "frame_id": 42,
            "target_slot": 0,
            "requested_aovs": ["Combined"],
            "reset_history": true
        });
        let encoded = rmp_serde::to_vec_named(&json).unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        framed.extend_from_slice(&encoded);
        let mut cur = Cursor::new(framed);
        match read_frame(&mut cur).unwrap().unwrap() {
            ClientMessage::RenderFrame {
                frame_id,
                target_slot,
                requested_aovs,
                reset_history,
            } => {
                assert_eq!(frame_id, 42);
                assert_eq!(target_slot, 0);
                assert_eq!(requested_aovs, vec!["Combined"]);
                assert!(reset_history);
            }
            other => panic!("Unexpected message: {other:?}"),
        }
    }
}
