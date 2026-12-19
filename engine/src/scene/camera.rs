use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

/// Converts OpenGL clip-space Z [-1, 1] to WebGPU Reversed-Z [1, 0].
pub fn gl_to_revz_matrix() -> Mat4 {
    Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, -0.5, 0.0, // col 2
        0.0, 0.0, 0.5, 1.0, // col 3
    ])
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub unjittered_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub near_far_ortho_jitter: [f32; 4],
    pub resolution_info: [f32; 4],
    pub world_bg: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct CameraState {
    pub view: Mat4,
    pub proj_gl: Mat4,
    pub near: f32,
    pub far: f32,
    pub is_ortho: bool,
    pub jitter_xy: [f32; 2],
    pub world_bg: [f32; 4],
    pub prev_unjittered_view_proj: Option<Mat4>,
}

impl Default for CameraState {
    fn default() -> Self {
        let view = Mat4::look_at_rh(Vec3::new(0.0, -4.0, 1.5), Vec3::ZERO, Vec3::Z);
        let proj_gl = Mat4::perspective_rh_gl(45.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        Self {
            view,
            proj_gl,
            near: 0.1,
            far: 100.0,
            is_ortho: false,
            jitter_xy: [0.0, 0.0],
            world_bg: [0.22, 0.28, 0.38, 1.0],
            prev_unjittered_view_proj: None,
        }
    }
}

impl CameraState {
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        view_mat4: [f32; 16],
        proj_mat4: [f32; 16],
        near: f32,
        far: f32,
        is_ortho: bool,
        jitter_xy: [f32; 2],
        world_bg: [f32; 4],
    ) {
        self.view = Mat4::from_cols_array(&view_mat4);
        self.proj_gl = Mat4::from_cols_array(&proj_mat4);
        self.near = near.max(1e-4);
        self.far = far.max(self.near + 1e-3);
        self.is_ortho = is_ortho;
        self.jitter_xy = jitter_xy;
        self.world_bg = world_bg;
    }

    pub fn build_uniform(&self, width: u32, height: u32, jitter_ndc: [f32; 2]) -> CameraUniform {
        let revz = gl_to_revz_matrix();
        let unjittered_proj = revz * self.proj_gl;
        let jitter_mat = Mat4::from_translation(Vec3::new(jitter_ndc[0], jitter_ndc[1], 0.0));
        let proj = jitter_mat * unjittered_proj;
        let view_proj = proj * self.view;
        let unjittered_view_proj = unjittered_proj * self.view;
        let inv_proj = if proj.determinant().abs() > 1e-12 {
            proj.inverse()
        } else {
            Mat4::IDENTITY
        };
        let prev_view_proj = self
            .prev_unjittered_view_proj
            .unwrap_or(unjittered_view_proj);
        let cam_world = if self.view.determinant().abs() > 1e-12 {
            self.view.inverse()
        } else {
            Mat4::IDENTITY
        };
        let pos = cam_world.col(3);

        CameraUniform {
            view: self.view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            prev_view_proj: prev_view_proj.to_cols_array_2d(),
            unjittered_view_proj: unjittered_view_proj.to_cols_array_2d(),
            camera_pos: [pos.x, pos.y, pos.z, 1.0],
            near_far_ortho_jitter: [
                self.near,
                self.far,
                if self.is_ortho { 1.0 } else { 0.0 },
                0.0,
            ],
            resolution_info: [
                width as f32,
                height as f32,
                1.0 / (width.max(1) as f32),
                1.0 / (height.max(1) as f32),
            ],
            world_bg: self.world_bg,
        }
    }

    pub fn advance_history(&mut self) {
        let unjittered_proj = gl_to_revz_matrix() * self.proj_gl;
        self.prev_unjittered_view_proj = Some(unjittered_proj * self.view);
    }
}
