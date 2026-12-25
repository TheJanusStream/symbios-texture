//! Wood-panelling (wainscoting) texture generator.
//!
//! A frame of rails and stiles round raised panels.  The grain runs the way
//! each piece of wood was cut: along the rails, up the stiles, and
//! along the longer side of a panel.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{fbm, perlin},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`WainscotingGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct WainscotingConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Horizontal panel divisions \[1, 4\].
    pub panels_x: usize,
    /// Vertical panel divisions \[1, 4\].
    pub panels_y: usize,
    /// Rail/stile (frame member) width as fraction of panel cell \[0.05, 0.35\].
    pub frame_width: f64,
    /// Panel inset depth: how recessed the central panel face is \[0, 0.15\].
    pub panel_inset: f64,
    /// Wood grain spatial frequency \[4, 24\].
    pub grain_scale: f64,
    /// Grain domain-warp strength \[0, 0.8\].
    pub grain_warp: f64,
    /// Light wood colour in linear RGB \[0, 1\].
    pub color_wood_light: [f32; 3],
    /// Dark grain colour in linear RGB \[0, 1\].
    pub color_wood_dark: [f32; 3],
    /// Optional ageing pass — wear on exposed edges, grime in the
    /// recesses, corrosion and run-off streaks.
    ///
    /// Defaults to disabled, so the surface is unchanged until a layer
    /// is turned up.
    #[serde(default)]
    pub weathering: WeatheringConfig,
    /// Normal-map strength.
    pub normal_strength: f32,
}

impl Default for WainscotingConfig {
    fn default() -> Self {
        Self {
            seed: 37,
            panels_x: 1,
            panels_y: 2,
            frame_width: 0.20,
            panel_inset: 0.06,
            grain_scale: 10.0,
            grain_warp: 0.30,
            color_wood_light: [0.65, 0.44, 0.20],
            color_wood_dark: [0.28, 0.16, 0.07],
            weathering: WeatheringConfig::default(),
            normal_strength: 4.0,
        }
    }
}

/// Procedural wood-panelling (wainscoting) texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`WainscotingConfig`].  Construct
/// via [`WainscotingGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::wainscoting` task for non-blocking generation.
pub struct WainscotingGenerator {
    config: WainscotingConfig,
}

/// The heights carry their own scale: the old inset was drawn a tenth as deep as
/// a panel is, which is why no panel was to be seen.
const RELIEF: f32 = 1.0;

impl WainscotingGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: WainscotingConfig) -> Self {
        Self { config }
    }

    fn mean(&self) -> [f64; 3] {
        mean_between(
            self.config.color_wood_dark,
            self.config.color_wood_light,
            0.5,
        )
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        let (nx, ny) = (c.panels_x.max(1), c.panels_y.max(1));
        let frame = (c.frame_width * 0.5).clamp(0.01, 0.48);
        // Grain lines across a board, and how slowly they change along it.
        let across = (TAU * c.grain_scale * 0.8)
            .min(texels as f64 / 3.0)
            .max(6.0);
        let along = (across * 0.08).max(2.0);
        let bend = c.grain_warp * 0.05;
        // The groove round a panel and the slope up to its raised field, as
        // shares of the cell.
        let groove = 0.018 + 0.05 * frame;
        let slope = 0.35 * frame + 0.03;

        // A panel's grain runs along its longer side.
        let lying = ny > nx;

        Drawing::new(width, height, |x, y, u, v| {
            let (cu, cv) = (u * nx as f64, v * ny as f64);
            let (px, py) = (cu.floor(), cv.floor());
            let (dx, dy) = ((cu - px - 0.5).abs(), (cv - py - 0.5).abs());
            let (in_u, in_v) = (0.5 - frame - dx, 0.5 - frame - dy);
            let inside = in_u.min(in_v);
            // Rails run between the stiles, as a joiner builds it.
            let rail = in_u >= 0.0 && in_v < 0.0;
            let seam = if inside < 0.0 && in_v < 0.0 {
                1.0 - smoothstep(0.002, 0.008, in_u.abs())
            } else {
                0.0
            };

            // Each piece starts its grain somewhere else on the board.  The
            // offset moves V, along the grain, so the tile still closes.
            let piece = if rail {
                cell_hash(py as i64 * 2 + i64::from(cv - py > 0.5), px as i64, s)
            } else if inside < 0.0 {
                cell_hash(px as i64 * 2 + i64::from(cu - px > 0.5), 91, s)
            } else {
                cell_hash(px as i64, 200 + py as i64, s)
            };
            let (a, b) = if rail || (inside >= 0.0 && lying) {
                (v, u)
            } else {
                (u, v)
            };
            let b = b + piece;
            let a = a + bend * fbm(a, b, 3.0, 3, s ^ 0xB1, texels);
            let lines = perlin(a, b, across as i64, along as i64, s ^ 0xB2);
            let fine = perlin(a, b, (across * 2.3) as i64, along as i64 * 2, s ^ 0xB3);
            let broad = perlin(a, b, (across * 0.3) as i64 + 1, along as i64, s ^ 0xB4);
            let speck = cell_hash(i64::from(x), i64::from(y), s ^ 0xB5) - 0.5;
            let grain = 0.5
                + 0.20 * lines
                + 0.14 * fine
                + 0.16 * broad
                + 0.06 * speck
                + 0.22 * (piece - 0.5);

            // Down into the groove, then up the slope to the raised field.
            let down = smoothstep(-0.004, groove * 0.5, inside);
            let up = smoothstep(groove * 0.5, groove + slope, inside);
            let height = c.panel_inset * (0.75 * up - down);
            let dark = (down * (1.0 - smoothstep(groove * 0.4, groove * 1.6, inside))).max(seam);
            let own = 1.0 - 0.45 * dark - 0.10 * down * (1.0 - up);
            Texel {
                height: (height * 9.0 + 0.05 * (grain - 0.5) - 0.05 * seam) as f32,
                color: between(c.color_wood_dark, c.color_wood_light, grain.clamp(0.0, 1.1))
                    .map(|k| k * own as f32),
                roughness: (0.62 - 0.14 * (grain - 0.5) + 0.15 * dark).clamp(0.4, 1.0) as f32,
                occlusion: (1.0 - 0.6 * dark) as f32,
            }
        })
    }

    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let mut drawing = self.draw(width, height);
        drawing.hold_mean(self.mean());
        generate_surface_weathered(
            width,
            height,
            self.config.normal_strength * RELIEF,
            ws,
            &drawing,
            &self.config.weathering,
        )
    }
}

impl TextureGenerator for WainscotingGenerator {
    fn generate(&self, width: u32, height: u32) -> Result<TextureMap, TextureError> {
        self.generate_inner(width, height, None)
    }

    fn generate_with_workspace(
        &self,
        width: u32,
        height: u32,
        workspace: &mut Workspace,
    ) -> Result<TextureMap, TextureError> {
        self.generate_inner(width, height, Some(workspace))
    }
}
