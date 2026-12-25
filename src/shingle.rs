//! Roof shingle / tile texture generator using overlapping gradient fields.
//!
//! The algorithm:
//! 1. Divide V into rows; stagger alternate rows horizontally.
//! 2. Build a sawtooth height ramp within each row (0 at the exposed lower edge,
//!    1 at the top where the shingle slides under the row above).
//! 3. Apply the shape function: `Square` (0.0) is a flat ramp; `Scalloped` (1.0)
//!    carves a half-circle from the bottom of each shingle.
//! 4. Add moss/algae noise near the lower exposed edge, weighted by `moss_level`.
//! 5. Blend a thin grout line at the row boundary for the sharp shadow step that
//!    makes the overlap visible.

use noise::{Fbm, MultiFractal, Perlin};

use crate::math::{cell_hash, smoothstep};
use crate::{
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    noise::{ToroidalNoise, normalize, sample_grid_into},
    pieces::Pieces,
    surface::{SurfaceCell, SurfaceSample, generate_surface_weathered, lerp},
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`ShingleGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ShingleConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Number of shingle rows across the tile.
    pub scale: f64,
    /// Shape profile blended between square (`0.0`) and scalloped (`1.0`).
    pub shape_profile: f64,
    /// Fraction of each shingle hidden under the row above \[0, 0.8\].
    /// `0.5` = half-lap (standard); `0.0` = no overlap (flat tiles).
    pub overlap: f64,
    /// Horizontal stagger of alternate rows as a fraction of shingle width
    /// \[0, 1\].  `0.5` = running bond.
    pub stagger: f64,
    /// Moss / algae growth intensity under each butt \[0, 1\].
    pub moss_level: f64,
    /// Primary tile colour in linear RGB \[0, 1\].
    pub color_tile: [f32; 3],
    /// Shadow / grout colour between rows in linear RGB \[0, 1\].
    pub color_grout: [f32; 3],
    /// Optional ageing pass — wear on exposed edges, grime in the
    /// recesses, corrosion and run-off streaks.
    ///
    /// Defaults to disabled, so the surface is unchanged until a layer
    /// is turned up.
    #[serde(default)]
    pub weathering: WeatheringConfig,
    /// Normal-map strength.  Higher values exaggerate the overlap step.
    pub normal_strength: f32,
}

impl Default for ShingleConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            scale: 5.0,
            shape_profile: 0.5,
            overlap: 0.45,
            stagger: 0.5,
            moss_level: 0.18,
            color_tile: [0.40, 0.25, 0.18],
            color_grout: [0.18, 0.14, 0.12],
            weathering: WeatheringConfig::default(),
            normal_strength: 5.0,
        }
    }
}

/// Procedural roof-shingle / tile texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`ShingleConfig`].  Construct
/// via [`ShingleGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::shingle` task for non-blocking generation.
///
/// Noise objects are built in the constructor so that calling `generate`
/// multiple times (e.g. producing size variants of the same material)
/// does not repeat the initialisation cost.
pub struct ShingleGenerator {
    config: ShingleConfig,
    surf_noise: ToroidalNoise<Fbm<Perlin>>,
    moss_noise: ToroidalNoise<Fbm<Perlin>>,
}

impl ShingleGenerator {
    /// Create a new generator with the given configuration.
    ///
    /// Builds the noise objects up front so that repeated
    /// calls to [`generate`](TextureGenerator::generate) skip initialisation.
    pub fn new(config: ShingleConfig) -> Self {
        let fbm_surf: Fbm<Perlin> = Fbm::new(config.seed).set_octaves(4);
        let surf_noise = ToroidalNoise::new(fbm_surf, config.scale * 3.0);

        let fbm_moss: Fbm<Perlin> = Fbm::new(config.seed.wrapping_add(100)).set_octaves(3);
        let moss_noise = ToroidalNoise::new(fbm_moss, config.scale * 1.5);

        Self {
            config,
            surf_noise,
            moss_noise,
        }
    }
}

/// Per-generation sampler: surface + moss grids and the derived layout
/// constants (rounded scale, exposed fraction).
struct ShingleCell<'a> {
    config: &'a ShingleConfig,
    surf_grid: &'a [f64],
    moss_grid: &'a [f64],
    /// Sway of the edges and shades of the faces.
    pieces: Pieces,
    /// What makes the shingles up for the dark past their rounded butts.
    rounded_light: f32,
    /// `scale` rounded to the nearest integer so the grid tiles exactly.
    scale: f64,
    /// `stagger` moved to the nearest one that `scale` rows bring round to a
    /// whole number of shingles, so the bond goes on across the V seam.
    ///
    /// Taken as a share of a shingle, as [`ShingleConfig::stagger`] says.  It
    /// was taken as a share of the whole tile, which for the usual half and
    /// an even count is no stagger at all; nobody saw it while no slit was
    /// drawn between two shingles.
    stagger: f64,
    /// How far down a row its surface climbs before it lies flat.
    exposed: f64,
    width: usize,
}

/// Thin shadow band at the head of each row, under the butt above.
const GROUT_FRAC: f64 = 0.06;

/// How far the corners of a wholly rounded butt are drawn back, as a share of
/// the row.
const ROUNDING: f64 = 0.35;

/// How much darker it is past a rounded butt.
const PAST_DARK: f64 = 0.5;

/// Half the slit between two shingles, as a share of a shingle.
const SLIT: f64 = 0.045;

/// How much darker the slit is than the shingles beside it, and what makes the
/// shingles up for it, so that slits do not darken a roof.
const SLIT_DARK: f32 = 0.6;
const SLIT_LIGHT: f32 = 1.0 + SLIT_DARK * SLIT as f32;

/// How far from factory-made the shingles are, for [`Pieces`].
const SPLIT: f64 = 0.55;

impl SurfaceCell for ShingleCell<'_> {
    fn sample(&self, x: u32, y: u32, u: f64, v: f64) -> SurfaceSample {
        let c = self.config;

        let (lu, lv) = self.pieces.lay(u, v);
        let v_scaled = lv * self.scale;
        let row_id = v_scaled.floor() as i64;
        let v_frac = v_scaled.fract(); // 0 = head, 1 = butt: V runs down the slope

        // Stagger: shift U by row_id × stagger shingles so alternate rows
        // offset.
        let u_stagger = (lu + row_id as f64 * self.stagger / self.scale).rem_euclid(1.0);
        let col_id = (u_stagger * self.scale).floor() as i64;
        let u_frac = (u_stagger * self.scale).fract(); // 0..1 within shingle cell

        // Per-shingle colour variance hash.
        let cv = cell_hash(col_id, row_id, c.seed);

        // Height ramp: 0 at the head, where the butt of the course above has
        // just ended, up to 1 where the shingle lies on the one below it, and
        // on at that height to its own butt.
        let ramp = (v_frac / self.exposed).clamp(0.0, 1.0);

        // The butt: straight for `shape_profile` 0, rounded off at both
        // corners toward 1.  Past it the shingle underneath shows, in shade.
        let dx = (u_frac - 0.5).abs() * 2.0; // 0 at centre, 1 at edge
        let butt = 1.0 - ROUNDING * c.shape_profile * (1.0 - (1.0 - dx * dx).sqrt());
        let past = v_frac > butt;
        let ramp_shaped = if past { 0.0 } else { ramp };

        // The shadow the butt above throws on the head.
        let in_grout = v_frac < GROUT_FRAC && ramp < 0.15;

        let idx = y as usize * self.width + x as usize;
        let surf = normalize(self.surf_grid[idx]);
        let moss_raw = normalize(self.moss_grid[idx]);

        // Moss sits where it is damp: at the head, under the butt above.
        let moss_weight =
            c.moss_level * moss_raw * (1.0 - ramp_shaped).powi(3) * (1.0 - in_grout as i32 as f64);

        if in_grout {
            // Shadow line between rows.  The pre-driver code wrote
            // the roughness byte as `(0.92 * 255.0) as u8` — truncation to
            // 234 — so express it as 234/255 for the driver's rounding to
            // reproduce the same byte.
            SurfaceSample::matte(0.0, c.color_grout, 234.0 / 255.0)
        } else {
            // Shingle surface with micro-detail and moss.
            let h_val = (ramp_shaped * (0.9 + surf * 0.1) - moss_weight * 0.05).clamp(0.0, 1.0);

            // The slit between two shingles of a course.
            let slit = smoothstep(1.0 - 2.0 * SLIT, 1.0, dx);
            let h_val = h_val * (1.0 - 0.35 * slit);
            let face = self.pieces.face(u, v, (col_id, row_id))
                * (SLIT_LIGHT - SLIT_DARK * slit as f32)
                * self.rounded_light
                * if past { 1.0 - PAST_DARK as f32 } else { 1.0 };

            // Tile colour: jitter per cell, darken with moss.
            let jitter = (cv - 0.5) * 0.12;
            let moss_green = [0.15f32, 0.28, 0.10];
            let base_r = ((c.color_tile[0] + jitter as f32) * face).clamp(0.0, 1.0);
            let base_g = ((c.color_tile[1] + jitter as f32 * 0.8) * face).clamp(0.0, 1.0);
            let base_b = ((c.color_tile[2] + jitter as f32 * 0.5) * face).clamp(0.0, 1.0);
            let color = [
                lerp(base_r, moss_green[0], moss_weight as f32),
                lerp(base_g, moss_green[1], moss_weight as f32),
                lerp(base_b, moss_green[2], moss_weight as f32),
            ];

            // ORM: lower (exposed) areas and moss are rougher.
            let rough = 0.55 + (1.0 - ramp_shaped as f32) * 0.3 + moss_weight as f32 * 0.1;

            SurfaceSample::matte(h_val, color, rough)
        }
    }
}

impl ShingleGenerator {
    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        mut ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let c = &self.config;

        // Surface micro-detail FBM (toroidal for seamless tiling).
        let mut surf_grid = ws.as_deref_mut().map_or_else(Vec::new, |w| w.take_grid());
        sample_grid_into(
            &self.surf_noise.held_by(width, height),
            width,
            height,
            &mut surf_grid,
        );

        // Moss noise — low frequency, toroidal.
        let mut moss_grid = ws.as_deref_mut().map_or_else(Vec::new, |w| w.take_grid());
        sample_grid_into(
            &self.moss_noise.held_by(width, height),
            width,
            height,
            &mut moss_grid,
        );

        let rows = c.scale.round().max(1.0);
        let cell = ShingleCell {
            config: c,
            surf_grid: &surf_grid,
            moss_grid: &moss_grid,
            pieces: Pieces::new(
                (c.scale.round(), c.scale.round()),
                2.0 * SLIT / c.scale.round().max(1.0),
                SPLIT,
                width.min(height) as usize,
                c.seed,
            ),
            scale: c.scale.round(),
            stagger: (rows * c.stagger).round() / rows,
            // The part of a row past a wholly rounded butt is what a circle
            // leaves of the square round it.
            rounded_light: (1.0
                + PAST_DARK
                    * ROUNDING
                    * c.shape_profile.clamp(0.0, 1.0)
                    * (1.0 - std::f64::consts::FRAC_PI_4)) as f32,
            exposed: (1.0 - c.overlap).clamp(0.05, 1.0),
            width: width as usize,
        };
        let result = generate_surface_weathered(
            width,
            height,
            c.normal_strength,
            ws.as_deref_mut(),
            &cell,
            &c.weathering,
        );

        if let Some(ws) = ws {
            ws.return_grid(surf_grid);
            ws.return_grid(moss_grid);
        }
        result
    }
}

impl TextureGenerator for ShingleGenerator {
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

// --- helpers ----------------------------------------------------------------
