//! Cast concrete texture generator.
//!
//! Poured against boards: each board leaves its own tone, a faint print of
//! its grain and a seam where the next one met it.  Over that lie the clouds
//! of the pour, and the round holes that air left in it.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Turn, fbm, perlin},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`ConcreteGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConcreteConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Scale of the main surface FBM.
    pub scale: f64,
    /// FBM octave count.
    pub octaves: usize,
    /// Overall bump amplitude \[0, 1\].
    pub roughness: f64,
    /// Number of horizontal formwork-panel lines per tile \[0 = none\].
    pub formwork_lines: f64,
    /// Groove depth of formwork seams \[0, 1\].
    pub formwork_depth: f64,
    /// Air-pocket / pitting density \[0, 0.5\].
    pub pit_density: f64,
    /// Base concrete colour in linear RGB \[0, 1\].
    pub color_base: [f32; 3],
    /// Pit / shadow colour in linear RGB \[0, 1\].
    pub color_pit: [f32; 3],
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

impl Default for ConcreteConfig {
    fn default() -> Self {
        Self {
            seed: 17,
            scale: 5.0,
            octaves: 5,
            roughness: 0.45,
            formwork_lines: 4.0,
            formwork_depth: 0.12,
            pit_density: 0.08,
            color_base: [0.55, 0.54, 0.52],
            color_pit: [0.35, 0.34, 0.33],
            weathering: WeatheringConfig::default(),
            normal_strength: 2.5,
        }
    }
}

/// Procedural cast-concrete texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`ConcreteConfig`].  Construct
/// via [`ConcreteGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::concrete` task for non-blocking generation.
pub struct ConcreteGenerator {
    config: ConcreteConfig,
}

/// How much steeper these heights are taken than the ones of 0.8.1 were, for
/// the same `normal_strength`.
const RELIEF: f32 = 2.2;

impl ConcreteGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: ConcreteConfig) -> Self {
        Self { config }
    }

    fn boards(&self) -> f64 {
        self.config.formwork_lines.round().max(0.0)
    }

    /// The old grooves were waves across the whole board, five times their
    /// depth dark; the few air holes of that noise did not count.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        let mut shadow = 0.0;
        if self.boards() > 0.0 {
            const STEPS: u32 = 64;
            for k in 0..STEPS {
                let wave = (TAU * f64::from(k) / f64::from(STEPS)).cos() * 0.5 + 0.5;
                let groove = (wave * c.formwork_depth).clamp(0.0, 1.0);
                shadow += (groove * 5.0).min(1.0) / f64::from(STEPS);
            }
        }
        mean_between(c.color_base, c.color_pit, shadow)
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        // Whole boards only, or the tile would not close.
        let boards = self.boards();
        let depth = c.formwork_depth.clamp(0.0, 1.0);
        let formed = boards > 0.0;
        let clouds = (TAU * c.scale * 0.30).max(6.0);
        let bumps = (TAU * c.scale).max(8.0);
        let air = c.pit_density.clamp(0.0, 0.5);
        let small = Cells::new((bumps * 1.5).min(texels as f64 / 5.0), Turn::SOME, s ^ 0x61);
        let large = Cells::new((bumps * 0.45).max(7.0), Turn::MOST, s ^ 0x62);
        // Half a seam's width as a share of the tile: a few millimetres on a
        // wall, and never under a texel.
        let seam_width = (0.004f64).max(0.9 / texels as f64);
        let print_down = (boards.max(1.0) * 13.0).min(texels as f64 / 3.0).max(3.0) as i64;

        Drawing::new(width, height, |x, y, u, v| {
            let cloud = fbm(u, v, clouds, 5, s ^ 0x63, texels);
            let bump = fbm(u, v, bumps, c.octaves.clamp(1, 6), s, texels);
            let sand = cell_hash(i64::from(x), i64::from(y), s ^ 0x64) - 0.5;

            // Seams lie where the grooves always lay, on the whole numbers.
            let (mut seam, mut stain, mut board, mut print) = (0.0, 0.0, 0.0, 0.0);
            if formed {
                let row = v * boards + 0.03 * perlin(u, v, 9, boards as i64, s ^ 0x65);
                let away = (row - row.round()).abs();
                seam = 1.0 - smoothstep(0.25, 1.0, away / boards / seam_width);
                // Grout ran out along the seam and stained beside it.
                stain = (1.0 - smoothstep(0.0, 0.42, away))
                    * smoothstep(-0.7, 0.8, fbm(u, v, clouds * 1.6, 3, s ^ 0x66, texels));
                let number = (row.floor() as i64).rem_euclid(boards as i64);
                board = cell_hash(number, 7, s) - 0.5;
                print = perlin(u, v, 5, print_down, s ^ 0x67);
            }

            // Air collects unevenly: few holes here, many there.
            let few = smoothstep(-0.9, 0.7, fbm(u, v, clouds * 0.8, 2, s ^ 0x68, texels));
            let share = (air * 3.2 * few).clamp(0.0, 0.8);
            let hole = smoothstep(0.30, 0.75, small.lump(u, v, share, 0.34).height).max(
                smoothstep(0.25, 0.6, large.lump(u, v, share * 0.35, 0.17).height),
            );

            let form = (depth * 9.0).min(1.0);
            let shade = 0.26 - 0.17 * cloud - 0.04 * bump
                + 0.07 * sand
                + form * (0.38 * seam + 0.46 * stain + 0.42 * board - 0.09 * print)
                + 0.62 * hole;
            Texel {
                height: (c.roughness.clamp(0.0, 1.0) * (0.10 * bump + 0.03 * sand)
                    + form * 0.012 * print
                    + depth * (0.35 * board - 1.1 * seam)
                    - 0.13 * hole) as f32,
                color: between(c.color_base, c.color_pit, shade.clamp(-0.25, 1.25)),
                roughness: (0.80 + 0.10 * hole + 0.04 * cloud).clamp(0.5, 1.0) as f32,
                occlusion: (1.0 - 0.5 * hole - 0.35 * seam * form).clamp(0.3, 1.0) as f32,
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
        drawing.even_out(0.10, 0.6);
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

impl TextureGenerator for ConcreteGenerator {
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
