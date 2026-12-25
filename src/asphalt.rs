//! Asphalt / tarmac texture generator.
//!
//! Chips of stone of two sizes, most of them still under a skin of binder
//! and some worn bare, in a dark binder with stains across it.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_over_noise},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Turn, fbm},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of an [`AsphaltGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AsphaltConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Base noise scale \[2, 12\].
    pub scale: f64,
    /// Aggregate stone density threshold \[0.05, 0.4\].
    pub aggregate_density: f64,
    /// Aggregate fleck scale (high frequency) \[8, 32\].
    pub aggregate_scale: f64,
    /// Overall surface roughness \[0.7, 1.0\].
    pub roughness: f64,
    /// Macro stain / oil variation amplitude \[0, 1\].
    pub stain_level: f64,
    /// Base asphalt colour in linear RGB.
    pub color_base: [f32; 3],
    /// Aggregate stone fleck colour in linear RGB.
    pub color_aggregate: [f32; 3],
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

impl Default for AsphaltConfig {
    fn default() -> Self {
        Self {
            seed: 88,
            scale: 4.0,
            aggregate_density: 0.22,
            aggregate_scale: 16.0,
            roughness: 0.90,
            stain_level: 0.25,
            color_base: [0.06, 0.06, 0.07],
            color_aggregate: [0.35, 0.33, 0.30],
            weathering: WeatheringConfig::default(),
            normal_strength: 2.5,
        }
    }
}

/// Procedural asphalt / tarmac texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`AsphaltConfig`].  Construct
/// via [`AsphaltGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::asphalt` task for non-blocking generation.
pub struct AsphaltGenerator {
    config: AsphaltConfig,
}

/// How much steeper these heights are taken than the ones of 0.8.1 were, for
/// the same `normal_strength`.
const RELIEF: f32 = 1.5;

impl AsphaltGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: AsphaltConfig) -> Self {
        Self { config }
    }

    /// The old chips were what stood over a threshold of a noise, which at
    /// most settings was next to nothing.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        let over = 1.0 - c.aggregate_density.clamp(0.01, 0.99);
        let chips = mean_over_noise(2, |t| f64::from(u8::from(t > over)));
        std::array::from_fn(|k| {
            let stained =
                |t: f64| (f64::from(c.color_base[k]) + (t - 0.5) * c.stain_level).max(0.0);
            let binder = mean_over_noise(3, stained);
            binder + (f64::from(c.color_aggregate[k]) * 0.925 - binder) * chips
        })
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        let stains = (TAU * c.scale * 0.35).max(6.0);
        // A chip needs three texels to be a chip.
        let chips = (TAU * c.aggregate_scale * 0.6)
            .min(texels as f64 / 3.4)
            .max(8.0);
        let large = Cells::new(chips * 0.62, Turn::SOME, s ^ 0x91);
        let small = Cells::new(chips, Turn::MOST, s ^ 0x92);
        let share = (0.35 + c.aggregate_density.clamp(0.0, 0.5)).min(0.9);
        let bare = c.aggregate_density.clamp(0.0, 0.5) * 1.5;

        Drawing::new(width, height, |x, y, u, v| {
            let stain = fbm(u, v, stains, 5, s ^ 0x93, texels);
            let speck = cell_hash(i64::from(x), i64::from(y), s ^ 0x94) - 0.5;
            let a = large.lump(u, v, share * 0.7, 0.52);
            let b = small.lump(u, v, share, 0.50);
            let chip = if a.height >= b.height { a } else { b };
            // Its number says how far traffic has worn the binder off it.
            let worn = smoothstep(1.0 - bare - 0.15, 1.05 - bare, chip.tone);
            let top = smoothstep(0.30, 0.65, chip.height);

            // Stains are a share of the binder's own lightness: taken off as
            // they were, a fixed amount turned the darker binders black.
            let own =
                1.0 + 1.1 * c.stain_level * stain + 0.35 * speck + 0.30 * top * (chip.tone - 0.4)
                    - 0.35 * (1.0 - smoothstep(0.0, 0.35, chip.height));
            let binder = c.color_base.map(|k| k * own.max(0.15) as f32);
            let stone = c
                .color_aggregate
                .map(|k| k * (0.55 + 0.5 * cell_hash((chip.tone * 4096.0) as i64, 3, s)) as f32);
            Texel {
                height: (0.10 * stain + 0.22 * chip.height + 0.03 * speck) as f32,
                color: between(binder, stone, 0.62 * worn * top),
                roughness: (c.roughness - 0.10 * top - 0.06 * worn).clamp(0.0, 1.0) as f32,
                occlusion: (0.72 + 0.28 * smoothstep(0.0, 0.4, chip.height)) as f32,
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
        drawing.even_out(0.12, 0.6);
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

impl TextureGenerator for AsphaltGenerator {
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
