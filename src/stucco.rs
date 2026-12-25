//! Stucco / render texture generator.
//!
//! Plaster as a trowel leaves it: strokes laid over one another at all
//! angles, each a little higher at its rim, over sand grain, with a few pits
//! where a grain was dragged out.  Almost flat, entirely matte.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Lump, Turn, fbm},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`StuccoGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StuccoConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Spatial frequency — controls bump density (higher = finer texture).
    pub scale: f64,
    /// FBM octave count.
    pub octaves: usize,
    /// Bump amplitude \[0, 1\] — controls surface relief depth.
    pub roughness: f64,
    /// Base stucco colour in linear RGB \[0, 1\].
    pub color_base: [f32; 3],
    /// Shadow / recessed-area colour in linear RGB \[0, 1\].
    pub color_shadow: [f32; 3],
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

impl Default for StuccoConfig {
    fn default() -> Self {
        Self {
            seed: 13,
            scale: 8.0,
            octaves: 6,
            roughness: 0.35,
            color_base: [0.92, 0.89, 0.84],
            color_shadow: [0.72, 0.70, 0.66],
            weathering: WeatheringConfig::default(),
            normal_strength: 2.0,
        }
    }
}

/// Procedural stucco / render texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`StuccoConfig`].  Construct
/// via [`StuccoGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::stucco` task for non-blocking generation.
pub struct StuccoGenerator {
    config: StuccoConfig,
}

/// How much steeper these heights are taken than the ones of 0.8.1 were, for
/// the same `normal_strength`.
const RELIEF: f32 = 1.15;

impl StuccoGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: StuccoConfig) -> Self {
        Self { config }
    }

    /// Bumps lay evenly about a half and were taken `roughness` of the way.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        mean_between(
            c.color_shadow,
            c.color_base,
            0.5 * c.roughness.clamp(0.0, 1.0),
        )
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        // The old bumps were 2 pi `scale` to the tile; a stroke of the trowel
        // runs over a few of them.
        let bumps = (TAU * c.scale).max(8.0);
        let strokes = [
            Cells::new((bumps * 0.26).max(7.0), Turn::SOME, s ^ 0x21),
            Cells::new((bumps * 0.34).max(9.0), Turn::MOST, s ^ 0x22),
        ];
        let pits = Cells::new((bumps * 0.8).min(texels as f64 / 6.0), Turn::HALF, s ^ 0x23);
        // The amplitude scales the relief as it always did; the colour takes
        // its share of the way between the two from it as well.
        let depth = c.roughness.clamp(0.0, 1.0);

        Drawing::new(width, height, |x, y, u, v| {
            let bend = 0.5 / bumps;
            let wu = u + bend * fbm(u, v, bumps * 0.4, 3, s ^ 0x24, texels);
            let wv = v + bend * fbm(u, v, bumps * 0.4, 3, s ^ 0x25, texels);
            // Between the strokes shows the coat under them.
            let mut stroke = Lump {
                height: 0.0,
                tone: 0.5,
            };
            for layer in &strokes {
                let one = layer.blade(wu, wv, 1.0, 1.1, 0.42);
                if one.height > 0.0 && one.tone > stroke.tone {
                    stroke = one;
                }
            }
            // Flat in the middle; the blade leaves a burr along the rim.
            let burr = if stroke.height > 0.0 {
                smoothstep(0.0, 0.25, stroke.height) * (1.0 - smoothstep(0.25, 0.7, stroke.height))
            } else {
                0.0
            };
            let bump = fbm(wu, wv, bumps, c.octaves.clamp(1, 6), s, texels);
            let sand = cell_hash(i64::from(x), i64::from(y), s ^ 0x26) - 0.5;
            let pit = smoothstep(0.35, 0.8, pits.lump(u, v, 0.07, 0.30).height);

            let tone =
                0.30 * (stroke.tone - 0.5) + 0.16 * bump + 0.16 * sand + 0.10 * burr - 0.55 * pit;
            let light = (0.5 + tone) * depth.max(0.2);
            // The two colours are often all but one; the strokes still show.
            let own = 1.0 + (0.10 * tone).clamp(-0.08, 0.08);
            Texel {
                height: (depth
                    * (0.30 * stroke.tone + 0.13 * burr + 0.20 * bump + 0.05 * sand - 0.30 * pit))
                    as f32,
                color: between(c.color_shadow, c.color_base, light).map(|k| k * own as f32),
                // Matte throughout, the pressed middle of a stroke the least.
                roughness: (0.90 - 0.05 * stroke.height + 0.04 * pit) as f32,
                occlusion: (1.0 - 0.4 * pit) as f32,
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
        drawing.even_out(0.10, 0.7);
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

impl TextureGenerator for StuccoGenerator {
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
