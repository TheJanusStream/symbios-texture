//! Ice texture generator.
//!
//! Clear ice, clouded inside, broken by long straight cracks and the finer
//! ones that run between them, each with a pale bruise beside it, under
//! patches of matte frost.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between, mean_over_noise},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Turn, fbm},
    math::{cell_hash, smoothstep},
    surface::generate_surface,
};

/// Configures the appearance of an [`IceGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct IceConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Overall pattern scale `[0.5, 10]`.
    pub scale: f64,
    /// Crack-vein frequency `[1, 8]` — period of the sinusoidal bands over
    /// the noise contours; higher = more cracks.
    pub crack_density: f64,
    /// Vein sharpness `[2, 12]` — exponent narrowing the cracks; higher =
    /// hairline fractures.
    pub vein_sharpness: f64,
    /// Frost coverage `[0, 1]` — patches that whiten the surface and raise
    /// roughness toward matte.
    pub frost_level: f64,
    /// Clear-ice colour in linear RGB \[0, 1\] (typically pale blue).
    pub color_ice: [f32; 3],
    /// Crack colour in linear RGB \[0, 1\] (deep fracture tint).
    pub color_crack: [f32; 3],
    /// Normal-map strength.
    pub normal_strength: f32,
}

impl Default for IceConfig {
    fn default() -> Self {
        Self {
            seed: 117,
            scale: 3.0,
            crack_density: 4.0,
            vein_sharpness: 7.0,
            frost_level: 0.25,
            color_ice: [0.72, 0.84, 0.94],
            color_crack: [0.30, 0.44, 0.62],
            normal_strength: 1.5,
        }
    }
}

/// Procedural ice texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`IceConfig`].  Construct
/// via [`IceGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::ice` task for non-blocking generation.
pub struct IceGenerator {
    config: IceConfig,
}

/// How much steeper these heights are taken than the ones of 0.8.1 were, for
/// the same `normal_strength`.
const RELIEF: f32 = 2.0;

/// The colour frost whitens the ice to.
const FROST: [f32; 3] = [0.94, 0.96, 1.0];

impl IceGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: IceConfig) -> Self {
        Self { config }
    }

    /// The old veins were a sine folded over one noise and the frost what
    /// stood over a threshold of another.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        let turns = TAU * c.crack_density.clamp(1.0, 8.0);
        let sharp = c.vein_sharpness.clamp(2.0, 12.0);
        let vein = mean_over_noise(4, |t| 1.0 - (t * turns).sin().abs().powf(sharp));
        let level = c.frost_level.clamp(0.0, 1.0);
        let frost = if level > 0.0 {
            mean_over_noise(3, |t| ((t - (1.0 - level)) / level).clamp(0.0, 1.0))
        } else {
            0.0
        };
        let clear = mean_between(c.color_ice, c.color_crack, vein);
        std::array::from_fn(|k| clear[k] + (f64::from(FROST[k]) - clear[k]) * 0.8 * frost)
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        let scale = c.scale.clamp(0.5, 10.0);
        let density = c.crack_density.clamp(1.0, 8.0);
        let clouds = (TAU * scale * 0.35).max(5.0);
        let floes = Cells::new(
            (scale * density * 0.55).clamp(5.0, 24.0),
            Turn::SOME,
            s ^ 0x81,
        );
        let shards = Cells::new(
            (scale * density * 1.35).min(texels as f64 / 8.0).max(9.0),
            Turn::MOST,
            s ^ 0x82,
        );
        // Sharper settings draw the cracks finer.
        let edge = 1.0 - 0.10 * (7.0 / c.vein_sharpness.clamp(2.0, 12.0)).sqrt();
        let frosted = c.frost_level.clamp(0.0, 1.0);

        Drawing::new(width, height, |x, y, u, v| {
            let bend = 0.10 / clouds;
            let wu = u + bend * fbm(u, v, clouds * 1.5, 2, s ^ 0x83, texels);
            let wv = v + bend * fbm(u, v, clouds * 1.5, 2, s ^ 0x84, texels);
            let cloud = fbm(wu, wv, clouds, 4, s ^ 0x85, texels);
            // Where two planes meet there is a straight line: the crack.
            let large = floes.facet(wu, wv, 1.3);
            let small = shards.facet(wu, wv, 1.3);
            let there = smoothstep(-0.5, 0.6, fbm(u, v, clouds * 0.9, 2, s ^ 0x86, texels));
            let fine_there = smoothstep(0.0, 0.9, fbm(u, v, clouds * 1.3, 2, s ^ 0x87, texels));
            let crack = (smoothstep(edge - 0.10, 1.0, large.crease) * (0.45 + 0.55 * there))
                .max(smoothstep(edge - 0.16, 1.0, small.crease) * 0.6 * fine_there);
            let bruise = smoothstep(0.35, 1.0, large.crease) * there;

            let frost = smoothstep(
                1.0 - frosted,
                1.45 - 0.8 * frosted,
                0.5 + 0.33 * fbm(u, v, clouds * 1.6, 4, s ^ 0x88, texels),
            ) * f64::from(u8::from(frosted > 0.0));
            let glint = cell_hash(i64::from(x), i64::from(y), s ^ 0x89);

            // Looking down: deep where a floe is clear, paler where it is
            // clouded.  A crack is air in the ice, so it is white.
            let deep = 0.74 + 0.24 * cloud + 0.14 * (large.tone - 0.5) - 0.30 * bruise;
            let clear = between(c.color_ice, c.color_crack, deep.clamp(-0.05, 1.05));
            let clear = between(clear, between(c.color_ice, FROST, 0.55), 0.85 * crack);
            let white = FROST.map(|k| k * (0.94 + 0.06 * glint as f32));
            Texel {
                height: (0.85 + 0.05 * large.height + 0.02 * cloud - 0.24 * crack
                    + frost * (0.05 + 0.03 * glint)) as f32,
                color: between(clear, white, 0.8 * frost),
                roughness: (0.06 + 0.30 * crack + 0.10 * bruise + 0.55 * frost).clamp(0.0, 1.0)
                    as f32,
                occlusion: 1.0,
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
        drawing.even_out(0.12, 0.5);
        drawing.hold_mean(self.mean());
        generate_surface(
            width,
            height,
            self.config.normal_strength * RELIEF,
            ws,
            &drawing,
        )
    }
}

impl TextureGenerator for IceGenerator {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_produces_correct_buffer_sizes() {
        let map = IceGenerator::new(IceConfig::default())
            .generate(64, 64)
            .expect("generate failed");
        assert_eq!(map.albedo.len(), 64 * 64 * 4);
    }

    #[test]
    fn surface_is_mostly_polished_with_rough_features() {
        let map = IceGenerator::new(IceConfig::default())
            .generate(128, 128)
            .expect("generate failed");
        let polished = map.roughness.chunks(4).filter(|px| px[1] < 40).count();
        let rough = map.roughness.chunks(4).filter(|px| px[1] > 80).count();
        assert!(polished > 0, "clear ice should be near-mirror");
        assert!(rough > 0, "cracks/frost should raise roughness locally");
        assert!(polished > rough / 4, "polish should be a major fraction");
    }

    #[test]
    fn deterministic_for_same_seed() {
        let a = IceGenerator::new(IceConfig::default())
            .generate(32, 32)
            .expect("generate failed");
        let b = IceGenerator::new(IceConfig::default())
            .generate(32, 32)
            .expect("generate failed");
        assert_eq!(a.albedo, b.albedo);
    }
}
