//! Bark texture generator.
//!
//! Long plates standing up between furrows.  A furrow is the line where a
//! noise drawn out along the trunk crosses zero, so furrows run up it, part
//! and meet again, and the plates between them come out as the long lozenges
//! of an oak or an ash.  Short cracks cut the plates across, and fibre runs
//! through all of it.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{fbm, perlin},
    math::{cell_hash, smoothstep},
    surface::generate_surface,
};

/// Serde default for [`BarkConfig::warp_octaves`] — keeps configs saved
/// before the field existed deserialisable.
fn default_warp_octaves() -> usize {
    3
}

/// Configures the appearance of a [`BarkGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BarkConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Overall spatial scale of the bark pattern.
    pub scale: f64,
    /// Octaves for the base FBM layer.
    pub octaves: usize,
    /// Octaves for the two warp FBM layers.  Warp output only displaces UV
    /// lookups into the base grid, so detail beyond ~3 octaves is visually
    /// invisible — and the warp layers dominate per-pixel cost.
    #[serde(default = "default_warp_octaves")]
    pub warp_octaves: usize,
    /// Horizontal warp strength (small — creates slight lateral texture).
    pub warp_u: f64,
    /// Vertical warp strength (large — creates the fibrous streaks).
    pub warp_v: f64,
    /// Base (light) bark colour in linear RGB \[0, 1\].
    pub color_light: [f32; 3],
    /// Dark groove colour in linear RGB \[0, 1\].
    pub color_dark: [f32; 3],
    /// Normal map strength.
    pub normal_strength: f32,
    /// Blend weight of the rhytidome furrow layer \[0, 1\].  0 = pure FBM fibre,
    /// 1 = pure Worley plates.
    pub furrow_multiplier: f64,
    /// Horizontal frequency of the Worley cells (higher = narrower plates).
    pub furrow_scale_u: f64,
    /// Vertical frequency of the Worley cells (lower = longer vertical plates).
    pub furrow_scale_v: f64,
    /// Power applied to the normalised plate height.  Values < 1 fatten the
    /// plates and sharpen the V-shaped cracks between them.
    pub furrow_shape: f64,
}

impl Default for BarkConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            scale: 2.0,
            octaves: 6,
            warp_octaves: 3,
            warp_u: 0.15,
            warp_v: 0.55,
            color_light: [0.45, 0.28, 0.14],
            color_dark: [0.09, 0.05, 0.03],
            normal_strength: 3.0,
            furrow_multiplier: 0.78,
            furrow_scale_u: 2.0,
            furrow_scale_v: 0.48,
            furrow_shape: 2.0,
        }
    }
}

/// Procedural bark texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`BarkConfig`].  Construct
/// via [`BarkGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::bark` task for non-blocking generation.
pub struct BarkGenerator {
    config: BarkConfig,
}

/// How much steeper these heights are taken than the ones of 0.8.1 were, for
/// the same `normal_strength`.
const RELIEF: f32 = 1.1;

impl BarkGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: BarkConfig) -> Self {
        Self { config }
    }

    /// The old colour followed a plain noise and nothing of the furrows.
    fn mean(&self) -> [f64; 3] {
        mean_between(self.config.color_dark, self.config.color_light, 0.5)
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        // The plates' counts round the trunk and along it, as the old cell
        // noise had them.  A plate wants five texels to have a furrow beside
        // it.
        let across = (TAU * c.scale * c.furrow_scale_u * 0.9)
            .min(texels as f64 / 5.0)
            .max(4.0);
        let along = (TAU * c.scale * c.furrow_scale_v * 0.5).clamp(2.0, across);
        let (nx, ny) = (across.round() as i64, along.round() as i64);
        let furrowed = c.furrow_multiplier.clamp(0.0, 1.0);
        // A low shape made broad plates with narrow cracks, a high one
        // rounded ridges.
        let wide = 0.10 + 0.17 * c.furrow_shape.clamp(0.1, 4.0).sqrt();
        let (sway, slip) = (c.warp_u * 2.2 / across, c.warp_v * 0.5 / along);
        let warp_octaves = c.warp_octaves.clamp(1, 6);
        let step = 0.12 / across;
        let mottle = (TAU * c.scale).max(6.0);

        Drawing::new(width, height, |x, y, u, v| {
            let wu = u + sway * fbm(u, v, along * 2.0, warp_octaves, s, texels);
            // Every strip of the trunk is pushed up or down by its own share, or
            // all furrows would end in the same few rows of the lattice.
            let wv = v
                + slip * fbm(u, v, along * 2.0, warp_octaves, s ^ 0x41, texels)
                + 1.3 / along * perlin(u, v, nx, 1, s ^ 0x49);
            let line = perlin(wu, wv, nx, ny, s ^ 0x42);
            // Where the noise lies flat near zero it would make a blot, not a
            // furrow, so the flat places are lifted out of it.
            let beside = perlin(wu + step, wv, nx, ny, s ^ 0x42);
            let flat = (1.0 - (beside - line).abs() * 14.0).max(0.0);
            let first = line.abs() + 0.3 * wide * flat;
            let second = perlin(wu, wv, nx * 2 + 1, ny * 2 + 1, s ^ 0x43).abs();
            let deep = smoothstep(0.0, wide, first);
            let shallow = smoothstep(0.0, wide * 0.8, second);
            let plate = deep * (0.62 + 0.38 * shallow);
            // Cracks across a plate, on some stretches only.
            let cross = 1.0 - smoothstep(0.0, 0.10, perlin(wu, wv, nx, ny * 6 + 1, s ^ 0x44).abs());
            let cross = cross * smoothstep(0.1, 0.6, perlin(u, v, nx / 2 + 1, ny + 1, s ^ 0x45));

            let mottled = fbm(u, v, mottle, c.octaves.clamp(1, 6), s ^ 0x46, texels);
            let fibre = perlin(wu, wv, (nx * 4).min(texels as i64 / 3), ny * 3, s ^ 0x47);
            let speck = cell_hash(i64::from(x), i64::from(y), s ^ 0x48) - 0.5;

            let cut = plate - 0.35 * cross * deep;
            let tone = 0.5
                + furrowed * 0.62 * (cut - 0.62)
                + (0.30 - 0.12 * furrowed) * mottled
                + 0.11 * fibre
                + 0.10 * speck;
            Texel {
                height: (furrowed * 0.62 * cut
                    + (0.16 + 0.10 * (1.0 - furrowed)) * 0.5 * mottled
                    + 0.045 * fibre
                    + 0.015 * speck) as f32,
                color: between(c.color_dark, c.color_light, tone.clamp(0.0, 1.1)),
                roughness: (0.95 - 0.30 * tone).clamp(0.55, 1.0) as f32,
                occlusion: (1.0 - 0.55 * furrowed * (1.0 - deep)).clamp(0.3, 1.0) as f32,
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
        drawing.even_out(0.12, 0.7);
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

impl TextureGenerator for BarkGenerator {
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

    /// Configs serialised before `warp_octaves` existed (pre-0.6) must still
    /// deserialise, receiving the serde default of 3.
    #[test]
    fn legacy_configs_without_warp_octaves_deserialize() {
        let legacy = r#"{
            "seed": 42, "scale": 2.0, "octaves": 6,
            "warp_u": 0.15, "warp_v": 0.55,
            "color_light": [0.45, 0.28, 0.14],
            "color_dark": [0.09, 0.05, 0.03],
            "normal_strength": 3.0,
            "furrow_multiplier": 0.78,
            "furrow_scale_u": 2.0,
            "furrow_scale_v": 0.48,
            "furrow_shape": 2.0
        }"#;
        let config: BarkConfig = serde_json::from_str(legacy).expect("legacy config loads");
        assert_eq!(config.warp_octaves, 3);
    }
}
