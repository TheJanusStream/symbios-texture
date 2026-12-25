//! Marble texture generator.
//!
//! Clouded stone with veins in it.  A vein is the line where a bent noise
//! crosses zero, so it runs on and forks; three sets of them, each finer and
//! fainter than the last, are strong on part of their length only.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between, mean_over_noise},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::fbm,
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Serde default for [`MarbleConfig::warp_octaves`] — keeps configs saved
/// before the field existed deserialisable.
fn default_warp_octaves() -> usize {
    3
}

/// Configures the appearance of a [`MarbleGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MarbleConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Overall pattern scale. \[1, 8\]
    pub scale: f64,
    /// FBM octaves for the base layer. \[3, 8\]
    pub octaves: usize,
    /// Octaves for the two warp FBM layers. \[1, 6\]  Warp output only
    /// displaces UV lookups into the base grid, so detail beyond ~3 octaves
    /// is visually invisible — and the warp layers dominate per-pixel cost.
    #[serde(default = "default_warp_octaves")]
    pub warp_octaves: usize,
    /// Domain warp strength — how much the veins meander. \[0, 1.5\]
    pub warp_strength: f64,
    /// Vein frequency: period of sin() applied to warped FBM. \[1, 8\]
    pub vein_frequency: f64,
    /// Vein sharpness: exponent on abs(sin()) making veins narrower. \[0.5, 6\]
    pub vein_sharpness: f64,
    /// Base surface roughness \[0, 0.3\] — keep low for polished marble.
    pub roughness: f64,
    /// Base (light) colour in linear RGB.
    pub color_base: [f32; 3],
    /// Vein colour in linear RGB.
    pub color_vein: [f32; 3],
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

impl Default for MarbleConfig {
    fn default() -> Self {
        Self {
            seed: 55,
            scale: 3.0,
            octaves: 5,
            warp_octaves: 3,
            warp_strength: 0.6,
            vein_frequency: 3.0,
            vein_sharpness: 2.0,
            roughness: 0.08,
            color_base: [0.92, 0.90, 0.87],
            color_vein: [0.42, 0.38, 0.34],
            weathering: WeatheringConfig::default(),
            normal_strength: 1.5,
        }
    }
}

/// Procedural marble texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`MarbleConfig`].  Construct
/// via [`MarbleGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::marble` task for non-blocking generation.
pub struct MarbleGenerator {
    config: MarbleConfig,
}

/// Marble is polished flat: the relief of 0.8.1 was its noise standing up.
const RELIEF: f32 = 1.0;

impl MarbleGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: MarbleConfig) -> Self {
        Self { config }
    }

    /// The old veins were a sine folded over the noise, raised to the
    /// sharpness.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        let light = mean_over_noise(c.octaves, |t| {
            (t * TAU * c.vein_frequency)
                .sin()
                .abs()
                .powf(c.vein_sharpness)
        });
        mean_between(c.color_vein, c.color_base, light)
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        // Marble is slow: a slab shows a handful of large veins, not the
        // hundreds that a sine folded over the noise made of it.
        let clouds = (TAU * c.scale * 0.32).max(4.0);
        let veins = (c.scale * 0.55 * c.vein_frequency.max(0.5)).clamp(3.0, 14.0);
        let warp = c.warp_strength.clamp(0.0, 2.0) * 0.55 / veins;
        let warp_octaves = c.warp_octaves.clamp(1, 6);
        // Sharper veins are thinner ones, down to a texel and a bit.
        let thin = 1.0 / c.vein_sharpness.clamp(0.25, 12.0).sqrt();

        Drawing::new(width, height, |x, y, u, v| {
            let wu = u + warp * fbm(u, v, veins * 0.9, warp_octaves, s ^ 0x71, texels);
            let wv = v + warp * fbm(u, v, veins * 0.9, warp_octaves, s ^ 0x72, texels);
            let cloud = fbm(wu, wv, clouds, c.octaves.clamp(1, 8), s, texels);
            let grain = cell_hash(i64::from(x), i64::from(y), s ^ 0x73) - 0.5;

            let mut vein = 0.0f64;
            for (k, (finer, width, strength)) in
                [(1.0, 0.085, 0.95), (1.9, 0.075, 0.65), (3.7, 0.075, 0.38)]
                    .into_iter()
                    .enumerate()
            {
                let seed = s ^ (0x74 + k as u32);
                let line = fbm(wu, wv, veins * finer, 4, seed, texels).abs();
                // Swelling and dying away along its length.
                let runs = fbm(u, v, veins * finer * 0.8, 2, seed ^ 0x700, texels);
                let there = smoothstep(-0.35, 0.75, runs);
                let wide = width * thin * (0.35 + there);
                let core = 1.0 - smoothstep(0.0, wide, line);
                let halo = 1.0 - smoothstep(0.0, wide * 4.0, line);
                vein = vein.max(there * strength * (0.72 * core + 0.28 * halo));
            }

            let light = 0.72 + 0.20 * cloud + 0.05 * grain - 0.95 * vein;
            Texel {
                // Polished: the veins are in the stone, not on it.
                height: (0.02 * cloud - 0.10 * vein) as f32,
                color: between(c.color_vein, c.color_base, light.clamp(0.0, 1.05)),
                roughness: (c.roughness * (0.75 + 0.3 * vein)).clamp(0.0, 1.0) as f32,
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
        drawing.even_out(0.16, 0.5);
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

impl TextureGenerator for MarbleGenerator {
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
            "seed": 55, "scale": 3.0, "octaves": 5,
            "warp_strength": 0.6, "vein_frequency": 3.0,
            "vein_sharpness": 2.0, "roughness": 0.08,
            "color_base": [0.92, 0.90, 0.87],
            "color_vein": [0.42, 0.38, 0.34],
            "normal_strength": 1.5
        }"#;
        let config: MarbleConfig = serde_json::from_str(legacy).expect("legacy config loads");
        assert_eq!(config.warp_octaves, 3);
    }
}
