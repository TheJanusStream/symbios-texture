//! Thatched-roof texture generator.
//!
//! Straws laid down the slope in courses, one by one: three layers of them,
//! each straw with its own lean and its own tone.  A course ends in a ragged
//! butt and shades the head of the next one below it.  V runs down the slope.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Lump, fbm, perlin},
    math::smoothstep,
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`ThatchGenerator`].
///
/// Thatch is modelled as densely-packed straw bundles laid in overlapping
/// horizontal layers, like shingles.  The high U-frequency noise creates
/// individual fibre streaks while the V-frequency sawtooth creates the layered
/// overlap shadow pattern.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ThatchConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Fibre density — noise frequency along U (controls how many fibres are
    /// visible across the tile) \[4, 24\].
    pub density: f64,
    /// Anisotropy ratio: the V frequency is `density / anisotropy`, making
    /// fibres appear long and horizontal \[4, 16\].
    pub anisotropy: f64,
    /// Lateral domain-warp strength — how much the fibres wiggle \[0, 0.5\].
    pub warp_strength: f64,
    /// Number of straw-bundle overlap layers visible across the V axis \[4, 16\].
    pub layer_count: f64,
    /// Layer shadow depth — how much darker the bottom of each bundle layer is
    /// \[0, 1\].
    pub layer_shadow: f64,
    /// Base (dry straw) colour in linear RGB \[0, 1\].
    pub color_straw: [f32; 3],
    /// Shadow / rot colour at the bottom of each bundle \[0, 1\].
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

impl Default for ThatchConfig {
    fn default() -> Self {
        Self {
            seed: 19,
            density: 12.0,
            anisotropy: 8.0,
            warp_strength: 0.15,
            layer_count: 8.0,
            layer_shadow: 0.55,
            color_straw: [0.62, 0.54, 0.28],
            color_shadow: [0.22, 0.17, 0.09],
            weathering: WeatheringConfig::default(),
            normal_strength: 3.5,
        }
    }
}

/// Procedural thatched-roof texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`ThatchConfig`].  Construct
/// via [`ThatchGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::thatch` task for non-blocking generation.
pub struct ThatchGenerator {
    config: ThatchConfig,
}

/// The old relief had the right strength; it is what stands in it that is new.
const RELIEF: f32 = 1.0;

impl ThatchGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: ThatchConfig) -> Self {
        Self { config }
    }

    /// Fibres lay evenly about a half, less the shade of the course above,
    /// whose mean over a course is two fifths.
    fn mean(&self) -> [f64; 3] {
        let c = &self.config;
        let light = 0.5 * (1.0 - 0.4 * c.layer_shadow.clamp(0.0, 1.0));
        mean_between(c.color_shadow, c.color_straw, light)
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        let courses = c.layer_count.round().max(1.0);
        // The old fibre noise lay 2 pi `density` cells to the tile; half as
        // many straws to a layer, three layers, and none under three texels.
        let straws = (TAU * c.density * 0.5).min(texels as f64 / 5.0).max(8.0);
        // `anisotropy` is how much longer than wide a straw is.
        let down = (straws * 1.6 / c.anisotropy.max(1.0)).clamp(3.0, straws);
        let layers = [
            Cells::oblong(straws, down, s ^ 0xA1),
            Cells::oblong(straws * 1.17, down * 1.3, s ^ 0xA2),
            Cells::oblong(straws * 0.87, down * 1.6, s ^ 0xA3),
        ];
        let warp = c.warp_strength * 0.6 / straws;
        let shadow = c.layer_shadow.clamp(0.0, 1.0);
        let (many, few) = ((straws * 1.3) as i64, (straws * 0.2).max(3.0) as i64);

        Drawing::new(width, height, |_, _, u, v| {
            let wu = u + warp * fbm(u, v, straws * 0.25, 3, s ^ 0xA4, texels);
            let mut straw = Lump::default();
            for layer in &layers {
                let one = layer.straw(wu, v, 0.55, 0.24);
                if one.height > 0.0 && one.tone > straw.tone {
                    straw = one;
                }
            }
            // The butts end raggedly: by the bundle, and by the straw.
            let ragged = 0.10 * perlin(u, v, few, courses as i64, s ^ 0xA5)
                + 0.09 * perlin(u, v, many, courses as i64 * 2, s ^ 0xA6);
            let course = v * courses + ragged;
            // 0 under the butt of the course above, 1 at this one's own.
            let on_course = course - course.floor();
            let shade = (1.0 - on_course).powf(1.5);
            let edge = 1.0 - smoothstep(0.0, 0.16, on_course);
            let bundle = fbm(u, v, straws * 0.22, 3, s ^ 0xA7, texels);

            let fibre = 0.16 + 0.62 * straw.tone * (0.45 + 0.55 * straw.height) + 0.10 * bundle;
            let light = fibre * (1.0 - shadow * (0.75 * shade + 0.55 * edge).min(1.0));
            Texel {
                height: (0.34 * straw.tone * (0.4 + 0.6 * straw.height)
                    + 0.05 * bundle
                    + 0.34 * on_course
                    - 0.12 * shadow * edge) as f32,
                color: between(c.color_shadow, c.color_straw, light.clamp(0.0, 1.05)),
                roughness: (0.88 - 0.14 * straw.tone * straw.height + 0.08 * shade)
                    .clamp(0.65, 0.95) as f32,
                occlusion: (1.0 - 0.45 * edge * shadow - 0.2 * (1.0 - straw.height)).clamp(0.3, 1.0)
                    as f32,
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
        drawing.even_out(0.10, 0.4);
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

impl TextureGenerator for ThatchGenerator {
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
