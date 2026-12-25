//! Ground / dirt texture generator.
//!
//! Bare earth: patches where the damp shows, clods and crumbs, and stones
//! half sunk in it.  The same settings also lie under most worlds' grass and
//! snow, told apart by nothing but their colours, so the colours decide what
//! lies about: a green ground has short blades in place of stones, and one
//! whose two colours are nearly the same - snow, sand - has neither.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, lightness, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Turn, fbm},
    math::{cell_hash, smoothstep},
    surface::generate_surface,
};

/// Configures the appearance of a [`GroundGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GroundConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Scale of the large soil-patch layer.
    pub macro_scale: f64,
    /// Octaves for the large soil-patch FBM layer.
    pub macro_octaves: usize,
    /// Scale of the fine-grain layer.
    pub micro_scale: f64,
    /// Octaves for the fine-grain FBM layer.
    pub micro_octaves: usize,
    /// Blend weight of the micro layer (0 = only macro, 1 = only micro).
    pub micro_weight: f64,
    /// Dry (light) soil colour in linear RGB \[0, 1\].
    pub color_dry: [f32; 3],
    /// Moist (dark) soil colour in linear RGB \[0, 1\].
    pub color_moist: [f32; 3],
    /// Normal map strength — larger values produce more pronounced surface detail.
    pub normal_strength: f32,
}

impl Default for GroundConfig {
    fn default() -> Self {
        Self {
            seed: 13,
            macro_scale: 2.0,
            macro_octaves: 5,
            micro_scale: 8.0,
            micro_octaves: 4,
            micro_weight: 0.35,
            color_dry: [0.52, 0.40, 0.26],
            color_moist: [0.28, 0.20, 0.12],
            normal_strength: 2.0,
        }
    }
}

/// Procedural ground / dirt texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`GroundConfig`].  Construct
/// via [`GroundGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::ground` task for non-blocking generation.
pub struct GroundGenerator {
    config: GroundConfig,
}

/// What the colours say the ground is, each `[0, 1]`.
struct Cover {
    /// Earth, where stones lie; 0 for snow and sand.
    earth: f64,
    /// Turf, where they do not, and blades do.
    turf: f64,
}

impl GroundGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: GroundConfig) -> Self {
        Self { config }
    }

    fn cover(&self) -> Cover {
        let c = &self.config;
        let (dry, moist) = (lightness(c.color_dry), lightness(c.color_moist));
        // Every snow of the seeded worlds lies under 0.25 and every earth
        // over 0.3.
        let apart = (dry - moist).abs() / dry.max(moist).max(1e-4);
        let [r, g, b] = c.color_dry.map(f64::from);
        let green = (g - r.max(b)) / g.max(1e-4);
        let lies = smoothstep(0.24, 0.36, apart);
        let turf = smoothstep(0.05, 0.25, green) * lies;
        Cover {
            earth: lies * (1.0 - turf),
            turf,
        }
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        let Cover { earth, turf } = self.cover();
        // The scales are the old noise's torus radii: 2 pi of them to the
        // tile.  Patches keep to at least six across, clods to what a
        // picture can hold.
        let patches = (TAU * c.macro_scale * 0.5).max(6.0);
        let clods = (TAU * c.micro_scale * 0.5)
            .min(texels as f64 / 6.0)
            .max(8.0);
        let crumbs = clods * 2.9;
        let fine = c.micro_weight.clamp(0.0, 1.0);
        let stones = Cells::new((clods * 0.52).max(9.0), Turn::SOME, s ^ 0x35);
        let pebbles = Cells::new(clods * 1.7, Turn::MOST, s ^ 0x36);
        let blades = [Turn::NONE, Turn::SOME, Turn::HALF]
            .map(|t| Cells::new(clods * 1.5, t, s ^ 0x38 ^ (t.1 * 64.0) as u32));

        Drawing::new(width, height, |x, y, u, v| {
            let bend = 0.25 / patches;
            let wu = u + bend * fbm(u, v, patches * 1.7, 3, s ^ 0x31, texels);
            let wv = v + bend * fbm(u, v, patches * 1.7, 3, s ^ 0x32, texels);
            let wide = fbm(wu, wv, patches, c.macro_octaves.clamp(1, 5), s, texels);
            let clod = fbm(wu, wv, clods, 3, s ^ 0x34, texels);
            let crumb = fbm(u, v, crumbs, c.micro_octaves.clamp(1, 5), s ^ 0x33, texels);
            let speck = cell_hash(i64::from(x), i64::from(y), s ^ 0x37) - 0.5;

            // The edge of the damp is broken up by the clods it dries on.
            let damp = smoothstep(-0.9, 0.9, wide + 0.5 * clod + 0.3 * crumb) - 0.5;
            let hollow = smoothstep(0.2, 1.0, -clod);
            let mut tone =
                0.5 + 0.46 * damp + 0.11 * clod + 0.11 * crumb + 0.06 * speck - 0.12 * hollow;
            let mut height = 0.16 * wide
                + (0.15 + 0.12 * fine) * clod
                + (0.05 + 0.06 * fine) * crumb
                + 0.012 * speck;
            let mut own = 1.0 + 0.08 * crumb + 0.05 * speck - 0.10 * hollow;
            let mut roughness = 0.88 - 0.08 * tone;
            let mut occlusion = 1.0 - 0.25 * hollow;

            if turf > 0.0 {
                // Three layers at three angles; what is not under a blade is
                // the dark between them.
                let mut best = crate::lattice::Lump::default();
                for (k, layer) in blades.iter().enumerate() {
                    let b = layer.blade(wu, wv, 0.9, 1.05, 0.17);
                    if b.height > 0.0 && b.tone + 0.12 * k as f64 > best.tone {
                        best = b;
                    }
                }
                tone += turf * (0.42 * (best.tone - 0.62) + 0.12 * best.height);
                height += turf * 0.10 * best.tone * (0.4 + 0.6 * best.height);
            }

            let mut color = between(c.color_moist, c.color_dry, tone.clamp(0.0, 1.1));
            if earth > 0.0 {
                let small = pebbles.lump(u, v, 0.30, 0.42);
                let large = stones.lump(wu, wv, 0.20, 0.40);
                for (stone, proud, dust) in [(small, 0.07, 0.45), (large, 0.24, 0.25)] {
                    if stone.height <= 0.0 {
                        continue;
                    }
                    // Sunk by a third: what shows is the top of it.
                    let shows = smoothstep(0.28, 0.42, stone.height) * earth;
                    // A stone is the earth's own dry colour gone a little
                    // grey, no two alike, with dust from the foot up.
                    let grey = lightness(c.color_dry) as f32;
                    let light = (0.66 + 0.55 * stone.tone) as f32;
                    let stone_color = c.color_dry.map(|k| (0.72 * k + 0.28 * grey) * light);
                    let bare = shows * (1.0 - dust * (1.0 - stone.height));
                    color = between(color, stone_color, bare);
                    height += earth * proud * smoothstep(0.2, 1.0, stone.height);
                    own += (1.0 - own) * shows;
                    roughness -= 0.10 * shows;
                    // The earth is dark where it meets the stone.
                    let foot = smoothstep(0.02, 0.24, stone.height) * (1.0 - shows);
                    occlusion *= 1.0 - 0.45 * foot * earth;
                    own -= 0.22 * foot * earth;
                }
            }
            Texel {
                height: height as f32,
                color: color.map(|k| k * own as f32),
                roughness: roughness.clamp(0.5, 1.0) as f32,
                occlusion: occlusion.clamp(0.3, 1.0) as f32,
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
        let c = &self.config;
        let mut drawing = self.draw(width, height);
        drawing.even_out(0.09, 0.8);
        // Two sums of smooth noise lay evenly about the middle, whatever
        // their settings.
        drawing.hold_mean(mean_between(c.color_moist, c.color_dry, 0.5));
        generate_surface(width, height, c.normal_strength * RELIEF, ws, &drawing)
    }
}

/// How much steeper these heights are taken than the two smooth noises were,
/// for the same `normal_strength`.
const RELIEF: f32 = 1.6;

impl TextureGenerator for GroundGenerator {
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
