//! Rock texture generator: broken faces in three sizes, a few cracks, grain,
//! and a colour that follows the form.
//!
//! The faces are tilted planes of which the highest shows, which is how a
//! struck stone breaks.  The colour gets its spread from the faces, so what
//! catches the light is also what looks like one piece.

use std::f64::consts::TAU;

use crate::{
    drawing::{Drawing, Texel, between, lightness, mean_between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{Cells, Turn, fbm},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`RockGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RockConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Overall spatial scale.
    pub scale: f64,
    /// Octaves for the ridged multifractal noise (more octaves → finer detail).
    pub octaves: usize,
    /// Attenuation of the ridged multifractal (controls sharpness of ridges).
    pub attenuation: f64,
    /// Base (light) rock colour in linear RGB \[0, 1\].
    pub color_light: [f32; 3],
    /// Shadow (dark) colour in linear RGB \[0, 1\].
    pub color_dark: [f32; 3],
    /// Optional ageing pass: run-off streaks down the face, lichen-dark
    /// crevices, wear on exposed ridges.
    ///
    /// Defaults to disabled, so rock is unchanged until a layer is turned up.
    #[serde(default)]
    pub weathering: WeatheringConfig,
    /// Normal map strength — larger values produce more pronounced surface detail.
    pub normal_strength: f32,
}

impl Default for RockConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            scale: 3.0,
            octaves: 8,
            attenuation: 2.0,
            color_light: [0.37, 0.42, 0.36],
            color_dark: [0.22, 0.20, 0.18],
            weathering: WeatheringConfig::default(),
            normal_strength: 4.0,
        }
    }
}

/// Procedural rock / stone texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`RockConfig`].  Construct
/// via [`RockGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::rock` task for non-blocking generation.
pub struct RockGenerator {
    config: RockConfig,
}

impl RockGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: RockConfig) -> Self {
        Self { config }
    }
}

/// How far from the dark colour to the light one the mean of a rock lies, by
/// its octaves (down) and its attenuation (across).
///
/// Measured on 0.8.1, whose ridged noise set it by the way: nobody chose
/// these numbers, but every world with rock in it was coloured by them.
const MEAN: [[f64; 6]; 5] = [
    [0.314, 0.349, 0.419, 0.448, 0.479, 0.523],
    [0.341, 0.408, 0.508, 0.537, 0.560, 0.585],
    [0.317, 0.428, 0.541, 0.562, 0.577, 0.593],
    [0.252, 0.448, 0.556, 0.571, 0.582, 0.595],
    [0.181, 0.459, 0.558, 0.571, 0.582, 0.596],
];
const MEAN_OCTAVES: [f64; 5] = [1.0, 2.0, 3.0, 5.0, 8.0];
const MEAN_ATTENUATION: [f64; 6] = [1.0, 1.25, 2.0, 2.5, 3.2, 5.0];

/// Look [`MEAN`] up, straight lines between its entries.
fn mean_tone(octaves: usize, attenuation: f64) -> f64 {
    let place = |marks: &[f64], x: f64| {
        let x = x.clamp(marks[0], marks[marks.len() - 1]);
        let i = marks[1..marks.len() - 1]
            .iter()
            .filter(|m| x >= **m)
            .count();
        (i, (x - marks[i]) / (marks[i + 1] - marks[i]))
    };
    let (row, down) = place(&MEAN_OCTAVES, octaves as f64);
    let (col, across) = place(&MEAN_ATTENUATION, attenuation);
    let on = |r: usize| MEAN[r][col] + (MEAN[r][col + 1] - MEAN[r][col]) * across;
    on(row) + (on(row + 1) - on(row)) * down
}

/// How much steeper this drawing's heights have to be taken than the ridged
/// noise's were, for the same `normal_strength` to look as rough.
const RELIEF: f32 = 2.7;

impl RockGenerator {
    /// The darker colour, the lighter one, and the mean the rock comes to.
    ///
    /// Every second terrain names them the other way round: `color_light`
    /// went on the ridges, and dark lines on a light stone were wanted.  Here
    /// the cracks are dark whichever way they are named.
    fn colors(&self) -> ([f32; 3], [f32; 3], [f64; 3]) {
        let c = &self.config;
        let mean = mean_between(
            c.color_dark,
            c.color_light,
            mean_tone(c.octaves, c.attenuation),
        );
        if lightness(c.color_dark) <= lightness(c.color_light) {
            (c.color_dark, c.color_light, mean)
        } else {
            (c.color_light, c.color_dark, mean)
        }
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let s = c.seed;
        let texels = width.min(height) as usize;
        // The torus radius of old: its ridges lay 2 pi of them to the tile.
        // The middle faces take their place and their size.
        let faces = (TAU * c.scale).max(4.0);
        // The largest are never fewer than nine across: with fewer, each is
        // a landmark that comes back with every tile.
        let large = Cells::new((faces * 0.45).max(9.0), Turn::SOME, s);
        let middle = Cells::new(faces, Turn::MOST, s ^ 0xB2);
        let small = Cells::new(faces * 2.3, Turn::HALF, s ^ 0xC3);
        // Sharper settings cut deeper creases, as they cut sharper ridges.
        let cut = (c.attenuation / 2.0).clamp(0.5, 1.6);
        let bend = 0.45 / faces;
        let (dark, light, _) = self.colors();
        let octaves = c.octaves.clamp(1, 12);

        Drawing::new(width, height, |x, y, u, v| {
            let wu = u + bend * fbm(u, v, faces * 0.6, 4, s ^ 0x51, texels);
            let wv = v + bend * fbm(u, v, faces * 0.6, 4, s ^ 0x52, texels);
            let a = large.facet(wu, wv, 1.5);
            let b = middle.facet(wu, wv, 1.4);
            let d = small.facet(wu, wv, 1.2);
            let grain = fbm(u, v, faces * 4.0, octaves.min(5), s ^ 0xD4, texels);
            let speck = cell_hash(i64::from(x), i64::from(y), s ^ 0xE5) - 0.5;
            // Cracks run where a noise crosses zero, and are open on part of
            // their length only.
            let line = fbm(wu, wv, faces * 0.6, 4, s ^ 0xF6, texels).abs();
            let open = smoothstep(0.15, 0.7, fbm(u, v, faces * 0.7, 2, s ^ 0x17, texels));
            let crack = (1.0 - smoothstep(0.0, 0.07, line)) * open;
            let crease = (a.crease.powi(6) * 0.5 + b.crease.powi(5) * 0.45).min(1.0) * cut;

            let tone = (a.tone - 0.5) * 0.10
                + (b.tone - 0.5) * 0.34
                + (d.tone - 0.5) * 0.26
                + b.height * 0.13
                + d.height * 0.14
                + grain * 0.15
                + speck * 0.12
                - crease * 0.16
                - crack * 0.42;
            // Past the light end only a little and past the dark end not at
            // all: a colour nobody chose shows at once.
            let color = between(dark, light, (0.53 + tone).clamp(0.0, 1.12));
            // Two colours that are nearly one leave the faces no difference;
            // this gives every stone a little of its own.
            let own = (1.0 + 0.30 * tone) as f32;
            Texel {
                height: (a.height * 0.21 + b.height * 0.26 + d.height * 0.12 + grain * 0.07
                    - crack * 0.20 * cut) as f32,
                color: color.map(|k| k * own),
                roughness: (0.66 - 0.12 * b.tone + 0.16 * crack + 0.05 * grain).clamp(0.45, 1.0)
                    as f32,
                occlusion: (1.0 - 0.55 * crack - 0.30 * crease).clamp(0.25, 1.0) as f32,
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
        drawing.hold_mean(self.colors().2);
        generate_surface_weathered(
            width,
            height,
            c.normal_strength * RELIEF,
            ws,
            &drawing,
            &c.weathering,
        )
    }
}

impl TextureGenerator for RockGenerator {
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
    use crate::weathering::Streaks;

    fn bake(config: RockConfig) -> TextureMap {
        RockGenerator::new(config)
            .generate(128, 128)
            .expect("generate")
    }

    fn streaked() -> RockConfig {
        RockConfig {
            weathering: WeatheringConfig {
                seed: 4,
                streaks: Streaks {
                    amount: 0.9,
                    density: 0.5,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn mean_luma(map: &TextureMap) -> f64 {
        map.albedo.chunks(4).map(|px| px[0] as f64).sum::<f64>() / (128.0 * 128.0)
    }

    /// Weathering is opt-in: the default config must produce exactly the rock
    /// it always did, or every downstream golden hash moves.
    #[test]
    fn weathering_is_off_by_default() {
        assert!(RockConfig::default().weathering.is_noop());
        let plain = bake(RockConfig::default());
        let explicit = bake(RockConfig {
            weathering: WeatheringConfig {
                seed: 99,
                ..Default::default()
            },
            ..Default::default()
        });
        assert_eq!(
            plain.albedo, explicit.albedo,
            "a no-op weathering config still changed the rock"
        );
    }

    /// Run-off stains deposit sediment, so they may only darken the face.
    #[test]
    fn streaks_darken_the_face() {
        let plain = bake(RockConfig::default());
        let aged = bake(streaked());
        assert_ne!(plain.albedo, aged.albedo, "streaks had no effect");
        assert!(
            mean_luma(&aged) < mean_luma(&plain),
            "streaks lightened the rock ({:.1} → {:.1})",
            mean_luma(&plain),
            mean_luma(&aged)
        );
    }

    /// Streaks are a colour/ORM effect; the rock itself is not re-carved.
    #[test]
    fn streaks_leave_the_height_field_alone() {
        assert_eq!(
            bake(RockConfig::default()).normal,
            bake(streaked()).normal,
            "streaks disturbed the height field"
        );
    }

    /// The stain length is tile-relative, so a config must age the same at any
    /// bake resolution rather than shrinking with the texel grid.
    #[test]
    fn streaking_is_resolution_relative() {
        let darkening = |size: u32| {
            let mean = |c: RockConfig| {
                let m = RockGenerator::new(c).generate(size, size).expect("bake");
                m.albedo.chunks(4).map(|px| px[0] as f64).sum::<f64>() / (size * size) as f64
            };
            mean(RockConfig::default()) - mean(streaked())
        };
        let small = darkening(128);
        let large = darkening(256);
        assert!(
            (small - large).abs() < small.abs().max(large.abs()) * 0.4,
            "streak darkening drifted with resolution: {small:.2} at 128\u{b2} vs {large:.2} at 256\u{b2}"
        );
    }
}
