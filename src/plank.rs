//! Plank / siding texture generator using domain-warped anisotropic noise.
//!
//! The algorithm:
//! 1. Divide V into horizontal plank bands, so every board is long in U.
//! 2. Per band, add a deterministic phase offset so grain de-correlates
//!    between planks.
//! 3. Sample anisotropic grain FBM - low frequency along U, the board's
//!    length, and high across it in V - so the grain lines run along each
//!    board; optionally warp them across the board with a low-frequency FBM
//!    that tiles in U.
//! 4. Overlay sparse Worley knots at the scaled knot density.
//! 5. Apply a thin joint gap at plank boundaries.
//!
//! Until 0.8.0 step 3 ran the other way - high frequency along U - which
//! drew the grain as streaks across every board (#23).

use std::f64::consts::TAU;

use noise::core::worley::ReturnType;
use noise::{Fbm, MultiFractal, NoiseFn, Perlin, Worley};
use rayon::prelude::*;

use crate::math::cell_hash;
use crate::{
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    noise::{Held, ToroidalNoise, normalize},
    pieces::Pieces,
    surface::{SurfaceCell, SurfaceSample, generate_surface_weathered, lerp},
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`PlankGenerator`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlankConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Number of planks visible vertically.
    pub plank_count: f64,
    /// Grain spatial scale (controls how fine the grain lines are).
    pub grain_scale: f64,
    /// Gap between planks as a fraction of plank height \[0, 0.3\].
    pub joint_width: f64,
    /// Horizontal stagger of end-joints between adjacent planks \[0, 1\].
    pub stagger: f64,
    /// Worley-knot density: fraction of cells that contain a knot \[0, 1\].
    pub knot_density: f64,
    /// Domain-warp strength that bends grain lines \[0, 1\].
    pub grain_warp: f64,
    /// Light wood colour in linear RGB \[0, 1\].
    pub color_wood_light: [f32; 3],
    /// Dark wood colour in linear RGB \[0, 1\].
    pub color_wood_dark: [f32; 3],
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

impl Default for PlankConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            plank_count: 5.0,
            grain_scale: 12.0,
            joint_width: 0.06,
            stagger: 0.5,
            knot_density: 0.25,
            grain_warp: 0.35,
            color_wood_light: [0.72, 0.52, 0.30],
            color_wood_dark: [0.42, 0.26, 0.12],
            weathering: WeatheringConfig::default(),
            normal_strength: 2.5,
        }
    }
}

/// Procedural wood-plank / siding texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`PlankConfig`].  Construct
/// via [`PlankGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::plank` task for non-blocking generation.
///
/// Noise objects are built in the constructor so that calling `generate`
/// multiple times (e.g. producing size variants of the same material)
/// does not repeat the initialisation cost.  Worley knot noise is still
/// constructed in `generate()` because `Worley` is `!Send`.
pub struct PlankGenerator {
    config: PlankConfig,
    fbm_warp: Fbm<Perlin>,
    grain_noise: ToroidalNoise<Fbm<Perlin>>,
}

impl PlankGenerator {
    /// Create a new generator with the given configuration.
    ///
    /// Builds the noise objects up front so that repeated
    /// calls to [`generate`](TextureGenerator::generate) skip initialisation.
    pub fn new(config: PlankConfig) -> Self {
        let fbm_warp: Fbm<Perlin> = Fbm::new(config.seed).set_octaves(3);
        let grain_fbm: Fbm<Perlin> = Fbm::new(config.seed.wrapping_add(100)).set_octaves(5);
        let grain_noise = ToroidalNoise::new(grain_fbm, 1.0);
        Self {
            config,
            fbm_warp,
            grain_noise,
        }
    }
}

/// What a plank has of its own, drawn once for all its texels.
struct Board {
    /// Per-plank de-correlation phase, so grain does not repeat board to board.
    phase: f64,
    /// Lateral shift of this plank's end-joints.
    stagger_phase: f64,
    /// How light each length of it is, about one: no two boards of a floor
    /// came out of the same trunk.
    shade: [f64; LENGTHS],
}

/// Lengths of board laid end to end along one plank.
const LENGTHS: usize = 3;

/// How much lighter or darker one length of board is than the next.
const BOARD_SHADES: f64 = 0.10;

/// How far from machine-planed the boards are, for [`Pieces`].
const SAWN: f64 = 0.4;

/// How far across the grain FBM's V circle one board's height runs, in
/// turns. With the circle's radius at the grain scale (12 by default) that
/// is about fifteen units of noise from one edge of a board to the other:
/// the grain lines a board shows across its width.
const GRAIN_TURNS_PER_BOARD: f64 = 0.2;

/// Along the board the grain changes this much more slowly than across it.
const GRAIN_ALONG_RATIO: f64 = 0.08;

/// The radius of the U circle the warp FBM is sampled on: a circumference of
/// two units over the tile's width, the frequency the warp has always had,
/// sampled on a circle so that it tiles in U.
const WARP_RADIUS: f64 = 1.0 / std::f64::consts::PI;

/// Per-generation sampler: the noise objects, the knot grid and the boards.
struct PlankCell<'a> {
    config: &'a PlankConfig,
    fbm_warp: &'a Fbm<Perlin>,
    grain_noise: &'a ToroidalNoise<Held>,
    knot_grid: &'a [f64],
    boards: &'a [Board],
    /// Sway of the joints and shades of the faces.
    pieces: Pieces,
    /// Grain frequency along U, the board's length - low, so a grain line
    /// runs a long way along the board.
    g_freq_u: f64,
    /// Grain frequency across the board, in V - high, so a board shows many
    /// grain lines across its width.
    g_freq_v: f64,
    width: usize,
}

impl SurfaceCell for PlankCell<'_> {
    fn sample(&self, x: u32, y: u32, u: f64, v: f64) -> SurfaceSample {
        let c = self.config;
        let (lu, lv) = self.pieces.lay(u, v);
        let across = lv * self.boards.len() as f64;
        let number = (across as usize).min(self.boards.len() - 1);
        let (board, v_frac) = (&self.boards[number], across.fract());
        let joint_half = c.joint_width * 0.5;
        // The gap at the top or bottom of a plank.
        let in_joint = v_frac < joint_half || v_frac > 1.0 - joint_half;

        // Staggered end-joint.
        let u_stagger = (lu + board.stagger_phase).rem_euclid(1.0) * LENGTHS as f64;
        let stagger_frac = u_stagger.fract();
        let length = if c.stagger > 0.01 {
            (u_stagger as usize).min(LENGTHS - 1)
        } else {
            0 // one board from end to end
        };
        let in_end_joint = c.stagger > 0.01
            && (stagger_frac < c.joint_width * 0.5 || stagger_frac > 1.0 - c.joint_width * 0.5);

        if in_joint || in_end_joint {
            // Joint / shadow line.
            let jc = lerp3(c.color_wood_dark, [0.05, 0.03, 0.01], 0.5);
            return SurfaceSample::matte(0.0, jc, JOINT_ROUGHNESS);
        }

        // Domain warp: a low-frequency FBM, on a circle in U so that it
        // tiles, bends the grain lines across the board.
        let warp = self.fbm_warp.get([
            (TAU * u).cos() * WARP_RADIUS,
            (TAU * u).sin() * WARP_RADIUS,
            v * 2.0,
        ]) * c.grain_warp
            * 0.08;

        // Anisotropic grain: slow along the board (U, shifted per plank so
        // neighbours do not line up), fast across it (V).
        let u_grain = (u + board.phase * 0.7 + length as f64 * 0.31).rem_euclid(1.0);
        // Each plank starts its grain at its own place on the circle, and
        // crosses it board edge to board edge.
        let v_grain = board.phase + v_frac * GRAIN_TURNS_PER_BOARD + warp;
        let grain_raw = self.grain_noise.get_precomputed(
            (TAU * u_grain).cos() * self.g_freq_u,
            (TAU * u_grain).sin() * self.g_freq_u,
            (TAU * v_grain).cos() * self.g_freq_v,
            (TAU * v_grain).sin() * self.g_freq_v,
        );
        let grain_t = normalize(grain_raw); // [0, 1]

        // Knot: Worley cell distance → circular depression.
        let knot_raw = self.knot_grid[y as usize * self.width + x as usize];
        // Invert: low distance = near knot centre = depression.
        let knot_t = ((0.5 - knot_raw * 0.5) - (1.0 - c.knot_density))
            .max(0.0)
            .min(c.knot_density)
            / c.knot_density.max(0.01);
        let knot_depression = knot_t.powi(2);

        // Height: grain + knot depression.
        let h_val = (grain_t * (1.0 - knot_depression * 0.6)).clamp(0.0, 1.0);

        // Colour: lerp light ↔ dark by grain, darken at knots.
        let color_t = (grain_t as f32 - knot_depression as f32 * 0.4).clamp(0.0, 1.0);
        let color = [
            lerp(c.color_wood_dark[0], c.color_wood_light[0], color_t),
            lerp(c.color_wood_dark[1], c.color_wood_light[1], color_t),
            lerp(c.color_wood_dark[2], c.color_wood_light[2], color_t),
        ];
        let face =
            self.pieces.face(u, v, (number as i64, length as i64)) * board.shade[length] as f32;
        let color = color.map(|k| (k * face).clamp(0.0, 1.0));

        // ORM: knots and dark grain are rougher.
        SurfaceSample::matte(h_val, color, 0.50 + (1.0 - color_t) * 0.35)
    }
}

impl PlankGenerator {
    /// The Worley grid the knots read, one value per texel.
    ///
    /// `noise::Worley` holds an `Rc` and is `!Sync`, so each parallel row
    /// constructs its own instance — deterministic from the seed and only a
    /// few microseconds each.
    fn knot_grid(&self, w: usize, h: usize, plank_count: f64) -> Vec<f64> {
        let c = &self.config;
        let freq = plank_count * 1.5;
        let col_cos: Vec<f64> = (0..w)
            .map(|x| (TAU * x as f64 / w as f64).cos() * freq)
            .collect();
        let col_sin: Vec<f64> = (0..w)
            .map(|x| (TAU * x as f64 / w as f64).sin() * freq)
            .collect();
        let row_cos: Vec<f64> = (0..h)
            .map(|y| (TAU * y as f64 / h as f64).cos() * freq)
            .collect();
        let row_sin: Vec<f64> = (0..h)
            .map(|y| (TAU * y as f64 / h as f64).sin() * freq)
            .collect();
        let mut grid = vec![0.0f64; w * h];
        grid.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let worley =
                Worley::new(c.seed.wrapping_add(200)).set_return_type(ReturnType::Distance);
            let knot_noise = ToroidalNoise::new(worley, freq);
            for (x, slot) in row.iter_mut().enumerate() {
                *slot = knot_noise.get_precomputed(col_cos[x], col_sin[x], row_cos[y], row_sin[y]);
            }
        });
        grid
    }

    /// The boards of the tile, with their shades laid evenly about one: the
    /// few boards of a tile must not come out light or dark as a whole.
    fn boards(&self, plank_count: f64) -> Vec<Board> {
        let c = &self.config;
        let mut boards: Vec<Board> = (0..plank_count.max(1.0) as i64)
            .map(|i| Board {
                phase: cell_hash(i, 0, c.seed),
                stagger_phase: cell_hash(i, 1, c.seed) * c.stagger,
                shade: std::array::from_fn(|k| cell_hash(i, 2 + k as i64, c.seed)),
            })
            .collect();
        // Without end joints a plank is its first length alone.
        let lengths = if c.stagger > 0.01 { LENGTHS } else { 1 };
        let shades = || boards.iter().flat_map(|b| &b.shade[..lengths]);
        let mean = shades().sum::<f64>() / (boards.len() * lengths) as f64;
        for shade in boards.iter_mut().flat_map(|b| &mut b.shade) {
            *shade = 1.0 + 2.0 * BOARD_SHADES * (*shade - mean);
        }
        boards
    }

    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        workspace: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let c = &self.config;

        // plank_count must be an integer for the grid to tile vertically.
        let plank_count = c.plank_count.round();
        let (w, h) = (width as usize, height as usize);

        let knot_grid = self.knot_grid(w, h, plank_count);
        let boards = self.boards(plank_count);
        // Grain lines across all the boards, and so to a texel.
        let lines = GRAIN_TURNS_PER_BOARD * TAU * c.grain_scale * plank_count;
        let grain_noise = self.grain_noise.held_at(lines / f64::from(height));
        let cell = PlankCell {
            config: c,
            fbm_warp: &self.fbm_warp,
            grain_noise: &grain_noise,
            knot_grid: &knot_grid,
            boards: &boards,
            pieces: Pieces::new(
                (LENGTHS as f64, plank_count),
                c.joint_width / plank_count.max(1.0),
                SAWN,
                w.min(h),
                c.seed,
            ),
            g_freq_u: c.grain_scale * GRAIN_ALONG_RATIO,
            g_freq_v: c.grain_scale,
            width: w,
        };
        generate_surface_weathered(
            width,
            height,
            c.normal_strength,
            workspace,
            &cell,
            &c.weathering,
        )
    }
}

impl TextureGenerator for PlankGenerator {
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

/// Roughness of a joint pixel.
///
/// Until 0.7.0 this named the byte the hand-rolled loop had *truncated* to —
/// `(0.92 * 255.0) as u8` is 234 — so that the port to the surface driver
/// could be proved free of visual change.  It is the intended value now and
/// packs 235, rounded like every other ORM channel (#18).
const JOINT_ROUGHNESS: f32 = 0.92;

// --- helpers ----------------------------------------------------------------

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The luminance of each texel of a bake, row-major.
    fn luminance(map: &TextureMap) -> Vec<f64> {
        let texels = (map.width * map.height) as usize;
        map.albedo[..texels * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64)
            .collect()
    }

    /// A plank with nothing on it but grain and its joints between boards:
    /// no knots, no end joints.
    fn bare_grain() -> PlankConfig {
        PlankConfig {
            knot_density: 0.0,
            stagger: 0.0,
            ..PlankConfig::default()
        }
    }

    /// Whether row `y` of a `size`-texel bake is clear of a joint between
    /// boards, with a texel to spare either side.
    fn inside_a_board(c: &PlankConfig, y: usize, size: usize) -> bool {
        let plank_count = c.plank_count.round();
        let margin = c.joint_width * 0.5 + 1.0 / size as f64 * plank_count;
        let v_frac = (y as f64 / size as f64 * plank_count).fract();
        v_frac > margin && v_frac < 1.0 - margin
    }

    /// #23: the grain runs along each board - long in U, where the boards
    /// run - so the albedo changes far less from one texel to the next along
    /// a board than across it. Until 0.8.0 it was the other way round: the
    /// grain was drawn as streaks across every board.
    #[test]
    fn the_grain_runs_along_the_boards() {
        let size = 256;
        let c = bare_grain();
        let map = PlankGenerator::new(c.clone())
            .generate(size as u32, size as u32)
            .expect("a bake");
        let l = luminance(&map);
        let (mut along, mut across, mut pairs) = (0.0, 0.0, 0usize);
        for y in 0..size - 1 {
            if !inside_a_board(&c, y, size) || !inside_a_board(&c, y + 1, size) {
                continue;
            }
            for x in 0..size - 1 {
                along += (l[y * size + x + 1] - l[y * size + x]).abs();
                across += (l[(y + 1) * size + x] - l[y * size + x]).abs();
                pairs += 1;
            }
        }
        assert!(
            pairs > size * size / 2,
            "the boards were read: {pairs} pairs"
        );
        let (along, across) = (along / pairs as f64, across / pairs as f64);
        assert!(
            along * 3.0 < across,
            "the grain changes {along:.3} a texel along the boards and {across:.3} across them"
        );
    }

    /// The grain still tiles in U: the step from the tile's last column back
    /// to its first is no bigger than a step between neighbours inside it -
    /// the warp is sampled on a circle in U, as the grain is.
    #[test]
    fn the_grain_tiles_in_u() {
        let size = 256;
        let c = bare_grain();
        let map = PlankGenerator::new(c.clone())
            .generate(size as u32, size as u32)
            .expect("a bake");
        let l = luminance(&map);
        let (mut seam, mut inside, mut rows) = (0.0, 0.0, 0usize);
        for y in (0..size).filter(|&y| inside_a_board(&c, y, size)) {
            seam += (l[y * size] - l[y * size + size - 1]).abs();
            inside += (0..size - 1)
                .map(|x| (l[y * size + x + 1] - l[y * size + x]).abs())
                .sum::<f64>()
                / (size - 1) as f64;
            rows += 1;
        }
        let (seam, inside) = (seam / rows as f64, inside / rows as f64);
        assert!(
            seam < inside * 2.0 + 0.5,
            "the seam steps {seam:.3}, a step inside the tile {inside:.3}"
        );
    }
}
