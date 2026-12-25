//! Brick texture generator using grid-based SDF with per-cell hashing.
//!
//! The algorithm:
//! 1. Scale UV into a brick grid (`u * cols`, `v * rows`).
//! 2. Offset each row by `row_id × row_offset` to create bonding patterns.
//! 3. Compute a rounded-box SDF in cell-local space to separate brick from mortar.
//! 4. Hash each cell's integer ID to derive a per-brick colour variance.
//! 5. Let the joints sway and the faces cloud over (`Pieces`), as far as
//!    `roughness` says.
//! 6. Blend toroidal surface-roughness FBM into the height field for micro-detail.

use noise::{Fbm, MultiFractal, Perlin};

use crate::math::cell_hash;
use crate::{
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    noise::{ToroidalNoise, normalize, sample_grid_into},
    pieces::Pieces,
    surface::{SurfaceCell, SurfaceSample, generate_surface_weathered},
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`BrickGenerator`].
///
/// For perfect vertical tiling the product `scale × row_offset` must be an
/// integer.  The default values (`scale = 4, row_offset = 0.5`) satisfy this
/// constraint (product = 2).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BrickConfig {
    /// PRNG seed for the deterministic noise pattern; different seeds give
    /// statistically-different textures from otherwise-identical configs.
    pub seed: u32,
    /// Number of brick rows across the tile (controls coarseness).
    pub scale: f64,
    /// Lateral offset per row as a fraction of brick width.
    /// `0.0` = stack bond, `0.5` = running bond, `0.333` = third bond.
    ///
    /// [`BrickGenerator::new`] snaps it so the product *is* one: a value
    /// authored off-grid lays the nearest bond that tiles (#14).
    pub row_offset: f64,
    /// Brick width-to-height ratio (e.g. `2.0` = standard 2:1 brick).
    ///
    /// Values below `1.0` give bricks taller than they are wide — soldier
    /// courses, on-end tiles, narrow vertical cladding.  The derived column
    /// count is `round(scale × aspect_ratio)`, floored at one column, so a
    /// very small ratio bottoms out at a single brick per row rather than
    /// collapsing the grid.
    pub aspect_ratio: f64,
    /// Mortar gap as a fraction of cell height \[0, 0.4\].
    pub mortar_size: f64,
    /// Corner bevel radius as a fraction of `mortar_size` \[0, 1\].
    pub bevel: f64,
    /// Per-brick colour jitter \[0, 1\].  `0.0` = uniform, `1.0` = highly varied.
    pub cell_variance: f64,
    /// Surface pitting / roughness noise intensity \[0, 1\].
    pub roughness: f64,
    /// Brick face colour in linear RGB \[0, 1\].
    pub color_brick: [f32; 3],
    /// Mortar colour in linear RGB \[0, 1\].
    pub color_mortar: [f32; 3],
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

impl BrickConfig {
    /// Snap `row_offset` so `scale × row_offset` is an integer — the bond only
    /// continues across the V seam when it is.  The genotype fixup applies
    /// this after every mutation and [`BrickGenerator::new`] applies it to
    /// whatever it is handed, so the two paths cannot disagree.
    pub fn snap_row_offset(&mut self) {
        if self.scale > 0.0 {
            self.row_offset = (self.scale * self.row_offset).round() / self.scale;
        }
    }
}

impl Default for BrickConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            scale: 4.0,
            row_offset: 0.5,
            aspect_ratio: 2.0,
            mortar_size: 0.05,
            bevel: 0.5,
            cell_variance: 0.15,
            roughness: 0.5,
            color_brick: [0.56, 0.28, 0.18],
            color_mortar: [0.76, 0.73, 0.67],
            weathering: WeatheringConfig::default(),
            normal_strength: 4.0,
        }
    }
}

/// Procedural brick-wall texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`BrickConfig`].  Construct
/// via [`BrickGenerator::new`] and call `generate` directly, or spawn a
/// `PendingTexture::brick` task for non-blocking generation.
///
/// Noise objects are built in the constructor so that calling `generate`
/// multiple times (e.g. producing size variants of the same material)
/// does not repeat the initialisation cost.
pub struct BrickGenerator {
    config: BrickConfig,
    rough_noise: ToroidalNoise<Fbm<Perlin>>,
}

impl BrickGenerator {
    /// Create a new generator with the given configuration.
    ///
    /// Builds the noise objects up front so that repeated
    /// calls to [`generate`](TextureGenerator::generate) skip initialisation.
    pub fn new(mut config: BrickConfig) -> Self {
        config.snap_row_offset();
        let fbm_rough: Fbm<Perlin> = Fbm::new(config.seed.wrapping_add(50)).set_octaves(4);
        let rough_noise = ToroidalNoise::new(fbm_rough, config.scale * config.aspect_ratio * 2.0);

        Self {
            config,
            rough_noise,
        }
    }
}

/// Per-generation sampler: pitting grid + derived bond-layout constants.
struct BrickCell<'a> {
    config: &'a BrickConfig,
    rough_grid: &'a [f64],
    /// Sway of the joints and shades of the faces.
    pieces: Pieces,
    /// Bevel radius in cell-fraction space.
    bevel_r: f64,
    /// Inner half-extents for the rounded-box SDF.
    hx: f64,
    hy: f64,
    /// Integer row / column counts so the grid tiles exactly.
    scale: f64,
    cols: f64,
    width: usize,
}

impl SurfaceCell for BrickCell<'_> {
    fn sample(&self, x: u32, y: u32, u: f64, v: f64) -> SurfaceSample {
        let c = self.config;

        let (lu, lv) = self.pieces.lay(u, v);
        let v_scaled = lv * self.scale;
        let row_id = v_scaled.floor();
        let v_frac = v_scaled.fract();

        let u_shifted = lu * self.cols + row_id * c.row_offset;
        // The bond shift pushes the column index out of `[0, cols)`: at `u = 0`
        // the index is `floor(row_id × row_offset)` and at `u → 1` it is that
        // plus `cols`.  A brick straddling the U seam therefore has two indices
        // — one on each side — and hashing them raw gives it two colours with a
        // hard vertical join down the tile edge (overlands #968 photographed
        // it).  Wrapping into `[0, cols)` makes the two halves agree, and it is
        // exact rather than approximate because `cols` is an integer by
        // construction (see `generate_inner`).
        //
        // `brick_id_v` needs no wrap: rows are integral too, so a course never
        // straddles the V seam.  What the V seam *does* need is the bond to
        // line up across it, which is a constraint on the caller's numbers
        // rather than something the hash can repair — see [`BrickConfig`].
        let brick_id_u = (u_shifted.floor() as i64).rem_euclid(self.cols as i64);
        let brick_id_v = row_id as i64;
        let u_frac = u_shifted.fract();

        // Cell-centered coordinates in [-0.5, 0.5].
        let cx = u_frac - 0.5;
        let cy = v_frac - 0.5;

        // Rounded-box SDF: negative inside brick, positive in mortar.
        let dx = cx.abs() - self.hx;
        let dy = cy.abs() - self.hy;
        let sdf =
            (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() + dx.max(dy).min(0.0) - self.bevel_r;

        let raw_surf = normalize(self.rough_grid[y as usize * self.width + x as usize]);

        let (h_val, color) = if sdf < 0.0 {
            // Inside brick: bevel ramp + surface roughness.
            let edge_t = ((-sdf) / (self.bevel_r + 0.01)).clamp(0.0, 1.0);
            let noise_bump = (raw_surf - 0.5) * c.roughness * 0.4;
            let h_val = (edge_t + noise_bump * edge_t).clamp(0.0, 1.0);

            // Per-brick colour variance via integer cell hash.
            let cv = cell_hash(brick_id_u, brick_id_v, c.seed);
            let jitter = (cv - 0.5) * 2.0 * c.cell_variance;
            let color = [
                (c.color_brick[0] + jitter as f32).clamp(0.0, 1.0),
                (c.color_brick[1] + jitter as f32 * 0.7).clamp(0.0, 1.0),
                (c.color_brick[2] + jitter as f32 * 0.5).clamp(0.0, 1.0),
            ];
            let face = self.pieces.face(u, v, (brick_id_u, brick_id_v));
            let color = color.map(|k| (k * face).clamp(0.0, 1.0));
            (h_val, color)
        } else {
            // Mortar gap: subtle texture.
            (raw_surf * c.roughness * 0.04, c.color_mortar)
        };

        // ORM: roughness higher in mortar, lower on smooth brick.
        let rough_val = if sdf < 0.0 {
            0.45 + raw_surf as f32 * 0.3
        } else {
            0.90
        };

        SurfaceSample::matte(h_val, color, rough_val)
    }
}

impl BrickGenerator {
    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        mut ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let c = &self.config;

        // Toroidal surface-roughness FBM for pitting detail.
        let mut rough_grid = ws.as_deref_mut().map_or_else(Vec::new, |w| w.take_grid());
        sample_grid_into(
            &self.rough_noise.held_by(width, height),
            width,
            height,
            &mut rough_grid,
        );

        // Bevel radius in cell-fraction space.
        let bevel_r = (c.bevel * c.mortar_size * 0.5).max(0.0);
        // Both row count and column count must be integers for the grid to tile.
        let scale = c.scale.round();
        // At least one column: an `aspect_ratio` small enough that
        // `scale × aspect_ratio` rounds to zero would otherwise flatten
        // every row into a single constant sample.
        let cols = (scale * c.aspect_ratio).round().max(1.0);
        let cell = BrickCell {
            config: c,
            rough_grid: &rough_grid,
            pieces: Pieces::new(
                (cols, scale),
                2.0 * c.mortar_size / cols.max(scale),
                c.roughness,
                width.min(height) as usize,
                c.seed,
            ),
            bevel_r,
            hx: (0.5 - c.mortar_size - bevel_r).max(0.0),
            hy: (0.5 - c.mortar_size - bevel_r).max(0.0),
            scale,
            cols,
            width: width as usize,
        };
        let result = generate_surface_weathered(
            width,
            height,
            c.normal_strength,
            ws.as_deref_mut(),
            &cell,
            &c.weathering,
        );

        if let Some(ws) = ws {
            ws.return_grid(rough_grid);
        }
        result
    }
}

impl TextureGenerator for BrickGenerator {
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

// --- helpers ----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Every config below lays four courses, so `v = 0.125` is the middle of
    /// the bottom one. Sampling a course *centre* matters: the boundaries at
    /// `v = 0.25 · n` — including the exact midpoint — are solid mortar, and
    /// read as flat no matter how the bond is laid.
    const COURSE_CENTRE_V: f64 = 0.125;

    /// Index of the first byte of the scanline through a course centre.
    fn course_centre_row(width: u32, height: u32) -> usize {
        (height as f64 * COURSE_CENTRE_V) as usize * width as usize * 4
    }

    /// Number of distinct albedo values along that scanline — a proxy for
    /// "the bond has columns", since mortar joints are the only thing that
    /// varies a row horizontally.
    fn horizontal_variety(map: &TextureMap, width: u32, height: u32) -> usize {
        let row = course_centre_row(width, height);
        (0..width as usize)
            .map(|x| map.albedo[row + x * 4])
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    /// Albedo triple at one texel.
    fn albedo_at(map: &TextureMap, width: u32, x: usize, y: usize) -> [u8; 3] {
        let i = (y * width as usize + x) * 4;
        [map.albedo[i], map.albedo[i + 1], map.albedo[i + 2]]
    }

    /// The scanline through the centre of course `row`, as albedo reds.
    fn course_scanline(map: &TextureMap, width: u32, height: u32, scale: f64, row: u32) -> Vec<u8> {
        let v = (row as f64 + 0.5) / scale;
        let y = (height as f64 * v) as usize;
        (0..width as usize)
            .map(|x| albedo_at(map, width, x, y)[0])
            .collect()
    }

    /// The lateral offset, in texels, that best aligns `b` onto `a` — i.e. how
    /// far the bond stepped sideways between two courses.  Searched over one
    /// brick width, since the pattern repeats at that period.
    fn best_shift(a: &[u8], b: &[u8], period: usize) -> usize {
        let w = a.len();
        (0..period)
            .min_by_key(|s| {
                (0..w)
                    .map(|x| a[x].abs_diff(b[(x + s) % w]) as u64)
                    .sum::<u64>()
            })
            .expect("period is non-zero")
    }

    /// A brick that straddles the U seam must be one colour, not two.
    ///
    /// The sequence: `scale = 4, aspect_ratio = 2` lays eight columns, and
    /// `row_offset = 0.5` shifts every odd course by half a brick, so the
    /// brick on course 1 is cut in half by `u = 0` — its right half renders at
    /// the left edge of the tile and its left half at the right edge.  Before
    /// the wrap those two halves hashed as column 0 and column 8 and drew two
    /// different colours; the tile then showed a hard vertical join down its
    /// own edge wherever it was applied (overlands #968).
    ///
    /// Course 0 is deliberately *not* sampled: it is unshifted, so `u = 0`
    /// lands on a mortar joint there and the two edges match whatever the hash
    /// does.  Only a staggered course can catch this.
    #[test]
    fn a_brick_straddling_the_u_seam_is_one_colour() {
        let cfg = BrickConfig {
            scale: 4.0,
            aspect_ratio: 2.0,
            row_offset: 0.5,
            // The surface FBM is toroidal but not identical one texel either
            // side of the seam, and it would mask the comparison; the bug is
            // in the per-cell hash, so isolate that.
            roughness: 0.0,
            cell_variance: 0.5,
            ..Default::default()
        };
        let (w, h) = (256, 256);
        let map = BrickGenerator::new(cfg).generate(w, h).expect("generate");
        let y = (h as f64 * 0.375) as usize; // centre of course 1, the staggered one
        let left = albedo_at(&map, w, 0, y);
        let right = albedo_at(&map, w, w as usize - 1, y);
        assert_eq!(
            left, right,
            "the two halves of the seam-straddling brick drew different colours",
        );
    }

    /// The bond only continues across the V seam when `scale × row_offset` is
    /// an integer, which [`BrickConfig`] has always documented and which, since
    /// 0.7.0, [`BrickGenerator::new`] enforces by snapping `row_offset` the way
    /// the genotype fixup already did (#14).  Measured as a step rather than
    /// an absolute offset: every interior pair of courses steps sideways by
    /// the same amount, so the seam pair must step by that same amount too.
    /// `scale = 5, row_offset = 0.4` gives a product of 2 and always held;
    /// `row_offset = 0.5` gives 2.5, used to jump by more than an eighth of a
    /// brick, and now snaps to 3 — `row_offset = 0.6` — before a pixel is
    /// drawn.
    #[test]
    fn the_constructor_snaps_row_offset_so_the_v_seam_bond_holds() {
        let (w, h) = (640, 640);
        let scale = 5.0;
        let step = |row_offset: f64| {
            let cfg = BrickConfig {
                scale,
                aspect_ratio: 2.0,
                row_offset,
                roughness: 0.0,
                cell_variance: 0.0,
                ..Default::default()
            };
            let map = BrickGenerator::new(cfg).generate(w, h).expect("generate");
            let cols = (scale * 2.0) as usize;
            let period = w as usize / cols;
            let line = |row| course_scanline(&map, w, h, scale, row);
            let interior = best_shift(&line(0), &line(1), period);
            // Course `scale - 1` is what course 0 of the tile above sits on.
            let seam = best_shift(&line(scale as u32 - 1), &line(0), period);
            (interior, seam, period)
        };

        for row_offset in [0.4, 0.5] {
            let (interior, seam, period) = step(row_offset);
            let slack = period / 16;
            assert!(
                interior.abs_diff(seam) <= slack,
                "row_offset {row_offset} should carry the bond across the seam: interior step \
                 {interior}, seam step {seam}, period {period}",
            );
        }

        // The snap is the fixup's, exactly: 0.5 at scale 5 lays what 0.6 lays.
        let bake = |row_offset: f64| {
            BrickGenerator::new(BrickConfig {
                scale,
                row_offset,
                ..Default::default()
            })
            .generate(64, 64)
            .expect("generate")
            .albedo
        };
        assert_eq!(bake(0.5), bake(0.6));
    }

    #[test]
    fn sub_unit_aspect_ratio_keeps_a_bond() {
        // scale × aspect_ratio = 0.4, which rounds to zero columns. Floored
        // at one, the row still carries a mortar joint at each edge; without
        // the floor `u` drops out of the cell coordinate and the scanline
        // flattens to a single value.
        let cfg = BrickConfig {
            scale: 4.0,
            aspect_ratio: 0.1,
            roughness: 0.0,
            cell_variance: 0.0,
            ..Default::default()
        };
        let map = BrickGenerator::new(cfg).generate(64, 64).expect("generate");
        assert!(
            horizontal_variety(&map, 64, 64) > 1,
            "a sub-unit aspect ratio should still lay one brick per row, not a flat field",
        );
    }

    #[test]
    fn aspect_ratio_drives_the_column_count() {
        // Tall bricks pack fewer joints across a row than wide ones, so the
        // wide config must not read as narrower than the tall one.
        let bake = |aspect_ratio| {
            let cfg = BrickConfig {
                scale: 4.0,
                aspect_ratio,
                roughness: 0.0,
                cell_variance: 0.0,
                ..Default::default()
            };
            let map = BrickGenerator::new(cfg)
                .generate(128, 128)
                .expect("generate");
            // Count mortar runs: transitions into the light mortar colour.
            let row = course_centre_row(128, 128);
            (1..128)
                .filter(|x| {
                    let prev = map.albedo[row + (x - 1) * 4];
                    let cur = map.albedo[row + x * 4];
                    cur > prev + 8
                })
                .count()
        };
        assert!(
            bake(0.5) < bake(3.0),
            "0.5 should read as taller/narrower bricks than 3.0",
        );
    }
}
