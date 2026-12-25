//! Core trait and data types shared by all texture generators.
//!
//! This module is Bevy-free: it produces raw [`TextureMap`] pixel buffers and
//! the full mipmap chain.  The Bevy upload adapters (`GeneratedHandles`,
//! `map_to_images`, `map_to_images_card`) live in the `bevy_symbios_texture`
//! wrapper crate's `generator` module, which re-exports everything here.

use std::sync::OnceLock;

use rayon::prelude::*;

/// Error returned when texture dimensions are invalid.
#[derive(Debug)]
pub enum TextureError {
    /// Either `width` or `height` was zero, which is not a valid wgpu texture size.
    ZeroDimension {
        /// Requested width (texels) — at least one of `width`/`height` is zero.
        width: u32,
        /// Requested height (texels) — at least one of `width`/`height` is zero.
        height: u32,
    },
    /// One or both dimensions exceeded [`MAX_DIMENSION`].
    DimensionTooLarge {
        /// Requested width (texels).
        width: u32,
        /// Requested height (texels).
        height: u32,
        /// The hard cap; equal to [`MAX_DIMENSION`] at the time the error was raised.
        max: u32,
    },
}

impl std::fmt::Display for TextureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TextureError::ZeroDimension { width, height } => write!(
                f,
                "texture dimensions must be non-zero (got {width}×{height})"
            ),
            TextureError::DimensionTooLarge { width, height, max } => write!(
                f,
                "texture dimensions {width}×{height} exceed MAX_DIMENSION={max}"
            ),
        }
    }
}

impl std::error::Error for TextureError {}

/// Raw pixel buffers produced by a [`TextureGenerator`].
pub struct TextureMap {
    /// RGBA8 sRGB-encoded colour (albedo) pixels, row-major.
    ///
    /// The base level occupies the first `width × height × 4` bytes.  When
    /// [`mip_level_count`](TextureMap::mip_level_count) is greater than 1,
    /// the remaining mip levels follow contiguously (see
    /// [`with_mips`](TextureMap::with_mips)).
    pub albedo: Vec<u8>,
    /// RGBA8 linear tangent-space normal map pixels, row-major.  Same
    /// base-plus-mips layout as `albedo`.
    pub normal: Vec<u8>,
    /// RGBA8 ORM (Occlusion/Roughness/Metallic) pixels, row-major.  Same
    /// base-plus-mips layout as `albedo`.
    pub roughness: Vec<u8>,
    /// Optional RGBA8 sRGB-encoded emissive (glow) pixels, row-major.  Same
    /// base-plus-mips layout as `albedo`.  `None` for non-glowing generators;
    /// `Some` for `LavaGenerator`.  When present the polling systems assign it
    /// to `StandardMaterial::emissive_texture` and, because Bevy multiplies
    /// that texture by the material's `emissive` colour factor, default an
    /// unset factor to white so the glow shows.
    pub emissive: Option<Vec<u8>>,
    /// Texture width in texels.
    pub width: u32,
    /// Texture height in texels.
    pub height: u32,
    /// Number of mip levels contained in the pixel buffers, including the
    /// base level.  `1` means base level only (what `generate()` produces);
    /// larger values mean [`with_mips`](TextureMap::with_mips) has appended
    /// the full chain and upload becomes a pure move.
    pub mip_level_count: u32,
}

impl TextureMap {
    /// Compute the full mipmap pyramid for all three maps, appending the
    /// levels to the pixel buffers (type-correct averaging per map — see
    /// the module docs of `map_to_images`).
    ///
    /// The async generation tasks call this **on the worker thread** right
    /// after `generate()`, so the main-thread upload in the polling systems
    /// is a pure buffer move instead of a multi-megapixel box-filter pass
    /// (a guaranteed frame hitch at 4096²).  Synchronous callers may invoke
    /// it themselves; `map_to_images` computes the chain on demand when
    /// it is absent.
    ///
    /// No-op if the chain is already present.
    pub fn with_mips(mut self) -> Self {
        if self.mip_level_count > 1 {
            return self;
        }
        let (albedo, count) =
            generate_mipmaps(self.albedo, self.width, self.height, MipmapMode::Srgb);
        let mut albedo = albedo;
        keep_coverage(&mut albedo, self.width as usize, self.height as usize);
        let (normal, _) =
            generate_mipmaps(self.normal, self.width, self.height, MipmapMode::Normal);
        let (roughness, _) =
            generate_mipmaps(self.roughness, self.width, self.height, MipmapMode::Linear);
        self.albedo = albedo;
        self.normal = normal;
        self.roughness = roughness;
        if let Some(emissive) = self.emissive.take() {
            let (emissive, _) =
                generate_mipmaps(emissive, self.width, self.height, MipmapMode::Srgb);
            self.emissive = Some(emissive);
        }
        self.mip_level_count = count;
        self
    }

    /// The byte length of the base level (`width × height × 4`) — the
    /// prefix of each pixel buffer that excludes any appended mip levels.
    #[inline]
    pub fn base_len(&self) -> usize {
        self.width as usize * self.height as usize * 4
    }
}

/// Reusable scratch buffers for texture generation.
///
/// At high resolutions each `Vec<f64>` noise grid is large (128 MB at
/// 4096×4096).  Generators that produce multiple grids can spike memory by
/// hundreds of megabytes per task.  A `Workspace` lets callers pre-allocate
/// these buffers once and pass them into [`TextureGenerator::generate_with_workspace`]
/// so the same heap memory is reused across generations instead of being
/// allocated and freed on every call.
///
/// # Example
///
/// ```rust
/// use symbios_texture::generator::{Workspace, TextureGenerator};
/// use symbios_texture::thatch::{ThatchConfig, ThatchGenerator};
///
/// let generator = ThatchGenerator::new(ThatchConfig::default());
/// let mut ws = Workspace::new();
///
/// // First call allocates; subsequent calls reuse the same buffers.
/// let map1 = generator.generate_with_workspace(256, 256, &mut ws).unwrap();
/// let map2 = generator.generate_with_workspace(256, 256, &mut ws).unwrap();
/// assert_eq!(map1.albedo, map2.albedo);
/// ```
pub struct Workspace {
    /// Pool of reusable `f64` grid buffers (noise samples, height maps, etc.).
    ///
    /// Generators call [`Workspace::take_grid`] to borrow a buffer and
    /// [`Workspace::return_grid`] to put it back when done.
    grids: Vec<Vec<f64>>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl Workspace {
    /// Create an empty workspace.  Buffers are allocated on first use.
    pub fn new() -> Self {
        Self { grids: Vec::new() }
    }

    /// Take a grid buffer from the pool, or create a new empty one.
    ///
    /// The returned `Vec` may have leftover capacity from a previous call —
    /// callers should `clear()` or use [`sample_grid_into`] which handles
    /// resizing.
    ///
    /// [`sample_grid_into`]: crate::noise::sample_grid_into
    pub fn take_grid(&mut self) -> Vec<f64> {
        self.grids.pop().unwrap_or_default()
    }

    /// Return a grid buffer to the pool for reuse by the next generation.
    pub fn return_grid(&mut self, buf: Vec<f64>) {
        self.grids.push(buf);
    }
}

/// Trait for procedural texture configuration structs.
///
/// Each struct that drives a specific texture type (bark, rock, ground, …)
/// should provide an implementation that turns its configuration into a
/// fully-populated [`TextureMap`].
pub trait TextureGenerator {
    /// Generate albedo, normal, and roughness pixel buffers at the given size.
    ///
    /// Returns [`TextureError`] if `width` or `height` is zero or exceeds
    /// [`MAX_DIMENSION`].
    fn generate(&self, width: u32, height: u32) -> Result<TextureMap, TextureError>;

    /// Generate using pre-allocated scratch buffers from `workspace`.
    ///
    /// The default implementation ignores the workspace and delegates to
    /// [`generate`](TextureGenerator::generate).  Generators that allocate
    /// large intermediate grids (e.g. [`ThatchGenerator`], [`BarkGenerator`])
    /// override this to pull buffers from the workspace, avoiding repeated
    /// 128 MB+ allocations at high resolutions.
    ///
    /// [`ThatchGenerator`]: crate::thatch::ThatchGenerator
    /// [`BarkGenerator`]: crate::bark::BarkGenerator
    fn generate_with_workspace(
        &self,
        width: u32,
        height: u32,
        _workspace: &mut Workspace,
    ) -> Result<TextureMap, TextureError> {
        self.generate(width, height)
    }
}

/// Maximum allowed texture dimension (per side).
///
/// Capped at 4096 to bound peak memory usage.  At 8192 the bark generator
/// alone requires ~1.75 GB per task; with four concurrent tasks that exceeds
/// 7 GB and OOMs mid-range machines.  At 4096 the peak is ~450 MB per task.
pub const MAX_DIMENSION: u32 = 4096;

/// Dimension guard for texture generators.
///
/// Call at the top of every [`TextureGenerator::generate`] implementation.
/// Returns an error for zero-sized textures (invalid wgpu resources) or
/// dimensions that exceed [`MAX_DIMENSION`].
#[inline]
pub fn validate_dimensions(width: u32, height: u32) -> Result<(), TextureError> {
    if width == 0 || height == 0 {
        return Err(TextureError::ZeroDimension { width, height });
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(TextureError::DimensionTooLarge {
            width,
            height,
            max: MAX_DIMENSION,
        });
    }
    Ok(())
}

/// Controls how mipmap averages are computed for different texture types.
#[derive(Clone, Copy)]
pub(crate) enum MipmapMode {
    /// Albedo: decode from sRGB, average in linear light, re-encode to sRGB.
    /// Averaging in non-linear space makes mipmaps artificially dark.
    Srgb,
    /// Normal map: decode XYZ to [-1, 1], average, renormalize, re-encode.
    /// Averaging without renormalization shrinks or zeroes the normal length.
    Normal,
    /// ORM / linear maps: average directly in u8 space (already linear).
    Linear,
}

/// Decode an sRGB u8 value to linear-light f32.
pub(crate) fn srgb_to_linear(v: u8) -> f32 {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
    })[v as usize]
}

/// Alpha at and over which a masked texel is drawn: the cutoff of 0.5 every
/// cut-out card is shown with.
const CUTOFF: usize = 128;

/// Whether `level` is a cut-out: some of it is not there, and nearly all of it
/// is either there or not.  Glows, mist and glass have alphas between, which
/// are blended, and mean what they say at every size.
fn is_cut_out(level: &[u8]) -> bool {
    let (mut gone, mut between) = (0usize, 0usize);
    for texel in level.as_chunks::<4>().0 {
        gone += usize::from(texel[3] < 16);
        between += usize::from((16..240).contains(&texel[3]));
    }
    let texels = level.len() / 4;
    gone * 50 > texels && between * 10 < texels
}

/// Keep a cut-out as dense in its small mip levels as it is in the full one:
/// scale each level's alpha until as large a share of it passes the cutoff
/// (Castano 2010).
///
/// Averaging alone takes a leaf's thin parts under the cutoff, level by level,
/// so a bush or a tuft of grass got thinner with distance and then vanished.
fn keep_coverage(chain: &mut [u8], width: usize, height: usize) {
    let base = width * height * 4;
    if base == 0 || !is_cut_out(&chain[..base]) {
        return;
    }
    let drawn = |level: &[u8]| {
        let hits = level
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|t| usize::from(t[3]) >= CUTOFF);
        hits.count() as f64 / (level.len() / 4) as f64
    };
    let wanted = drawn(&chain[..base]);
    let (mut at, mut w, mut h) = (base, width, height);
    while w > 1 || h > 1 {
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
        let level = &mut chain[at..at + w * h * 4];
        let mut count = [0usize; 256];
        for texel in level.as_chunks::<4>().0 {
            count[usize::from(texel[3])] += 1;
        }
        // The alpha that has the wanted share of the level at or over it, or
        // as near to it as the level's own steps come.
        let (mut over, mut best, mut off) = (0usize, CUTOFF, f64::MAX);
        for alpha in (1..256).rev() {
            over += count[alpha];
            let here = (over as f64 / (w * h) as f64 - wanted).abs();
            if count[alpha] > 0 && here < off {
                (best, off) = (alpha, here);
            }
        }
        let gain = CUTOFF as f32 / best as f32;
        for texel in level.as_chunks_mut::<4>().0 {
            texel[3] = (f32::from(texel[3]) * gain).round().min(255.0) as u8;
        }
        at += w * h * 4;
    }
}

/// Average a 2×2 block of RGBA8 pixels according to `mode`.
fn average_block(pixels: &[[u8; 4]], mode: MipmapMode) -> [u8; 4] {
    let n = pixels.len() as f32;
    match mode {
        MipmapMode::Linear => {
            let mut rgba = [0u32; 4];
            for p in pixels {
                for i in 0..4 {
                    rgba[i] += p[i] as u32;
                }
            }
            let count = pixels.len() as u32;
            [
                (rgba[0] / count) as u8,
                (rgba[1] / count) as u8,
                (rgba[2] / count) as u8,
                (rgba[3] / count) as u8,
            ]
        }
        MipmapMode::Srgb => {
            // Linearise, average in linear light, re-encode as sRGB.
            // Alpha is always linear - average directly.  A texel counts for
            // as much as there is of it, so that what a card has written
            // behind its transparent parts does not tint its edges; where
            // nothing is there at all, all count the same.
            let whole = pixels.iter().all(|p| p[3] == 0);
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0u32;
            let mut weight = 0.0f32;
            for p in pixels {
                let k = if whole { 1.0 } else { f32::from(p[3]) };
                r += srgb_to_linear(p[0]) * k;
                g += srgb_to_linear(p[1]) * k;
                b += srgb_to_linear(p[2]) * k;
                weight += k;
                a += p[3] as u32;
            }
            [
                linear_to_srgb(r / weight),
                linear_to_srgb(g / weight),
                linear_to_srgb(b / weight),
                (a / pixels.len() as u32) as u8,
            ]
        }
        MipmapMode::Normal => {
            // Decode XYZ from [0,255] → [-1,1], average, renormalize, re-encode.
            // Without renormalization, averaging +X and -X gives a zero vector
            // which produces black pixels and NaN propagation in PBR shaders.
            let mut nx = 0.0f32;
            let mut ny = 0.0f32;
            let mut nz = 0.0f32;
            for p in pixels {
                nx += p[0] as f32 / 127.5 - 1.0;
                ny += p[1] as f32 / 127.5 - 1.0;
                nz += p[2] as f32 / 127.5 - 1.0;
            }
            nx /= n;
            ny /= n;
            nz /= n;
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            nx /= len;
            ny /= len;
            nz /= len;
            let enc = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            [enc(nx), enc(ny), enc(nz), 255]
        }
    }
}

/// Recursively downsamples a base RGBA8 image to generate all mipmap levels.
///
/// Appends each successive level (half width, half height) directly onto
/// `data` using a 2×2 box filter.  `mode` controls how the box filter
/// averages pixels — see [`MipmapMode`].  Non-power-of-two dimensions are
/// handled by clamping the source 2×2 block to the actual image boundary.
///
/// Returns the expanded buffer and the total number of mip levels
/// (including level 0).
pub(crate) fn generate_mipmaps(
    mut data: Vec<u8>,
    base_width: u32,
    base_height: u32,
    mode: MipmapMode,
) -> (Vec<u8>, u32) {
    let mut mip_level_count = 1u32;
    let mut current_width = base_width as usize;
    let mut current_height = base_height as usize;
    let mut prev_offset = 0usize;

    while current_width > 1 || current_height > 1 {
        let next_width = current_width.max(2) / 2;
        let next_height = current_height.max(2) / 2;
        let next_offset = data.len();

        data.resize(next_offset + next_width * next_height * 4, 0);

        // The freshly-appended level is disjoint from its source level, so
        // split the buffer and fill the new level's rows in parallel on the
        // ambient rayon pool.  Byte-identical to serial filling.
        let (prev_all, next_level) = data.split_at_mut(next_offset);
        let prev_level = &prev_all[prev_offset..];

        next_level
            .par_chunks_mut(next_width * 4)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..next_width {
                    let sx = x * 2;
                    let sy = y * 2;

                    let mut pixels = [[0u8; 4]; 4];
                    let mut count = 0usize;

                    for dy in 0..2usize {
                        if sy + dy >= current_height {
                            continue;
                        }
                        for dx in 0..2usize {
                            if sx + dx >= current_width {
                                continue;
                            }
                            let src_idx = ((sy + dy) * current_width + (sx + dx)) * 4;
                            pixels[count] = [
                                prev_level[src_idx],
                                prev_level[src_idx + 1],
                                prev_level[src_idx + 2],
                                prev_level[src_idx + 3],
                            ];
                            count += 1;
                        }
                    }

                    let avg = average_block(&pixels[..count], mode);
                    let dst = x * 4;
                    row[dst..dst + 4].copy_from_slice(&avg);
                }
            });

        prev_offset = next_offset;
        current_width = next_width;
        current_height = next_height;
        mip_level_count += 1;
    }

    (data, mip_level_count)
}

/// Convert a linear-light `f32` in `[0, 1]` to an sRGB-encoded `u8`.
///
/// Uses a 4096-entry lookup table (built once via [`OnceLock`]) to avoid
/// calling `f32::powf` millions of times per texture.  The input is quantised
/// to the nearest 1/4095 step before the lookup; the step is ~0.000244,
/// which keeps the maximum output error well below one count in u8.
///
/// A 256-entry table would be insufficient: the sRGB curve is steep near
/// zero and the first non-zero bin (linear ≈ 1/255) maps to sRGB ≈ 13,
/// making output values 1–12 unreachable.  4096 bins avoid that gap.
#[inline]
pub(crate) fn linear_to_srgb(linear: f32) -> u8 {
    const N: usize = 4096;
    static LUT: OnceLock<[u8; N]> = OnceLock::new();
    let lut = LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / (N - 1) as f32;
            let encoded = if c <= 0.003_130_8 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            (encoded * 255.0).round() as u8
        })
    });
    lut[(linear.clamp(0.0, 1.0) * (N - 1) as f32).round() as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rock::{RockConfig, RockGenerator};

    /// Share of each mip level that passes the cutoff, the full size first.
    fn drawn_by_level(map: &TextureMap) -> Vec<f64> {
        let (mut at, mut w, mut h) = (0, map.width as usize, map.height as usize);
        (0..map.mip_level_count)
            .map(|_| {
                let level = &map.albedo[at..at + w * h * 4];
                at += level.len();
                (w, h) = ((w / 2).max(1), (h / 2).max(1));
                let hits = level
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|t| t[3] >= 128)
                    .count();
                hits as f64 / (level.len() / 4) as f64
            })
            .collect()
    }

    /// Cut-out cards stay as dense down to eight texels across as they are in
    /// full.
    #[test]
    fn cut_outs_stay_dense_in_the_distance() {
        use crate::grass::{GrassTuftConfig, GrassTuftGenerator};
        use crate::needle::{NeedleConfig, NeedleGenerator};
        let grass = GrassTuftGenerator::new(GrassTuftConfig::default()).generate(256, 256);
        let needle = NeedleGenerator::new(NeedleConfig::default()).generate(256, 256);
        for (name, map) in [("grass", grass), ("needle", needle)] {
            let drawn = drawn_by_level(&map.expect("a bake").with_mips());
            for (level, share) in drawn[..6].iter().enumerate() {
                assert!(
                    (share / drawn[0] - 1.0).abs() < 0.15,
                    "{name}: level {level} draws {share:.3} of itself, the full size {:.3}",
                    drawn[0]
                );
            }
        }
    }

    /// Mist, glows and glass are blended: their alpha is an amount, and a
    /// smaller picture has the same amount.
    #[test]
    fn soft_alpha_is_left_alone() {
        use crate::puff::{PuffConfig, PuffGenerator};
        use crate::stained_glass::{StainedGlassConfig, StainedGlassGenerator};
        let puff = PuffGenerator::new(PuffConfig::default()).generate(64, 64);
        let glass = StainedGlassGenerator::new(StainedGlassConfig::default()).generate(64, 64);
        for map in [puff, glass] {
            let map = map.expect("a bake").with_mips();
            let mean = |level: &[u8]| {
                level
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|t| f64::from(t[3]))
                    .sum::<f64>()
                    / (level.len() / 4) as f64
            };
            let base = map.base_len();
            let (full, half) = (
                mean(&map.albedo[..base]),
                mean(&map.albedo[base..base + base / 4]),
            );
            assert!(
                (full - half).abs() < 1.5,
                "alpha {full:.1} became {half:.1}"
            );
        }
    }

    /// What lies behind the transparent part of a card does not tint its edge.
    #[test]
    fn edges_keep_their_own_colour() {
        let green = [10, 200, 10, 255];
        let block = [green, [255, 255, 255, 0], green, [255, 255, 255, 0]];
        assert_eq!(average_block(&block, MipmapMode::Srgb), [10, 200, 10, 127]);
    }

    #[test]
    fn with_mips_appends_full_chain_and_is_idempotent() {
        let map = RockGenerator::new(RockConfig::default())
            .generate(8, 8)
            .expect("8x8 generation")
            .with_mips();
        // 8 → 4 → 2 → 1: four levels.
        assert_eq!(map.mip_level_count, 4);
        let expected = (64 + 16 + 4 + 1) * 4;
        assert_eq!(map.albedo.len(), expected);
        assert_eq!(map.normal.len(), expected);
        assert_eq!(map.roughness.len(), expected);

        let again = map.with_mips();
        assert_eq!(again.mip_level_count, 4);
        assert_eq!(again.albedo.len(), expected, "with_mips must be a no-op");
    }
}
