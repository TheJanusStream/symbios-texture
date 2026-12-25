//! A surface drawn whole before it is packed, so that it can be put right as
//! a whole.
//!
//! [`SurfaceCell`] answers one texel at a time, which is enough while a
//! picture is only a sum of noises.  A drawing with faces, stones and cracks
//! in it has two things to settle that no single texel knows:
//!
//! - its **mean colour**.  Every world out there was coloured by its owner
//!   against the pictures of 0.8.1, so a redrawn texture has to come out as
//!   light, and of the same hue, as those did ([`Drawing::hold_mean`]).
//! - its **landmarks**.  One patch darker than the rest is seen coming back
//!   with every tile along a wall ([`Drawing::even_out`]).

use rayon::prelude::*;

use crate::surface::{SurfaceCell, SurfaceSample};

/// One finished texel.  Single precision throughout: a drawing keeps the
/// whole picture in memory.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Texel {
    /// Goes to the normal map as it is, like [`SurfaceSample::height`].
    pub height: f32,
    /// Linear RGB.
    pub color: [f32; 3],
    /// PBR roughness.
    pub roughness: f32,
    /// Ambient occlusion, 1 in the open.
    pub occlusion: f32,
}

/// A whole tile of [`Texel`]s.
pub(crate) struct Drawing {
    texels: Vec<Texel>,
    width: usize,
    height: usize,
}

impl Drawing {
    /// Draw every texel, rows side by side: `texel` gets the same `(x, y, u,
    /// v)` as [`SurfaceCell::sample`].
    pub fn new(
        width: u32,
        height: u32,
        texel: impl Fn(u32, u32, f64, f64) -> Texel + Sync,
    ) -> Self {
        let (w, h) = (width as usize, height as usize);
        let mut texels = vec![Texel::default(); w * h];
        texels.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let v = y as f64 / h as f64;
            for (x, slot) in row.iter_mut().enumerate() {
                *slot = texel(x as u32, y as u32, x as f64 / w as f64, v);
            }
        });
        Self {
            texels,
            width: w,
            height: h,
        }
    }

    /// A picture whose things were laid down one over the other, not asked
    /// for texel by texel.
    pub fn from_texels(texels: Vec<Texel>, width: u32, height: u32) -> Self {
        assert_eq!(texels.len(), width as usize * height as usize);
        Self {
            texels,
            width: width as usize,
            height: height as usize,
        }
    }

    /// Darken what lies lower than its surroundings `reach` of the tile about
    /// it, as light from an open sky leaves it: `strength` for each unit of
    /// depth, and never to under `least` of the light.
    pub fn sink(&mut self, reach: f64, strength: f64, least: f64) {
        let heights: Vec<f64> = self.texels.iter().map(|t| f64::from(t.height)).collect();
        let around = blur(&heights, self.width, self.height, reach);
        for ((t, here), around) in self.texels.iter_mut().zip(&heights).zip(&around) {
            let light = (1.0 - strength * (around - here)).clamp(least, 1.0) as f32;
            t.color = t.color.map(|c| c * light);
            t.occlusion *= light;
        }
    }

    /// Take away `amount` of every difference in lightness wider than about
    /// `reach` of the tile, so that no one place is darker than the rest and
    /// marks the repeat.  What is smaller than that stays as it was drawn.
    pub fn even_out(&mut self, reach: f64, amount: f64) {
        let light: Vec<f64> = self.texels.iter().map(|t| lightness(t.color)).collect();
        let mean = light.iter().sum::<f64>() / light.len().max(1) as f64;
        if mean <= 1e-6 {
            return;
        }
        let around = blur(&light, self.width, self.height, reach);
        for (t, here) in self.texels.iter_mut().zip(&around) {
            // Halves at most and doubles at most, so an all but black
            // picture is not torn up.
            let gain = (1.0 + amount * (mean / here.max(1e-6) - 1.0)).clamp(0.5, 2.0) as f32;
            t.color = t.color.map(|c| c * gain);
        }
    }

    /// Bring the mean colour to `mean`, each channel by one factor for the
    /// whole picture.
    pub fn hold_mean(&mut self, mean: [f64; 3]) {
        // Twice, because white cannot get whiter: what the clamp takes off
        // the brightest texels the others make up the second time.
        for _ in 0..2 {
            let mut sum = [0.0f64; 3];
            for t in &self.texels {
                for (s, c) in sum.iter_mut().zip(t.color) {
                    *s += f64::from(c);
                }
            }
            let n = self.texels.len().max(1) as f64;
            let gain: [f32; 3] = std::array::from_fn(|k| {
                let is = sum[k] / n;
                if is > 1e-6 {
                    (mean[k].max(0.0) / is) as f32
                } else {
                    1.0
                }
            });
            for t in &mut self.texels {
                t.color = std::array::from_fn(|k| (t.color[k] * gain[k]).clamp(0.0, 1.0));
            }
        }
    }
}

impl SurfaceCell for Drawing {
    fn sample(&self, x: u32, y: u32, _u: f64, _v: f64) -> SurfaceSample {
        let t = &self.texels[y as usize * self.width + x as usize];
        SurfaceSample {
            occlusion: t.occlusion,
            ..SurfaceSample::matte(f64::from(t.height), t.color, t.roughness)
        }
    }
}

/// How light a linear colour looks.
#[inline]
pub(crate) fn lightness(c: [f32; 3]) -> f64 {
    0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2])
}

/// `a` to `b` by `t`, past both ends when `t` is.
#[inline]
pub(crate) fn between(a: [f32; 3], b: [f32; 3], t: f64) -> [f32; 3] {
    let t = t as f32;
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

/// The colour `t` of the way from `a` to `b`, as a mean to hold.
#[inline]
pub(crate) fn mean_between(a: [f32; 3], b: [f32; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|k| f64::from(a[k]) + f64::from(b[k] - a[k]) * t)
}

/// The mean of `of(t)` where `t` is what a fractal sum of `octaves` gave on
/// the torus, brought to `[0, 1]`: the sums the drawings of 0.8.1 were made of.
///
/// They lie on a bell about a half, the narrower the more octaves, so what a
/// drawing did with them has a mean that can be worked out: which is how a
/// new drawing knows how light the old one was.
pub(crate) fn mean_over_noise(octaves: usize, of: impl Fn(f64) -> f64) -> f64 {
    // Measured, over two scales and six seeds.
    const SPREAD: [f64; 7] = [0.140, 0.105, 0.093, 0.087, 0.085, 0.083, 0.082];
    let spread = SPREAD[octaves.clamp(1, SPREAD.len()) - 1];
    let (mut sum, mut weights) = (0.0, 0.0);
    // Fine steps: a vein pattern folds this range over many times.
    for step in -300..=300i32 {
        let z = f64::from(step) * 0.0115;
        let weight = (-0.5 * z * z).exp();
        sum += weight * of(0.5 + z * spread);
        weights += weight;
    }
    sum / weights
}

/// Mean over a wrapping window `reach` of the tile to each side, taken twice
/// over so that the window has no corners.
fn blur(grid: &[f64], w: usize, h: usize, reach: f64) -> Vec<f64> {
    // Down is across of the picture on its side, so there is one loop and it
    // always runs along memory.
    let along = |src: &[f64], w: usize, h: usize| {
        let r = ((reach * w as f64).round() as usize).clamp(1, (w / 2).max(1));
        let span = (2 * r + 1) as f64;
        let mut turned = vec![0.0; w * h];
        for (y, row) in src.chunks(w).enumerate() {
            let at = |x: usize| row[x % w];
            // `+ w` keeps the first window's left end above zero.
            let mut sum: f64 = (0..=2 * r).map(|d| at(w + d - r)).sum();
            for x in 0..w {
                turned[x * h + y] = sum / span;
                sum += at(x + r + 1) - at(x + w - r);
            }
        }
        turned
    };
    let once = along(&along(grid, w, h), h, w);
    along(&along(&once, w, h), h, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripes() -> Drawing {
        Drawing::new(64, 32, |x, _, u, _| Texel {
            // One wide shadow over fine stripes.
            color: [(0.3 + 0.2 * (std::f64::consts::TAU * u).sin() + 0.05 * f64::from(x % 2))
                as f32; 3],
            ..Texel::default()
        })
    }

    fn mean(d: &Drawing) -> f64 {
        d.texels.iter().map(|t| f64::from(t.color[1])).sum::<f64>() / d.texels.len() as f64
    }

    #[test]
    fn the_mean_is_held() {
        let mut d = stripes();
        d.hold_mean([0.2, 0.42, 0.9]);
        assert!((mean(&d) - 0.42).abs() < 1e-3, "{}", mean(&d));
    }

    #[test]
    fn a_wide_shadow_goes_and_fine_stripes_stay() {
        let mut d = stripes();
        d.even_out(0.08, 1.0);
        let row = |x: usize| f64::from(d.texels[x].color[1]);
        let wide = ((row(16) + row(17)) - (row(48) + row(49))).abs() / 2.0;
        let fine = (row(16) - row(17)).abs();
        assert!(wide < 0.1, "the shadow is still {wide} deep, from 0.4");
        assert!(fine > 0.02, "the stripes went with it: {fine}");
    }

    #[test]
    fn blurring_wraps_and_keeps_the_sum() {
        let mut grid = vec![0.0; 40 * 24];
        grid[0] = 1.0;
        let b = blur(&grid, 40, 24, 0.1);
        assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((b[39] - b[1]).abs() < 1e-12, "both sides of the seam");
        assert!((b[23 * 40] - b[40]).abs() < 1e-12, "above and below it");
    }
}
