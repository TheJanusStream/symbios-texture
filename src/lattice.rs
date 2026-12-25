//! Noise on a flat lattice that wraps, for drawings that say how many things
//! lie across one tile.
//!
//! The torus noise of [`crate::noise`] takes a radius: a scale of 3 means 19
//! cells to the tile, and every octave doubles that with no end.  Here a
//! drawing asks for `cells` and gets that many, a sum of octaves ends where
//! the picture can no longer hold them, and there is no sine or cosine, so
//! the bytes are the same on every machine and a sample costs a quarter.
//!
//! Everything tiles for the same reason: cell numbers wrap at a whole count.

use crate::math::cell_hash;

/// Unit directions, none of them along an axis: a gradient that lies along
/// one leaves a line of its lattice flat, which the eye finds at once.
const GRADIENTS: [(f64, f64); 8] = {
    const P: f64 = 0.923_879_532_511_286_7;
    const Q: f64 = 0.382_683_432_365_089_8;
    [
        (P, Q),
        (-P, Q),
        (P, -Q),
        (-P, -Q),
        (Q, P),
        (-Q, P),
        (Q, -P),
        (-Q, -P),
    ]
};

/// The least texels a cell may be wide before its noise is only flicker.
const TEXELS_PER_CELL: f64 = 2.5;

/// A turn of the lattice that still wraps: `(a u + b v, a v - b u)` with
/// whole `a` and `b` moves by whole numbers when `u` or `v` moves by one.
///
/// Turned layers hide the lattice, and keep its lines off the tile's edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Turn(pub f64, pub f64);

impl Turn {
    /// Square with the tile.
    pub const NONE: Self = Self(1.0, 0.0);
    /// 27 degrees.
    pub const SOME: Self = Self(2.0, 1.0);
    /// 45 degrees.
    pub const HALF: Self = Self(1.0, 1.0);
    /// 63 degrees.
    pub const MOST: Self = Self(1.0, 2.0);

    /// The point in the turned frame.
    #[inline]
    pub fn apply(self, u: f64, v: f64) -> (f64, f64) {
        (self.0 * u + self.1 * v, self.0 * v - self.1 * u)
    }

    /// The whole cell count of the turned lattice that comes nearest to
    /// `cells` across the tile: turning stretches the frame.
    #[inline]
    pub fn cells(self, cells: f64) -> i64 {
        let stretch = (self.0 * self.0 + self.1 * self.1).sqrt();
        ((cells / stretch).round() as i64).max(1)
    }
}

/// The whole number at or under `x`, and what is left over.
///
/// Written out because `f64::floor` is a call into the system's library on
/// the plainest x86-64, and noise asks for it more often than for all else.
#[inline]
fn split(x: f64) -> (i64, f64) {
    let toward_zero = x as i64;
    let whole = toward_zero - i64::from(x < toward_zero as f64);
    (whole, x - whole as f64)
}

/// `i` on a ring of `n`.  Nearly always at most one turn off, which saves the
/// division.
#[inline]
fn ring(i: i64, n: i64) -> i64 {
    let i = if i < 0 {
        i + n
    } else if i >= n {
        i - n
    } else {
        i
    };
    if (0..n).contains(&i) {
        i
    } else {
        i.rem_euclid(n)
    }
}

/// The gradient at a corner against the offset to it.  The hash is that of
/// [`cell_hash`], cut down to the three bits wanted here.
#[inline]
fn gradient(x: i64, y: i64, seed: u32, fx: f64, fy: f64) -> f64 {
    let mut h = u64::from(seed)
        ^ (x as u64).wrapping_mul(6_364_136_223_846_793_005)
        ^ (y as u64).wrapping_mul(1_442_695_040_888_963_407);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    let (gx, gy) = GRADIENTS[(h >> 61) as usize];
    gx * fx + gy * fy
}

/// Gradient noise with `cx` by `cy` cells to the tile, about `[-1, 1]` with
/// a mean of zero.  Unequal counts draw it out: grain, straw, brushed stone.
#[inline]
pub(crate) fn perlin(u: f64, v: f64, cx: i64, cy: i64, seed: u32) -> f64 {
    let (ix, fx) = split(u * cx as f64);
    let (iy, fy) = split(v * cy as f64);
    let ease = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (sx, sy) = (ease(fx), ease(fy));
    let (x0, y0) = (ring(ix, cx), ring(iy, cy));
    let x1 = if x0 + 1 == cx { 0 } else { x0 + 1 };
    let y1 = if y0 + 1 == cy { 0 } else { y0 + 1 };
    let a = gradient(x0, y0, seed, fx, fy);
    let b = gradient(x1, y0, seed, fx - 1.0, fy);
    let c = gradient(x0, y1, seed, fx, fy - 1.0);
    let d = gradient(x1, y1, seed, fx - 1.0, fy - 1.0);
    let (near, far) = (a + (b - a) * sx, c + (d - c) * sx);
    (near + (far - near) * sy) * 1.5
}

/// Octaves of [`perlin`], each twice as fine and half as strong, ending where
/// a cell would be under [`TEXELS_PER_CELL`] of a picture `texels` wide.
///
/// The octaves left out are taken off the result, not made up for: what a
/// small picture cannot hold is missing from it, and the rest is as strong as
/// in a large one.
pub(crate) fn fbm(u: f64, v: f64, cells: f64, octaves: usize, seed: u32, texels: usize) -> f64 {
    const TURNS: [Turn; 4] = [Turn::NONE, Turn::SOME, Turn::HALF, Turn::MOST];
    // `Turn::cells`, worked out: one over the root of 1, 5, 2 and 5.
    const SHRINK: [f64; 4] = [
        1.0,
        0.447_213_595_499_958,
        std::f64::consts::FRAC_1_SQRT_2,
        0.447_213_595_499_958,
    ];
    let (mut sum, mut power) = (0.0, 0.0);
    let (mut cells, mut strength) = (cells.max(1.0), 1.0);
    for octave in 0..octaves {
        if octave == 0 || cells * TEXELS_PER_CELL <= texels as f64 {
            let turn = TURNS[octave % 4];
            let (a, b) = turn.apply(u, v);
            let n = ((cells * SHRINK[octave % 4] + 0.5) as i64).max(1);
            sum += strength * perlin(a, b, n, n, seed.wrapping_add(octave as u32 * 7919));
        }
        power += strength * strength;
        strength *= 0.5;
        cells *= 2.0;
    }
    sum / f64::sqrt(power.max(1e-9))
}

/// A lattice of cells whose own numbers are drawn once and looked up after:
/// a sample reads nine cells, and hashing them all again for every texel was
/// most of its cost.
pub(crate) struct Cells {
    nx: i64,
    ny: i64,
    turn: Turn,
    /// Six numbers in `[0, 1)` for each cell.
    own: Vec<[f64; 6]>,
}

/// One face of broken stone at a point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Facet {
    /// Height of the broken surface, about `[-1, 1]`.
    pub height: f64,
    /// A number of the face's own, `[0, 1)`.
    pub tone: f64,
    /// How near the crease to the next face is: 1 on it, 0 inside.
    pub crease: f64,
}

/// One round thing lying at a point: a pebble, a chip, a pore.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Lump {
    /// 0 at its rim and outside, 1 at the top of the largest.
    pub height: f64,
    /// A number of its own, `[0, 1)`.
    pub tone: f64,
}

impl Cells {
    /// About `cells` of them across the tile, on a lattice turned by `turn`.
    pub fn new(cells: f64, turn: Turn, seed: u32) -> Self {
        let n = turn.cells(cells);
        Self::with(n, n, turn, seed)
    }

    /// `across` by `down` cells, square with the tile: straws, boards' grain,
    /// anything that runs one way.
    pub fn oblong(across: f64, down: f64, seed: u32) -> Self {
        Self::with(across.round() as i64, down.round() as i64, Turn::NONE, seed)
    }

    fn with(nx: i64, ny: i64, turn: Turn, seed: u32) -> Self {
        // Three at least: a sample looks at the cells to both sides of its
        // own, and must not find the same one there twice.
        let (nx, ny) = (nx.max(3), ny.max(3));
        let own = (0..nx * ny)
            .map(|i| {
                std::array::from_fn(|k| cell_hash(i % nx, i / nx, seed.wrapping_add(k as u32 + 1)))
            })
            .collect();
        Self { nx, ny, turn, own }
    }

    /// Call `visit` with the offset to each of the nine nearest cells'
    /// corners, in cells, and the numbers of that cell.
    #[inline]
    fn around(&self, u: f64, v: f64, mut visit: impl FnMut(f64, f64, &[f64; 6])) {
        let (a, b) = self.turn.apply(u, v);
        let (cx, fx) = split(a * self.nx as f64);
        let (cy, fy) = split(b * self.ny as f64);
        for j in -1..=1i64 {
            let row = ring(cy + j, self.ny) * self.nx;
            for i in -1..=1i64 {
                let own = &self.own[(row + ring(cx + i, self.nx)) as usize];
                visit(fx - i as f64, fy - j as f64, own);
            }
        }
    }

    /// Broken faces: every cell is a tilted plane, and the highest one shows.
    /// `tilt` is how steep they lean.
    pub fn facet(&self, u: f64, v: f64, tilt: f64) -> Facet {
        let (mut best, mut second, mut tone) = (f64::MIN, f64::MIN, 0.0);
        self.around(u, v, |x, y, own| {
            let dx = x - (0.1 + 0.8 * own[0]);
            let dy = y - (0.1 + 0.8 * own[1]);
            let plane = (own[2] - 0.5) * 0.9
                + tilt * ((own[3] - 0.5) * dx + (own[4] - 0.5) * dy) * 2.0
                - 1.1 * (dx * dx + dy * dy);
            if plane > best {
                second = best;
                best = plane;
                tone = own[5];
            } else if plane > second {
                second = plane;
            }
        });
        Facet {
            height: (best + 0.35).clamp(-1.2, 1.2),
            tone,
            crease: (1.0 - (best - second) * 4.0).clamp(0.0, 1.0),
        }
    }

    /// Round things lying about, in `share` of the cells, no two of a size:
    /// many small ones and few large.  `largest` is the radius of the
    /// largest, in cells, at most a half.
    pub fn lump(&self, u: f64, v: f64, share: f64, largest: f64) -> Lump {
        let mut top = Lump::default();
        self.around(u, v, |x, y, own| {
            if own[2] >= share {
                return;
            }
            // The number that let this one lie here, spread out again, so a
            // low share does not mean only one size.
            let size = (own[2] / share).powi(2);
            let radius = largest * (0.35 + 0.65 * size);
            let dx = x - (0.2 + 0.6 * own[0]);
            let dy = y - (0.2 + 0.6 * own[1]);
            // Longer one way than the other, and lying at any angle.
            let (lean, long) = (own[3] - 0.5, 0.78 + 0.44 * own[4]);
            let (a, b) = (dx * long + dy * lean, dy / long - dx * lean);
            let inside = 1.0 - (a * a + b * b) / (radius * radius);
            if inside > 0.0 {
                let height = inside.sqrt() * radius / largest;
                if height > top.height {
                    top = Lump {
                        height,
                        tone: own[5],
                    };
                }
            }
        });
        top
    }

    /// Thin things lying about, one to a cell: blades, straws, scratches.
    /// They run along U give or take `spread` turns, are up to `length`
    /// cells long to each side of their middle and `width` cells to each
    /// side of their line, and the one on top has the highest `tone`, so an
    /// upper one is also the lighter one.
    pub fn blade(&self, u: f64, v: f64, spread: f64, length: f64, width: f64) -> Lump {
        let mut top = Lump::default();
        self.around(u, v, |x, y, own| {
            if own[2] <= top.tone && top.height > 0.0 {
                return;
            }
            let dx = x - (0.1 + 0.8 * own[0]);
            let dy = y - (0.1 + 0.8 * own[1]);
            let (sin, cos) = turned((own[3] - 0.5) * spread);
            let (a, b) = (dx * cos + dy * sin, dy * cos - dx * sin);
            let along = a / (length * (0.55 + 0.45 * own[4]));
            // Bowed a little, and running out to a point.
            let across = (b + (own[5] - 0.5) * 0.35 * length * along * along) / width;
            let inside = (1.0 - along * along) - across * across;
            if inside > 0.0 {
                top = Lump {
                    height: inside.sqrt(),
                    tone: own[2],
                };
            }
        });
        top
    }

    /// Straws hanging down V, one to a cell, longer than their cell and each
    /// leaning up to `lean` cells to a side; `width` is half of one's
    /// thickness, in cells.  As with [`Self::blade`], the one on top has the
    /// highest `tone`.
    pub fn straw(&self, u: f64, v: f64, lean: f64, width: f64) -> Lump {
        let mut top = Lump::default();
        self.around(u, v, |x, y, own| {
            if own[2] <= top.tone && top.height > 0.0 {
                return;
            }
            let down = (y - (0.2 + 0.6 * own[1])) / (0.6 + 0.4 * own[4]);
            if down.abs() >= 1.0 {
                return;
            }
            let across = (x - (0.1 + 0.8 * own[0]) - lean * (own[3] - 0.5) * 2.0 * down) / width;
            let inside = 1.0 - across * across;
            if inside > 0.0 {
                top = Lump {
                    height: inside.sqrt(),
                    tone: own[2],
                };
            }
        });
        top
    }
}

/// Sine and cosine of a part of a turn between minus a half and a half, by a
/// quarter-wave polynomial: whole arithmetic, so the same on every machine.
#[inline]
pub(crate) fn turned(turn: f64) -> (f64, f64) {
    let wave = |t: f64| {
        // A parabola on each half wave, then the usual correction to it.
        let t = t - (t + 0.5).floor();
        let p = 8.0 * t - 16.0 * t * t.abs();
        0.225 * (p * p.abs() - p) + p
    };
    (wave(turn), wave(turn + 0.25))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every layer comes back to itself one tile on, whatever its turn.
    #[test]
    fn everything_wraps() {
        for turn in [Turn::NONE, Turn::SOME, Turn::HALF, Turn::MOST] {
            let cells = Cells::new(9.0, turn, 5);
            let straws = Cells::oblong(24.0, 5.0, 8);
            for k in 0..200 {
                let (u, v) = (k as f64 * 0.137 % 1.0, k as f64 * 0.311 % 1.0);
                for (du, dv) in [(1.0, 0.0), (0.0, 1.0)] {
                    let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} against {b}");
                    near(
                        cells.facet(u, v, 1.4).height,
                        cells.facet(u + du, v + dv, 1.4).height,
                    );
                    near(
                        cells.lump(u, v, 0.4, 0.5).height,
                        cells.lump(u + du, v + dv, 0.4, 0.5).height,
                    );
                    near(
                        cells.blade(u, v, 1.0, 1.0, 0.2).tone,
                        cells.blade(u + du, v + dv, 1.0, 1.0, 0.2).tone,
                    );
                    near(
                        straws.straw(u, v, 0.3, 0.2).tone,
                        straws.straw(u + du, v + dv, 0.3, 0.2).tone,
                    );
                    near(
                        fbm(u, v, 6.0, 5, 3, 1024),
                        fbm(u + du, v + dv, 6.0, 5, 3, 1024),
                    );
                    near(perlin(u, v, 40, 7, 3), perlin(u + du, v + dv, 40, 7, 3));
                }
            }
        }
    }

    #[test]
    fn turning_is_sine_and_cosine() {
        for k in -10..=10 {
            let t = f64::from(k) / 20.0;
            let (sin, cos) = turned(t);
            assert!((sin - (t * std::f64::consts::TAU).sin()).abs() < 2e-3);
            assert!((cos - (t * std::f64::consts::TAU).cos()).abs() < 2e-3);
        }
    }

    /// A sum of octaves stops where the picture does: asking for more than a
    /// 64 texel picture can hold changes only the share each octave has.
    #[test]
    fn octaves_end_with_the_picture() {
        let share = |octaves: i32| (0..octaves).map(|o| 0.25f64.powi(o)).sum::<f64>().sqrt();
        // 6, 12 and 24 cells fit into 64 texels; 48 do not.
        for k in 0..50 {
            let (u, v) = (k as f64 * 0.137 % 1.0, k as f64 * 0.311 % 1.0);
            let held = fbm(u, v, 6.0, 3, 3, 64) * share(3);
            let asked = fbm(u, v, 6.0, 8, 3, 64) * share(8);
            assert!((held - asked).abs() < 1e-9, "{held} against {asked}");
        }
    }
}
