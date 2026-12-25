//! Fire and smoke **books**: one image that holds, cell after cell, the
//! consecutive moments of ONE flame or ONE puff of smoke.
//!
//! The card generators ([`crate::flame`], [`crate::puff`]) draw *variants* -
//! sixteen different drops - which a particle picks one of and keeps. A book
//! is the other thing: played in order it is a flame that burns.
//!
//! # The five books
//!
//! | Book | What it is | Moments |
//! | --- | --- | --- |
//! | [`FireBookKind::Calm`] | a candle's or a lamp's flame | 32, looping |
//! | [`FireBookKind::Tongues`] | licking tongues: a torch, a brazier, a camp fire | 32, looping |
//! | [`FireBookKind::Sheet`] | a wide roaring fire | 32, looping |
//! | [`FireBookKind::Jet`] | a flame under pressure | 32, looping |
//! | [`FireBookKind::Smoke`] | a rolling puff, from its birth to its end | 16, once |
//!
//! The calm flame is a formula whose waves run a whole number of times
//! through the loop. The burning three come from a small 2-D fluid, run past
//! its loop; the best seam is looked for and closed by a crossfade of the
//! *heat*, not of the colours. A puff is one billow let go in still air.
//!
//! # Heat, not colour
//!
//! A flame's texel is its **heat**, `0..1`, one channel. The colour comes from
//! a ramp ([`FlameColours`], [`FlameColours::paint`]), in a shader or on the
//! CPU, so an orange fire and a green one are the same book - and an image has
//! four channels, so up to four seeds of a book share one ([`FireBook::bake`]).
//! A puff's three channels are the light that reaches it from above, the light
//! that reaches it from below, and (in alpha) how dense it is.
//!
//! # Not in the registry
//!
//! A book is not a material: it has no normal map, its layout is fixed, and it
//! means nothing on a wall. It therefore has no row in
//! [`for_each_generator!`](crate::for_each_generator), whose every row becomes
//! a texture kind in the applications that mirror it onto a wire format.
//!
//! # The same bytes everywhere
//!
//! Only `+ - * /`, `sqrt` and `floor` on `f32`, and integer noise: a browser
//! bakes what a desktop does, to the byte.
//!
//! # Example
//!
//! ```rust
//! use symbios_texture::fire_book::{FireBook, FireBookKind};
//!
//! let book = FireBook {
//!     kind: FireBookKind::Calm,
//!     seeds: vec![1, 2, 3],
//!     detail: 0.5,
//! };
//! let atlas = book.bake().with_mips();
//! assert_eq!(atlas.frames(), 32);
//! // Channel 0 holds seed 1's flame, channel 1 seed 2's, channel 2 seed 3's.
//! assert_eq!(atlas.pixels.len(), atlas.byte_len());
//! ```

mod fluid;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::sprite::CellRng;
use fluid::{Fluid, bilinear, blur, noise3, smooth, step01};

/// Moments in a flame's loop.
const FLAME_FRAMES: usize = 32;
/// Moments in a puff's life.
const SMOKE_FRAMES: usize = 16;
/// How far [`FireBook::detail`] may go either way. The work grows with its
/// cube, so the top is what keeps a book from taking a minute.
const DETAIL: (f32, f32) = (0.25, 2.0);
/// Seeds one image can carry: a channel each.
pub const MAX_SEEDS: usize = 4;
/// The smallest side a cell may be averaged down to in the mip chain. Below
/// it a moment is a few dots, and the sampler begins to read its neighbours.
const MIN_MIP_CELL: u32 = 6;

/// Which of the five books.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FireBookKind {
    /// A candle's or a lamp's flame.
    Calm,
    /// Licking tongues that come and go.
    Tongues,
    /// A wide roaring fire.
    Sheet,
    /// A flame under pressure.
    Jet,
    /// A rolling puff of smoke, from its birth to its end.
    Smoke,
}

impl FireBookKind {
    /// Every kind, in the order of the module's table.
    pub const ALL: [Self; 5] = [
        Self::Calm,
        Self::Tongues,
        Self::Sheet,
        Self::Jet,
        Self::Smoke,
    ];

    /// `(columns, rows)` of cells in the image. Moments run left to right,
    /// then down.
    #[must_use]
    pub fn layout(self) -> (u32, u32) {
        match self {
            Self::Smoke => (4, 4),
            _ => (8, 4),
        }
    }

    /// Moments in the book.
    #[must_use]
    pub fn frames(self) -> u32 {
        let (cols, rows) = self.layout();
        cols * rows
    }

    /// Whether the last moment runs on into the first.
    #[must_use]
    pub fn loops(self) -> bool {
        self != Self::Smoke
    }

    /// A cell's size in texels at [`FireBook::detail`] 1.
    #[must_use]
    pub fn cell(self) -> (u32, u32) {
        match self {
            Self::Calm | Self::Tongues => (48, 112),
            Self::Sheet => (96, 128),
            Self::Jet => (32, 112),
            Self::Smoke => (128, 128),
        }
    }
}

/// A book to bake.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FireBook {
    /// Which one.
    pub kind: FireBookKind,
    /// One flame a seed, each in its own channel of the image: red, green,
    /// blue, alpha. One to [`MAX_SEEDS`]; more are left out, and none at all
    /// is read as seed 0. A smoke book needs its channels for the light and
    /// uses the first only.
    pub seeds: Vec<u32>,
    /// Texels a cell, against [`FireBookKind::cell`]: `1` is the usual book,
    /// `0.5` a quarter of the memory in an eighth of the time. Held to
    /// `0.25..=2`.
    pub detail: f32,
}

impl FireBook {
    /// A cell's size in texels: whole, and even so often that the mip chain
    /// halves it without mixing two moments.
    #[must_use]
    pub fn cell(&self) -> (u32, u32) {
        let detail = held(self.detail, DETAIL.0, DETAIL.1, 1.0);
        let (w, h) = self.kind.cell();
        let side = |n: u32| ((n as f32 * detail / 8.0 + 0.5).floor() as u32).max(1) * 8;
        (side(w), side(h))
    }

    /// Bake it: base level only, see [`BookAtlas::with_mips`].
    #[must_use]
    pub fn bake(&self) -> BookAtlas {
        let (cell_width, cell_height) = self.cell();
        let (w, h) = (cell_width as usize, cell_height as usize);
        let first = self.seeds.first().copied().unwrap_or(0);
        let planes: Vec<Moments> = if self.kind == FireBookKind::Smoke {
            let smoke = smoke(first, w);
            vec![smoke.above, smoke.below, Vec::new(), smoke.density]
        } else {
            let seeds = if self.seeds.is_empty() {
                &[0][..]
            } else {
                &self.seeds[..self.seeds.len().min(MAX_SEEDS)]
            };
            // Each seed is a flame of its own: natively they bake side by side.
            seeds
                .par_iter()
                .map(|&seed| match self.kind {
                    FireBookKind::Calm => calm(seed, w, h),
                    FireBookKind::Sheet => burning(&Burning::sheet(seed), w, h),
                    FireBookKind::Jet => burning(&Burning::jet(seed), w, h),
                    _ => burning(&Burning::tongues(seed), w, h),
                })
                .collect()
        };
        let (cols, rows) = self.kind.layout();
        let (width, height) = (cols * cell_width, rows * cell_height);
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        for (channel, moments) in planes.iter().enumerate() {
            for (i, moment) in moments.iter().enumerate() {
                let (ox, oy) = ((i % cols as usize) * w, (i / cols as usize) * h);
                for y in 0..h {
                    for x in 0..w {
                        let at = ((oy + y) * width as usize + ox + x) * 4 + channel;
                        pixels[at] = (moment[y * w + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        BookAtlas {
            kind: self.kind,
            cell_width,
            cell_height,
            pixels,
            mip_level_count: 1,
        }
    }
}

/// `v` held to `[lo, hi]`, or `or` where it is no number.
fn held(v: f32, lo: f32, hi: f32, or: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { or }
}

/// A baked book: RGBA8, **linear** (heat, light and density, not colours),
/// row-major, the top row first.
#[derive(Clone, Debug, PartialEq)]
pub struct BookAtlas {
    /// Which book it is, and so its layout.
    pub kind: FireBookKind,
    /// A cell's width in texels.
    pub cell_width: u32,
    /// A cell's height in texels.
    pub cell_height: u32,
    /// The base level, and after it the smaller ones [`with_mips`]
    /// appends.
    ///
    /// [`with_mips`]: BookAtlas::with_mips
    pub pixels: Vec<u8>,
    /// Levels in `pixels`, the base one included.
    pub mip_level_count: u32,
}

impl BookAtlas {
    /// The image's width in texels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.kind.layout().0 * self.cell_width
    }

    /// The image's height in texels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.kind.layout().1 * self.cell_height
    }

    /// Moments in the book.
    #[must_use]
    pub fn frames(&self) -> u32 {
        self.kind.frames()
    }

    /// The bytes [`Self::pixels`] holds for its levels.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        (0..self.mip_level_count)
            .map(|l| (self.width() >> l) as usize * (self.height() >> l) as usize * 4)
            .sum()
    }

    /// Append the smaller levels, each a plain average of the one above.
    ///
    /// The chain stops while a moment is still a picture and every cell still
    /// halves evenly, so no level ever mixes two moments: a full chain ends in
    /// one texel that is all of them. An uploader must therefore say how many
    /// levels there are ([`Self::mip_level_count`]) rather than assume it.
    ///
    /// Does nothing to a book that has them.
    #[must_use]
    pub fn with_mips(mut self) -> Self {
        if self.mip_level_count > 1 {
            return self;
        }
        let (mut w, mut h) = (self.width() as usize, self.height() as usize);
        let (mut cw, mut ch) = (self.cell_width, self.cell_height);
        let mut from = 0usize;
        while cw % 2 == 0 && ch % 2 == 0 && cw.min(ch) / 2 >= MIN_MIP_CELL {
            let (nw, nh) = (w / 2, h / 2);
            let start = self.pixels.len();
            self.pixels.reserve(nw * nh * 4);
            for y in 0..nh {
                for x in 0..nw {
                    for c in 0..4 {
                        let at = |dx: usize, dy: usize| {
                            u32::from(self.pixels[from + ((2 * y + dy) * w + 2 * x + dx) * 4 + c])
                        };
                        let sum = at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1);
                        self.pixels.push(((sum + 2) / 4) as u8);
                    }
                }
            }
            from = start;
            (w, h, cw, ch) = (nw, nh, cw / 2, ch / 2);
            self.mip_level_count += 1;
        }
        self
    }
}

/// One plane of a book: its moments in order, each `width * height` values in
/// `0..=1`, the top row first.
pub type Moments = Vec<Vec<f32>>;

// ---------------------------------------------------------------------------
// The burning books
// ---------------------------------------------------------------------------

/// What a burning flame is made of. The numbers are in **air units**: the
/// fire burns in a box of air [`air`](Self::air) units across and high, and
/// the cell is cut out of its middle, standing on its floor.
#[derive(Clone, Debug, PartialEq)]
pub struct Burning {
    /// Which flame.
    pub seed: u32,
    /// The box of air, in units: across, high.
    pub air: (f32, f32),
    /// What the cell shows of it: across (its middle), high (from the floor).
    pub cell: (f32, f32),
    /// Moments in the loop.
    pub frames: usize,
    /// How far the flame moves between two moments, in units of the flow.
    pub pace: f32,
    /// Half the fire bed's width, against the box's.
    pub bed: f32,
    /// How many separate tongues the bed breaks into.
    pub burners: usize,
    /// How strongly heat rises.
    pub lift: f32,
    /// Heat lost a step: how low it burns.
    pub cool: f32,
    /// Whirls given back to the flow.
    pub curl: f32,
    /// Sideways push of the air, varying.
    pub gust: f32,
    /// Speed out of the bed: a jet's.
    pub blow: f32,
    /// The draught the whole flame stands in. It draws tongues out long
    /// instead of letting them roll up into mushrooms.
    pub draught: f32,
    /// Air drawn in from the sides, which leans the tongues together.
    pub squeeze: f32,
    /// How much burning gas swells: a full body over the bed.
    pub swell: f32,
}

impl Burning {
    /// Licking tongues: [`FireBookKind::Tongues`].
    #[must_use]
    pub fn tongues(seed: u32) -> Self {
        Self {
            seed,
            air: (64.0, 128.0),
            cell: (48.0, 112.0),
            frames: FLAME_FRAMES,
            pace: 2.0,
            bed: 0.38,
            burners: 6,
            lift: 0.21,
            cool: 0.0145,
            curl: 0.08,
            gust: 0.10,
            blow: 0.5,
            draught: 1.45,
            squeeze: 0.22,
            swell: 0.036,
        }
    }

    /// A wide roaring fire: [`FireBookKind::Sheet`].
    #[must_use]
    pub fn sheet(seed: u32) -> Self {
        Self {
            air: (128.0, 128.0),
            cell: (96.0, 128.0),
            bed: 0.43,
            burners: 8,
            lift: 0.19,
            cool: 0.0225,
            curl: 0.075,
            gust: 0.11,
            draught: 1.5,
            squeeze: 0.18,
            swell: 0.045,
            ..Self::tongues(seed)
        }
    }

    /// A flame under pressure: [`FireBookKind::Jet`].
    #[must_use]
    pub fn jet(seed: u32) -> Self {
        Self {
            cell: (32.0, 112.0),
            bed: 0.16,
            burners: 1,
            lift: 0.08,
            cool: 0.021,
            curl: 0.06,
            gust: 0.18,
            blow: 3.0,
            draught: 1.2,
            squeeze: 0.05,
            swell: 0.015,
            ..Self::tongues(seed)
        }
    }

    /// The same flame with every number brought to where the simulation holds
    /// together and ends in good time. [`burning`] does this itself.
    #[must_use]
    pub fn clamped(&self) -> Self {
        let usual = Self::tongues(self.seed);
        let air = (
            held(self.air.0, 32.0, 160.0, usual.air.0),
            held(self.air.1, 32.0, 160.0, usual.air.1),
        );
        Self {
            seed: self.seed,
            air,
            cell: (
                held(self.cell.0, 16.0, air.0, air.0),
                held(self.cell.1, 16.0, air.1, air.1),
            ),
            frames: self.frames.clamp(4, 64),
            pace: held(self.pace, 0.25, 4.0, usual.pace),
            bed: held(self.bed, 0.05, 0.45, usual.bed),
            burners: self.burners.clamp(1, 12),
            lift: held(self.lift, 0.0, 1.0, usual.lift),
            cool: held(self.cool, 0.002, 0.2, usual.cool),
            curl: held(self.curl, 0.0, 0.5, usual.curl),
            gust: held(self.gust, 0.0, 0.5, usual.gust),
            blow: held(self.blow, 0.0, 5.0, usual.blow),
            draught: held(self.draught, 0.0, 3.0, usual.draught),
            squeeze: held(self.squeeze, 0.0, 1.0, usual.squeeze),
            swell: held(self.swell, 0.0, 0.1, usual.swell),
        }
    }

    /// How hard the bed burns at `x` across it (-1 to 1) and `y` up the box
    /// (0 to 1): a low mound of burners, each a tongue that comes, goes and
    /// wanders by itself, the middle ones the hottest.
    fn bed_at(&self, x: f32, y: f32, burners: &[Burner]) -> f32 {
        let mut hot = 0.0f32;
        for b in burners {
            let dx = (x - b.at) / b.wide;
            // Lower toward the mound's rim.
            let dy = (y - (0.050 - 0.020 * x * x)) / 0.040;
            let bump = 1.0 - dx * dx - dy * dy;
            if bump > 0.0 {
                hot = hot.max(step01(0.0, 0.55, bump) * b.on);
            }
        }
        hot
    }

    /// The bed's burners at `time`.
    fn burners_at(&self, time: f32) -> Vec<Burner> {
        let count = self.burners as f32;
        (0..self.burners)
            .map(|q| {
                let z = q as f32 * 13.7;
                let alone = self.burners == 1;
                let home = if alone {
                    0.0
                } else {
                    (q as f32 + 0.5) / count * 2.0 - 1.0
                };
                let (steady, moody) = if alone {
                    (1.0, 0.25)
                } else {
                    (0.72 - 0.22 * home * home, 0.75)
                };
                let wander = noise3(time * 0.040, z, 1.0, self.seed);
                let breath = noise3(time * 0.05, z, 2.0, self.seed);
                let mood = noise3(time * 0.075, z, 3.0, self.seed);
                Burner {
                    at: 0.88 * home + 0.30 / count * wander,
                    wide: (1.25 / count) * (1.0 + 0.35 * breath),
                    on: (steady + moody * mood).clamp(0.0, 1.0),
                }
            })
            .collect()
    }
}

/// One tongue's place on the bed: where, how wide, how hard it burns.
struct Burner {
    at: f32,
    wide: f32,
    on: f32,
}

/// Burn it, and return the heat of every moment of the loop, `width * height`
/// texels each.
///
/// The settings are [`Burning::clamped`] first, and the size is held so that a
/// unit of air is between a quarter of a texel and three.
#[must_use]
pub fn burning(flame: &Burning, width: usize, height: usize) -> Moments {
    let b = &flame.clamped();
    let width = width.clamp(8, (b.cell.0 * 3.0) as usize);
    let height = height.clamp(8, (b.cell.1 * 3.0) as usize);
    // Texels a unit of air, each way; they differ by the rounding only.
    let (tx, ty) = (width as f32 / b.cell.0, height as f32 / b.cell.1);
    let nx = ((b.air.0 * tx + 0.5) as usize).max(width).max(8);
    let ny = ((b.air.1 * ty + 0.5) as usize).max(height).max(8);
    // Flow is in texels a step: a finer grid takes more and smaller steps.
    let scale = nx as f32 / 64.0;
    let steps = (b.pace * scale).ceil().max(1.0) as usize;
    let dt = b.pace / steps as f32 * scale;

    let mut flow = Fluid::new(nx, ny);
    let mut heat = vec![0.0f32; nx * ny];
    // Moments to get going, moments to look for the seam in, and the length
    // of the crossfade that closes it.
    let warm = 48usize;
    let search = b.frames * 3 / 2;
    let fade = (b.frames / 4).max(1);
    let total = b.frames + search + fade;
    let mut shots: Moments = Vec::with_capacity(total);
    for shot in 0..warm + total {
        for s in 0..steps {
            let time = (shot * steps + s) as f32 / steps as f32;
            feed(b, &mut flow, &mut heat, nx, ny, time);
            push(b, &mut flow, &heat, nx, ny, time, dt);
            flow.confine(b.curl, dt);
            flow.project(14, true, Some((&heat, b.swell)));
            flow.advect_velocity(dt, 0.985, b.draught);
            flow.advect(&mut heat, dt, b.draught);
            cool(b, &mut flow, &mut heat, nx, ny, scale, dt);
        }
        if shot >= warm {
            shots.push(heat.clone());
        }
    }

    let first = best_seam(&shots, b.frames, search, fade);
    let left = (nx - width) / 2;
    (0..b.frames)
        .map(|i| {
            // A moment near the start continues the one that came after the
            // loop's last, and lets go of it over the crossfade.
            let own = if i < fade {
                smooth((i as f32 + 0.5) / fade as f32)
            } else {
                1.0
            };
            let mut out = vec![0.0f32; width * height];
            for j in 0..height {
                for x in 0..width {
                    let k = j * nx + left + x;
                    let mut h = shots[first + i][k];
                    if own < 1.0 {
                        h = shots[first + i + b.frames][k] * (1.0 - own) + h * own;
                    }
                    // Let go before the cell's walls, and at its foot: no
                    // hard line where the card stands in the coals.
                    let across = (x as f32 + 0.5) / width as f32;
                    let up = (j as f32 + 0.5) / height as f32;
                    h *= step01(0.0, 0.10, across.min(1.0 - across))
                        * step01(0.0, 0.14, 1.0 - up)
                        * step01(0.01, 0.10, up);
                    out[(height - 1 - j) * width + x] = h;
                }
            }
            // A flame is a body of gas: it shines by how deep it is, so its
            // rim is dimmer than its heart. The heat round about stands for
            // the depth.
            let deep = blur(&out, width, height, (3.0 * scale).max(1.0) as usize);
            for (h, d) in out.iter_mut().zip(&deep) {
                *h *= 0.30 + 0.80 * *d;
            }
            out
        })
        .collect()
}

/// Light the bed.
fn feed(b: &Burning, flow: &mut Fluid, heat: &mut [f32], nx: usize, ny: usize, time: f32) {
    let burners = b.burners_at(time);
    for j in 1..((ny as f32 * 0.16) as usize).max(2) {
        for i in 1..nx - 1 {
            let x = ((i as f32 + 0.5) / nx as f32 - 0.5) / b.bed;
            if x.abs() >= 1.3 {
                continue;
            }
            let y = (j as f32 + 0.5) / ny as f32;
            // Streaks that climb through the body.
            let streak = noise3(x * b.burners as f32 * 2.3 + 40.0, time * 0.22, 4.0, b.seed);
            let hot = b.bed_at(x, y, &burners) * (0.86 + 0.28 * streak);
            if hot > 0.0 {
                let k = j * nx + i;
                heat[k] += 0.5 * (hot.min(1.0) - heat[k]).max(0.0);
                flow.v[k] = flow.v[k].max(b.blow * hot);
            }
        }
    }
}

/// Lift, and gusts that climb with the flame.
fn push(b: &Burning, flow: &mut Fluid, heat: &[f32], nx: usize, ny: usize, time: f32, dt: f32) {
    for j in 1..ny - 1 {
        let up = j as f32 / ny as f32;
        for i in 1..nx - 1 {
            let k = j * nx + i;
            let x = i as f32 / nx as f32;
            let gust = noise3(x * 1.5, up * 3.0 - time * 0.055, time * 0.02, b.seed ^ 0xA1);
            flow.v[k] += dt * b.lift * heat[k];
            // Air drawn in from both sides leans the flame together.
            flow.u[k] +=
                dt * (b.gust * gust * (0.25 + heat[k]) - b.squeeze * (x - 0.5) * up.min(0.6));
        }
    }
}

/// Lose heat. Gas at a flame's edge mixes with air and goes out first, so
/// tongues end in points and a thin wisp does not live long.
fn cool(
    b: &Burning,
    flow: &mut Fluid,
    heat: &mut Vec<f32>,
    nx: usize,
    ny: usize,
    scale: f32,
    dt: f32,
) {
    let r = ((2.0 * scale) as usize).max(1);
    let out = &mut flow.scratch;
    for j in 0..ny {
        let up = j as f32 / ny as f32;
        let (below, above) = (j.saturating_sub(r) * nx, (j + r).min(ny - 1) * nx);
        for i in 0..nx {
            let k = j * nx + i;
            let h = heat[k];
            if h <= 0.0 {
                out[k] = 0.0;
                continue;
            }
            let (left, right) = (i.saturating_sub(r), (i + r).min(nx - 1));
            let near = 0.25
                * (heat[j * nx + left] + heat[j * nx + right] + heat[below + i] + heat[above + i]);
            out[k] = (h - dt / scale * b.cool * (0.45 + 1.5 * (1.0 - near) + 1.1 * up)).max(0.0);
        }
    }
    core::mem::swap(heat, out);
}

/// The best shot to begin at: where the picture a loop later looks most like
/// it, over the crossfade's length.
fn best_seam(shots: &[Vec<f32>], frames: usize, search: usize, fade: usize) -> usize {
    let mut best = (f32::MAX, 0usize);
    for a in 0..search {
        let mut apart = 0.0;
        for k in (0..fade).step_by(2) {
            let (p, q) = (&shots[a + k], &shots[a + k + frames]);
            for (x, y) in p.iter().zip(q).step_by(5) {
                apart += (x - y) * (x - y);
            }
        }
        if apart < best.0 {
            best = (apart, a);
        }
    }
    best.1
}

// ---------------------------------------------------------------------------
// The calm flame
// ---------------------------------------------------------------------------

/// `sin(2 pi t)`, near enough for a flame, in arithmetic every machine rounds
/// alike: a curve through its zeros and peaks.
fn wave(t: f32) -> f32 {
    let t = (t - t.floor()) * 2.0;
    let (sign, t) = if t >= 1.0 { (-1.0, t - 1.0) } else { (1.0, t) };
    let q = 4.0 * t * (1.0 - t);
    sign * q * (0.775 + 0.225 * q)
}

/// A candle's or a lamp's flame: the heat of 32 moments of `width * height`
/// texels, the wick at the cell's foot.
///
/// Every wave in it runs a whole number of times through the loop, so it
/// closes by itself.
#[must_use]
pub fn calm(seed: u32, width: usize, height: usize) -> Moments {
    let (width, height) = (width.clamp(8, 256), height.clamp(8, 256));
    let mut rng = CellRng::new(seed, 0);
    let phase: [f32; 5] = core::array::from_fn(|_| rng.range(0.0, 1.0) as f32);
    // Widths below are parts of the flame's height; this makes them parts of
    // the cell's width, in the shape `FireBookKind::cell` gives it.
    const SHAPE: f32 = 112.0 / 48.0;
    (0..FLAME_FRAMES)
        .map(|f| {
            let t = f as f32 / FLAME_FRAMES as f32;
            let tall =
                0.84 * (1.0 + 0.09 * wave(2.0 * t + phase[0]) + 0.045 * wave(5.0 * t + phase[1]));
            let mut out = vec![0.0f32; width * height];
            for y in 0..height {
                let up = 1.0 - (y as f32 + 0.5) / height as f32;
                // 0 at the wick, 1 at the tip.
                let s = (up - 0.04) / tall;
                if !(0.0..1.0).contains(&s) {
                    continue;
                }
                let sway = s
                    * s
                    * (0.133 * wave(t + phase[2] - 0.35 * s)
                        + 0.067 * wave(3.0 * t + phase[3] - 0.9 * s));
                // A drop: full a third of the way up, drawn out to its tip.
                let belly = 0.191
                    * (s / 0.30).min(1.0).sqrt()
                    * (1.0 - s)
                    * (1.0 + 0.55 * s)
                    * (1.0 + 0.16 * s * wave(3.0 * t + phase[4] - 1.3 * s));
                for x in 0..width {
                    let off = (x as f32 + 0.5) / width as f32 - 0.5 - sway;
                    let edge = 1.0 - off.abs() / (belly * SHAPE).max(1e-3);
                    if edge <= 0.0 {
                        continue;
                    }
                    // Clear and dark round the wick, brightest in the belly.
                    let foot = step01(0.0, 0.26, s + 0.10 * (1.0 - edge));
                    let body = step01(0.0, 0.55, edge);
                    out[y * width + x] =
                        (body * (0.22 + 0.78 * foot) * (1.0 - 0.25 * s)).clamp(0.0, 1.0);
                }
            }
            out
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Smoke
// ---------------------------------------------------------------------------

/// One puff of smoke through its life: three planes of the same moments.
#[derive(Clone, Debug, PartialEq)]
pub struct Smoke {
    /// How dense it is.
    pub density: Moments,
    /// How much of the light from above gets there: the sky's.
    pub above: Moments,
    /// How much of the light from below gets there: the fire's.
    pub below: Moments,
}

/// One puff of smoke, `size * size` texels, 16 moments from its birth to its
/// end. It does not loop: a puff is played once, along the particle's life.
#[must_use]
pub fn smoke(seed: u32, size: usize) -> Smoke {
    let n = size.clamp(16, 256);
    let mut flow = Fluid::new(n, n);
    let mut density = vec![0.0f32; n * n];
    let mut warmth = vec![0.0f32; n * n];
    let scale = n as f32 / 64.0;
    let middle = n as f32 * 0.5;
    for j in 0..n {
        for i in 0..n {
            let x = (i as f32 - middle) / n as f32;
            let y = (j as f32 - middle * 0.86) / n as f32;
            let r = (x * x + y * y).sqrt();
            let lumps = 0.075 * noise3(x * 7.0 + 7.0, y * 7.0 + 7.0, 0.5, seed)
                + 0.03 * noise3(x * 20.0 + 7.0, y * 20.0 + 7.0, 1.5, seed ^ 3);
            let body = 1.0 - step01(0.17, 0.30, r + lumps);
            let k = j * n + i;
            density[k] = body;
            warmth[k] = body * (0.75 + 0.5 * noise3(x * 12.0 + 40.0, y * 12.0, 2.5, seed ^ 9));
        }
    }
    let steps = (2.0 * scale).ceil() as usize;
    let dt = 2.0 * scale / steps as f32;
    let mut out = Smoke {
        density: Vec::new(),
        above: Vec::new(),
        below: Vec::new(),
    };
    for shot in 0..SMOKE_FRAMES {
        let age = shot as f32 / (SMOKE_FRAMES - 1) as f32;
        out.density.push(cell_of(&density, n, true));
        out.above
            .push(cell_of(&light_through(&density, n, scale, true), n, false));
        out.below
            .push(cell_of(&light_through(&density, n, scale, false), n, false));
        for _ in 0..steps {
            let (mut mass, mut climb, mut height) = (1e-6, 0.0, 0.0);
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    let k = j * n + i;
                    let (x, y) = (i as f32 / n as f32, j as f32 / n as f32);
                    let stir = |off: f32, seed: u32| {
                        noise3(x * 6.0 + off, y * 5.0, shot as f32 * 0.12, seed)
                    };
                    flow.u[k] += dt * 0.075 * density[k] * stir(0.0, seed ^ 21);
                    flow.v[k] +=
                        dt * (0.060 * warmth[k] + 0.075 * density[k] * stir(50.0, seed ^ 22));
                    mass += density[k];
                    climb += density[k] * flow.v[k];
                    height += density[k] * j as f32;
                }
            }
            // The cell rides with the puff: its mean climb is taken back out.
            let ride = climb / mass + 0.05 * (height / mass - middle);
            flow.confine(0.18, dt);
            flow.project(14, false, None);
            flow.advect_velocity(dt, 0.99, 0.0);
            flow.advect(&mut density, dt, 0.0);
            flow.advect(&mut warmth, dt, 0.0);
            for f in [&mut density, &mut warmth, &mut flow.u, &mut flow.v] {
                *f = shifted(f, n, dt * ride);
            }
            let thin = 1.0 - dt / scale * (0.004 + 0.012 * age);
            for (d, w) in density.iter_mut().zip(warmth.iter_mut()) {
                *d *= thin;
                *w *= 1.0 - dt / scale * 0.012;
            }
        }
    }
    out
}

/// `f` read `by` texels higher.
fn shifted(f: &[f32], n: usize, by: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n];
    for j in 0..n {
        let y = j as f32 + by;
        if y > n as f32 - 1.0 {
            continue;
        }
        for i in 0..n {
            out[j * n + i] = bilinear(f, n, n, i as f32, y);
        }
    }
    out
}

/// A plane of the flow as a cell: top row first and, for the density, faded
/// out before the cell's walls.
fn cell_of(f: &[f32], n: usize, fade: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            let wall = i.min(n - 1 - i).min(j.min(n - 1 - j)) as f32 + 0.5;
            let keep = if fade {
                step01(0.0, 0.12, wall / n as f32)
            } else {
                1.0
            };
            out[(n - 1 - j) * n + i] = f[j * n + i] * keep;
        }
    }
    out
}

/// How much light gets to each texel of the puff, marching in from the top or
/// from the foot. It spreads sideways as it goes, so no column casts a stripe.
fn light_through(density: &[f32], n: usize, scale: f32, from_above: bool) -> Vec<f32> {
    let thick = 0.16 / scale;
    let mut out = vec![0.0f32; n * n];
    let mut light = vec![1.0f32; n];
    let mut next = vec![1.0f32; n];
    for r in 0..n {
        let j = if from_above { n - 1 - r } else { r };
        for i in 0..n {
            let sides = light[i.saturating_sub(1)] + light[(i + 1).min(n - 1)];
            next[i] = 0.5 * light[i] + 0.25 * sides;
            out[j * n + i] = next[i];
            next[i] /= 1.0 + thick * density[j * n + i];
        }
        core::mem::swap(&mut light, &mut next);
    }
    out
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

/// A flame's colours, linear RGB, from its cool rim to its hot heart.
///
/// Rims are deep and hearts pale because hotter gas shines whiter; keep that
/// order whatever the hue, or the flame reads as inside out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlameColours {
    /// Where the flame thins into air.
    pub rim: [f32; 3],
    /// Its body.
    pub body: [f32; 3],
    /// Its brightest place.
    pub heart: [f32; 3],
    /// How much of what stands behind it a full flame hides, `0..=1`. At 0 it
    /// only adds light, and is lost before a bright wall.
    pub cover: f32,
}

impl FlameColours {
    /// Burning wood.
    pub const FIRE: Self = Self {
        rim: [0.85, 0.12, 0.006],
        body: [1.0, 0.30, 0.025],
        heart: [1.0, 0.72, 0.24],
        cover: 1.0,
    };

    /// A heat's colour as **premultiplied** linear light, and its cover.
    ///
    /// This is the reference for a shader's own ramp.
    #[must_use]
    pub fn paint(&self, heat: f32) -> [f32; 4] {
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            core::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
        };
        let hue = if heat < 0.45 {
            mix(self.rim, self.body, step01(0.08, 0.45, heat))
        } else {
            mix(self.body, self.heart, step01(0.45, 0.85, heat))
        };
        let shine = step01(0.02, 0.26, heat);
        [
            hue[0] * shine,
            hue[1] * shine,
            hue[2] * shine,
            shine * self.cover,
        ]
    }
}

#[cfg(test)]
mod tests;
