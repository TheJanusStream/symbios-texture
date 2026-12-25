//! What a laid piece has besides its place in the bond: bricks, slabs, blocks,
//! boards, shingles.
//!
//! The generators that lay pieces drew every joint along a ruler and every
//! face in one flat colour, and a wall of them read as graph paper.  [`Pieces`]
//! is the two things they share against that: joints that sway a little
//! ([`Pieces::lay`]) and faces with shades of their own ([`Pieces::face`]).
//! Neither moves a joint's place nor the mean colour.

use crate::{
    lattice::{fbm, perlin},
    math::cell_hash,
};

/// How far a joint sways at most, as a share of the piece's shorter side.
const SWAY: f64 = 0.05;

/// ... and as a share of the joint: a hairline that swayed by more than its
/// own width would come out as dashes.
const SWAY_IN_JOINT: f64 = 0.55;

/// How much lighter or darker a face gets in places.
const SHADES: f64 = 0.13;

/// The pieces of one tile.
pub(crate) struct Pieces {
    /// Pieces across and down the tile.
    across: f64,
    down: f64,
    /// Sway in tile widths.
    sway: f64,
    /// Strength of the shades on a face.
    shades: f64,
    texels: usize,
    seed: u32,
}

impl Pieces {
    /// `across` by `down` pieces, `joint` of the tile's width apart, in a
    /// picture `texels` wide.  `rough` is how far from factory-made they are:
    /// at 0 joints are straight and faces flat, at 1 they are hand-made.
    pub fn new(
        (across, down): (f64, f64),
        joint: f64,
        rough: f64,
        texels: usize,
        seed: u32,
    ) -> Self {
        let (across, down) = (across.max(1.0), down.max(1.0));
        let rough = rough.clamp(0.0, 1.0);
        // A joint of a texel or two can only step from row to row, and in steps it
        // looks broken, not hand-laid: it stays straight.
        let drawable = (joint * texels as f64 - 1.5).clamp(0.0, 1.0);
        Self {
            across,
            down,
            sway: rough * drawable * (SWAY / across.max(down)).min(SWAY_IN_JOINT * joint.max(0.0)),
            shades: SHADES * rough,
            texels,
            seed: seed ^ 0x5EED,
        }
    }

    /// Where the point `(u, v)` of the wall lies on the same wall laid with a
    /// ruler.  Both stay in `[0, 1)`.
    pub fn lay(&self, u: f64, v: f64) -> (f64, f64) {
        if self.sway <= 0.0 {
            return (u, v);
        }
        // A slow part, a bend or two to a piece, and a quick one that nibbles
        // at its edges.
        let most = (self.texels as f64 / 3.0).max(1.0);
        let count = |pieces: f64, bends: f64| (pieces * bends).round().clamp(1.0, most) as i64;
        let sway = |key: u32| {
            perlin(
                u,
                v,
                count(self.across, 2.0),
                count(self.down, 2.0),
                self.seed ^ key,
            ) + 0.4
                * perlin(
                    u,
                    v,
                    count(self.across, 7.0),
                    count(self.down, 7.0),
                    self.seed ^ key ^ 0x10,
                )
        };
        let wrap = |t: f64| {
            let t = t - t.floor();
            if t >= 1.0 { 0.0 } else { t }
        };
        (wrap(u + self.sway * sway(1)), wrap(v + self.sway * sway(2)))
    }

    /// How light the face of piece `id` is at `(u, v)`, about one: clouds
    /// that end at its joints, because every piece came out of its own clay
    /// or its own trunk.  The two halves of a piece cut by the tile's edge
    /// have one `id`, so they agree.
    pub fn face(&self, u: f64, v: f64, id: (i64, i64)) -> f32 {
        if self.shades <= 0.0 {
            return 1.0;
        }
        let own = (cell_hash(id.0, id.1, self.seed) * f64::from(u32::MAX)) as u32;
        let cells = (self.across.max(self.down) * 1.5).max(2.0);
        let cloud = fbm(u, v, cells, 4, own, self.texels);
        (1.0 + self.shades * cloud.clamp(-1.5, 1.5)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ruler_at_no_roughness() {
        let pieces = Pieces::new((6.0, 3.0), 0.02, 0.0, 256, 4);
        assert_eq!(pieces.lay(0.3, 0.7), (0.3, 0.7));
        assert_eq!(pieces.face(0.3, 0.7, (1, 2)), 1.0);
    }

    /// No joint moves by more than a small part of the piece beside it, and
    /// the wall still closes on itself.
    #[test]
    fn joints_sway_a_little_and_wrap() {
        let pieces = Pieces::new((6.0, 3.0), 0.02, 1.0, 256, 4);
        let off = |a: f64, b: f64| (a - b + 0.5).rem_euclid(1.0) - 0.5;
        let mut most = 0.0f64;
        for k in 0..400 {
            let (u, v) = (k as f64 * 0.137 % 1.0, k as f64 * 0.311 % 1.0);
            let (a, b) = pieces.lay(u, v);
            assert!((0.0..1.0).contains(&a) && (0.0..1.0).contains(&b));
            most = most.max(off(a, u).abs()).max(off(b, v).abs());
            let (c, d) = pieces.lay(u + 1.0, v + 1.0);
            assert!(off(a, c).abs() < 1e-9 && off(b, d).abs() < 1e-9);
            let near = pieces.face(u, v, (2, 1)) - pieces.face(u + 1.0, v, (2, 1));
            assert!(near.abs() < 1e-5);
        }
        assert!(most > 0.01 / 6.0, "nothing sways: {most}");
        assert!(most < 0.08 / 6.0, "a joint moved {most}");
    }
}
