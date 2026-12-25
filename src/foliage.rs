//! A surface grown over with leaves: a clipped hedge, ivy on a wall, a
//! creeper, any of them in autumn.
//!
//! The leaves are scattered, not laid out on a grid.  A grid of cells with a
//! leaf in each, however far the leaf strays in its cell, comes back as rows
//! as soon as the picture is tiled.  Here every layer of leaves takes places
//! at random that keep a distance from each other, on a tile that wraps.
//!
//! V runs down the wall: hanging leaves point along it.

use crate::{
    drawing::{Drawing, Texel, between},
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{fbm, turned},
    math::{cell_hash, smoothstep},
    surface::generate_surface_weathered,
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`FoliageGenerator`].
///
/// The default is a clipped hedge; [`ivy`](Self::ivy),
/// [`creeper`](Self::creeper) and [`autumn`](Self::autumn) are others.
/// Fields left out of a saved config take the default's value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FoliageConfig {
    /// Other leaves of the same kind.
    pub seed: u32,
    /// How many leaves would lie end to end across one tile.
    pub leaves: f64,
    /// Width of a blade against its length: a box leaf 0.6, a willow's 0.25.
    pub leaf_width: f64,
    /// Blades to a leaf, spread like fingers: 1 a plain leaf, 5 wide ones an
    /// ivy's five points, 5 narrow ones a creeper's five leaflets.
    pub fingers: usize,
    /// Which way they point: 0 every way (a hedge), 1 all down (ivy).
    pub hang: f64,
    /// Share of the surface that is grown over.  The rest is bare in patches,
    /// in the deep colour.
    pub cover: f64,
    /// The dark between the leaves, linear RGB.
    pub color_deep: [f32; 3],
    /// A leaf in the light, linear RGB.
    pub color_leaf: [f32; 3],
    /// Young leaves, or turning ones, linear RGB.
    pub color_accent: [f32; 3],
    /// Share of the leaves that have the accent colour.
    pub accent: f64,
    /// Normal map strength.
    pub normal_strength: f32,
}

impl Default for FoliageConfig {
    fn default() -> Self {
        Self {
            seed: 3,
            leaves: 20.0,
            leaf_width: 0.62,
            fingers: 1,
            hang: 0.15,
            cover: 1.0,
            color_deep: [0.010, 0.022, 0.008],
            color_leaf: [0.060, 0.142, 0.031],
            color_accent: [0.145, 0.250, 0.054],
            accent: 0.16,
            normal_strength: 3.0,
        }
    }
}

impl FoliageConfig {
    /// Ivy on a wall: dark five-pointed leaves that hang.
    pub fn ivy() -> Self {
        Self {
            leaves: 12.0,
            leaf_width: 0.50,
            fingers: 5,
            hang: 0.8,
            color_leaf: [0.042, 0.115, 0.034],
            color_accent: [0.115, 0.220, 0.062],
            accent: 0.14,
            ..Self::default()
        }
    }

    /// Virginia creeper: five leaflets to a leaf.
    pub fn creeper() -> Self {
        Self {
            leaves: 10.0,
            leaf_width: 0.27,
            fingers: 5,
            hang: 0.7,
            color_leaf: [0.066, 0.146, 0.036],
            color_accent: [0.155, 0.235, 0.050],
            accent: 0.2,
            ..Self::default()
        }
    }

    /// The same growth in autumn: red and gold.
    #[must_use]
    pub fn autumn(self) -> Self {
        Self {
            color_deep: [0.030, 0.012, 0.006],
            color_leaf: [0.330, 0.050, 0.018],
            color_accent: [0.560, 0.270, 0.040],
            accent: 0.4,
            ..self
        }
    }
}

/// Procedural foliage texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`FoliageConfig`].
pub struct FoliageGenerator {
    config: FoliageConfig,
}

/// Layers of leaves, the deepest first.
const LAYERS: usize = 4;
/// How far above the last a layer lies.
const STEP: f64 = 0.13;
/// Least distance between two leaves of a layer, in leaves.
const APART: f64 = 0.62;
/// The outer fingers of a leaf point this part of a turn off its middle.
const SPREAD: f64 = 0.24;

/// One leaf, placed.
struct Leaf {
    /// The middle of a plain leaf, the stalk of a fingered one, in the tile.
    at: (f64, f64),
    /// Its length in tile widths.
    length: f64,
    /// Its direction, a unit vector.
    along: (f64, f64),
    /// How much higher it stands at its tip and at its right.
    tilt: (f64, f64),
    /// Height of its middle.
    height: f64,
    color: [f32; 3],
}

/// A blade of a leaf: its direction in the leaf's own frame, and its length.
struct Finger {
    along: (f64, f64),
    length: f64,
}

impl FoliageGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: FoliageConfig) -> Self {
        Self { config }
    }

    fn fingers(&self) -> Vec<Finger> {
        let n = self.config.fingers.clamp(1, 9);
        let middle = (n - 1) as f64 / 2.0;
        (0..n)
            .map(|k| {
                let off = if n == 1 {
                    0.0
                } else {
                    (k as f64 - middle) / middle
                };
                Finger {
                    along: {
                        let (s, c) = turned(off * SPREAD);
                        (c, s)
                    },
                    length: 1.0 - 0.36 * off.abs(),
                }
            })
            .collect()
    }

    /// The leaves of one layer, at random places that keep their distance.
    fn scatter(&self, layer: usize, length: f64) -> Vec<Leaf> {
        let c = &self.config;
        let seed = c.seed.wrapping_add(7919 * layer as u32);
        let depth = layer as f64 / (LAYERS - 1) as f64;
        let apart = APART * length;
        // A grid of boxes a distance wide: who is too near is next door.
        let n = ((1.0 / apart).floor() as i64).max(1);
        let mut boxes: Vec<Vec<(f64, f64)>> = vec![Vec::new(); (n * n) as usize];
        let near = |a: f64, b: f64| {
            let d = (a - b).abs();
            d.min(1.0 - d)
        };
        let mut places = Vec::new();
        // About ten throws to a place fill a layer as far as throwing can.
        for throw in 0..(7 * n * n) {
            let at = (cell_hash(throw, 1, seed), cell_hash(throw, 2, seed));
            let (bx, by) = ((at.0 * n as f64) as i64, (at.1 * n as f64) as i64);
            let taken = (-1..=1).any(|j| {
                (-1..=1).any(|i| {
                    let k = (by + j).rem_euclid(n) * n + (bx + i).rem_euclid(n);
                    boxes[k as usize]
                        .iter()
                        .any(|o| near(o.0, at.0).powi(2) + near(o.1, at.1).powi(2) < apart * apart)
                })
            });
            if !taken {
                boxes[(by * n + bx) as usize].push(at);
                places.push((throw, at));
            }
        }
        // Bare patches: the leaves where one slow noise is highest are left out,
        // the same noise for all layers, so that the wall shows.
        let cover = c.cover.clamp(0.0, 1.0);
        if cover < 1.0 {
            let patch = |at: (f64, f64)| {
                fbm(
                    at.0,
                    at.1,
                    (c.leaves * 0.25).max(2.0),
                    3,
                    c.seed ^ 0x77,
                    256,
                )
            };
            places.sort_by(|a, b| patch(a.1).total_cmp(&patch(b.1)));
            places.truncate((cover * places.len() as f64).round() as usize);
            places.sort_by_key(|p| p.0);
        }
        places
            .into_iter()
            .map(|(throw, at)| {
                let r = |k: i64| cell_hash(throw, k, seed);
                // A quarter of a turn from +U is +V, down.
                let free = 1.0 + (0.24 - 1.0) * c.hang.clamp(0.0, 1.0);
                let (s, co) = turned(0.25 + (r(3) - 0.5) * free);
                let tone = if r(4) < c.accent {
                    0.6 + 0.4 * r(5)
                } else {
                    0.22 * r(5)
                };
                let light = (0.80 + 0.36 * r(6)) * (0.80 + 0.20 * depth);
                Leaf {
                    at,
                    length: length * (0.80 + 0.40 * r(7)),
                    along: (co, s),
                    tilt: (0.20 * (r(8) - 0.4), 0.24 * (r(9) - 0.5)),
                    height: STEP * (layer as f64 + r(10)),
                    color: between(c.color_leaf, c.color_accent, tone).map(|k| k * light as f32),
                }
            })
            .collect()
    }

    fn draw(&self, width: u32, height: u32) -> Drawing {
        let c = &self.config;
        let (w, h) = (width as i64, height as i64);
        // A leaf under four texels long is only noise.
        let length = 1.0 / c.leaves.min(f64::from(width.min(height)) / 4.0).max(1.0);
        let fingers = self.fingers();
        let plain = fingers.len() == 1;
        let blade = c.leaf_width.clamp(0.05, 1.5) * 0.5;

        let bare = Texel {
            height: -0.18,
            color: c.color_deep,
            roughness: 0.95,
            occlusion: 0.7,
        };
        let mut texels = vec![bare; (w * h) as usize];
        // One leaf wholly over the other, as leaves lie: left to their heights
        // alone, two askew ones would run through each other.
        let mut leaves: Vec<Leaf> = (0..LAYERS)
            .flat_map(|layer| self.scatter(layer, length))
            .collect();
        leaves.sort_by(|a, b| a.height.total_cmp(&b.height));
        for leaf in &leaves {
            let (ax, ay) = leaf.along;
            // A texel, in leaves.
            let texel = 1.0 / (leaf.length * w.min(h) as f64);
            let reach = if plain { 0.56 } else { 1.06 } * leaf.length;
            let (x0, x1) = (
                ((leaf.at.0 - reach) * w as f64).floor() as i64,
                ((leaf.at.0 + reach) * w as f64).ceil() as i64,
            );
            let (y0, y1) = (
                ((leaf.at.1 - reach) * h as f64).floor() as i64,
                ((leaf.at.1 + reach) * h as f64).ceil() as i64,
            );
            for y in y0..=y1 {
                let dy = (y as f64 / h as f64 - leaf.at.1) / leaf.length;
                for x in x0..=x1 {
                    let dx = (x as f64 / w as f64 - leaf.at.0) / leaf.length;
                    if dx * dx + dy * dy > 1.13 {
                        continue;
                    }
                    // Along the leaf from its stalk, and across it.
                    let a = dx * ax + dy * ay + if plain { 0.5 } else { 0.0 };
                    let b = dy * ax - dx * ay;
                    let Some((inside, half, off)) = outline(&fingers, a, b, blade, plain) else {
                        continue;
                    };
                    // Soft by a texel, or the edges are stairs.
                    let over = (inside / texel + 0.5).clamp(0.0, 1.0);
                    if over <= 0.0 {
                        continue;
                    }
                    let edge = off / half.max(1e-3);
                    let rib = 1.0 - smoothstep(0.0, (0.05f64).max(1.1 * texel), off);
                    // Bent down at its sides, folded along its rib, askew as a whole.
                    let z = leaf.height + leaf.tilt.0 * (a - 0.5) + leaf.tilt.1 * b
                        - 0.05 * edge * edge
                        - 0.03 * rib;
                    let under = &mut texels[(y.rem_euclid(h) * w + x.rem_euclid(w)) as usize];
                    let shade = 1.0 + 0.30 * rib - 0.16 * edge * edge;
                    let mix = |from: f32, to: f64| from + (to as f32 - from) * over as f32;
                    *under = Texel {
                        height: mix(under.height, z.max(f64::from(under.height) + 0.01)),
                        color: between(under.color, leaf.color.map(|k| k * shade as f32), over),
                        roughness: mix(under.roughness, 0.52 + 0.12 * edge),
                        occlusion: mix(under.occlusion, 1.0),
                    };
                }
            }
        }
        let mut drawing = Drawing::from_texels(texels, width, height);
        drawing.sink(0.45 * length, 3.4, 0.22);
        drawing
    }

    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let mut drawing = self.draw(width, height);
        // Bare patches are meant to be seen.
        if self.config.cover >= 1.0 {
            drawing.even_out(0.10, 0.7);
        }
        generate_surface_weathered(
            width,
            height,
            self.config.normal_strength,
            ws,
            &drawing,
            &WeatheringConfig::default(),
        )
    }
}

/// Where the point `(a, b)` of a leaf lies: how far inside its outline (less
/// than nothing outside), how wide the blade is there, how far off its rib.
fn outline(fingers: &[Finger], a: f64, b: f64, blade: f64, plain: bool) -> Option<(f64, f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    for f in fingers {
        let along = (a * f.along.0 + b * f.along.1) / f.length;
        if !(0.0..=1.0).contains(&along) {
            continue;
        }
        let off = (b * f.along.0 - a * f.along.1).abs();
        // An oval for a plain leaf; a finger is widest near the stalk and
        // runs out to a point.
        let shape = if plain {
            2.6 * along.powf(0.62) * (1.0 - along).powf(0.80)
        } else {
            2.6 * along.sqrt() * (1.0 - along)
        };
        let half = blade * shape * f.length;
        let inside = half - off;
        if best.is_none_or(|b| inside > b.0) {
            best = Some((inside, half, off));
        }
    }
    best
}

impl TextureGenerator for FoliageGenerator {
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
