//! Sheet metal in panels: enamelled sheets, a ship's hull, a freight
//! container, a wall of machines.  Any of them can have a band of hazard
//! stripes along its foot.
//!
//! What the four share is one sheet beside the next with a seam between, so
//! they are one generator with a [`PanelStyle`].  They differ in how the
//! sheets are cut and in what is on them.
//!
//! V runs down the wall: the stripes lie along the lower edge of the tile, and
//! a container's ribs stand upright.

use crate::{
    drawing::between,
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{fbm, perlin},
    math::{cell_hash, smoothstep},
    surface::{SurfaceCell, SurfaceOptions, SurfaceSample, generate_surface_with},
    weathering::{Corrosion, CreviceDirt, EdgeWear, WeatheringConfig},
};

/// How the sheets of a [`PanelGenerator`] are cut, and what is on them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PanelStyle {
    /// Even sheets with rounded, turned-in edges and a screw in each corner:
    /// a diner, a filling station, a kitchen.
    Enamel,
    /// Plates of many sizes, flush, with lines of rivets: a ship, on water or
    /// off.
    #[default]
    Hull,
    /// Upright ribs between two rails: a freight container, a site fence.
    Container,
    /// Small plates with vents, covers and lamps: a machine room.
    Tech,
}

/// Configures the appearance of a [`PanelGenerator`].
///
/// The default is a hull; [`enamel`](Self::enamel),
/// [`container`](Self::container) and [`tech`](Self::tech) are the other
/// styles with settings that suit them.  Fields left out of a saved config
/// take the default's value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PanelConfig {
    /// Other plates of the same kind.
    pub seed: u32,
    /// What it is a wall of.
    pub style: PanelStyle,
    /// Sheets across one tile.  A hull's and a machine's are cut up further.
    pub across: usize,
    /// Sheets down one tile.
    pub down: usize,
    /// Width of the seam between two sheets, as a share of the tile.
    pub seam: f64,
    /// Ribs across one tile, on a container.
    pub ribs: usize,
    /// Screws or rivets hold the sheets.
    pub rivets: bool,
    /// Share of the sheets that have the second colour.
    pub second: f64,
    /// Share of a machine wall's covers that are lamps, with a glow map.
    pub lamps: f64,
    /// Height of the band of hazard stripes along the foot of the tile, as a
    /// share of it.  0 is none, 1 stripes all over.
    pub hazard: f64,
    /// Pairs of stripes across one tile.
    pub stripes: usize,
    /// The sheets, linear RGB.
    pub color_panel: [f32; 3],
    /// Some of the sheets, linear RGB.
    pub color_second: [f32; 3],
    /// Between the sheets, linear RGB.
    pub color_seam: [f32; 3],
    /// Lamps, linear RGB.
    pub color_lamp: [f32; 3],
    /// The light one of the stripes, linear RGB.
    pub color_stripe: [f32; 3],
    /// The dark one, linear RGB.
    pub color_stripe_dark: [f32; 3],
    /// Roughness of the paint.
    pub roughness: f32,
    /// How metallic the sheets are; paint is not.
    pub metallic: f32,
    /// Optional ageing pass: wear, rust, grime, streaks.
    pub weathering: WeatheringConfig,
    /// Normal map strength.
    pub normal_strength: f32,
}

impl Default for PanelConfig {
    fn default() -> Self {
        Self {
            seed: 11,
            style: PanelStyle::Hull,
            across: 2,
            down: 3,
            seam: 0.008,
            ribs: 12,
            rivets: true,
            second: 0.18,
            lamps: 0.0,
            hazard: 0.0,
            stripes: 6,
            color_panel: [0.34, 0.36, 0.38],
            color_second: [0.24, 0.26, 0.29],
            color_seam: [0.045, 0.048, 0.052],
            color_lamp: [0.20, 0.80, 1.0],
            color_stripe: [0.72, 0.46, 0.03],
            color_stripe_dark: [0.022, 0.022, 0.024],
            roughness: 0.48,
            metallic: 0.35,
            weathering: WeatheringConfig {
                crevice_dirt: CreviceDirt {
                    amount: 0.35,
                    ..CreviceDirt::default()
                },
                ..WeatheringConfig::default()
            },
            normal_strength: 2.4,
        }
    }
}

impl PanelConfig {
    /// Glossy enamelled sheets, screwed on.
    pub fn enamel() -> Self {
        Self {
            style: PanelStyle::Enamel,
            across: 3,
            down: 3,
            seam: 0.012,
            second: 0.0,
            color_panel: [0.62, 0.60, 0.54],
            color_second: [0.45, 0.06, 0.045],
            roughness: 0.22,
            metallic: 0.0,
            weathering: WeatheringConfig::default(),
            ..Self::default()
        }
    }

    /// A freight container, a little worn.
    pub fn container() -> Self {
        Self {
            style: PanelStyle::Container,
            across: 1,
            down: 1,
            seam: 0.05,
            second: 0.0,
            rivets: false,
            color_panel: [0.30, 0.070, 0.035],
            color_seam: [0.17, 0.040, 0.022],
            roughness: 0.60,
            metallic: 0.05,
            weathering: WeatheringConfig {
                edge_wear: EdgeWear {
                    amount: 0.35,
                    ..EdgeWear::default()
                },
                corrosion: Corrosion {
                    amount: 0.35,
                    coverage: 0.08,
                    color: [0.13, 0.045, 0.018],
                    ..Corrosion::default()
                },
                ..WeatheringConfig::default()
            },
            ..Self::default()
        }
    }

    /// A wall of machines with a few lamps on.
    pub fn tech() -> Self {
        Self {
            style: PanelStyle::Tech,
            across: 3,
            down: 3,
            seam: 0.007,
            second: 0.3,
            lamps: 0.3,
            color_panel: [0.13, 0.14, 0.155],
            color_second: [0.075, 0.082, 0.095],
            color_seam: [0.012, 0.013, 0.015],
            ..Self::default()
        }
    }

    /// The same with hazard stripes along the foot of the tile.
    #[must_use]
    pub fn with_hazard(self, height: f64) -> Self {
        Self {
            hazard: height,
            ..self
        }
    }
}

/// Procedural sheet-metal texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`PanelConfig`].  A machine
/// wall with lamps has an emissive channel.
pub struct PanelGenerator {
    config: PanelConfig,
}

impl PanelGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: PanelConfig) -> Self {
        Self { config }
    }
}

/// One sheet: where the point lies on it, and how large it is, in tiles.
#[derive(Clone, Copy)]
struct Sheet {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    id: (i64, i64),
}

impl Sheet {
    /// How far inside its edge the point lies, with corners of `round`.
    fn inside(&self, round: f64) -> f64 {
        let round = round.min(0.5 * self.w.min(self.h));
        let dx = (self.x - 0.5 * self.w).abs() - 0.5 * self.w + round;
        let dy = (self.y - 0.5 * self.h).abs() - 0.5 * self.h + round;
        round - (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() - dx.max(dy).min(0.0)
    }

    /// The sheet with a margin cut off all round.
    fn within(self, margin: f64) -> Self {
        Self {
            x: self.x - margin,
            y: self.y - margin,
            w: self.w - 2.0 * margin,
            h: self.h - 2.0 * margin,
            id: self.id,
        }
    }
}

struct PanelCell<'a> {
    config: &'a PanelConfig,
    size: usize,
}

/// What a sheet is before paint: height above the seams, how light, how rough
/// against the paint, and whether it is a lamp.
struct Face {
    height: f64,
    light: f64,
    rough: f32,
    open: f32,
    lamp: f32,
}

impl PanelCell<'_> {
    fn hash(&self, id: (i64, i64), k: u32) -> f64 {
        cell_hash(id.0, id.1, self.config.seed.wrapping_add(k))
    }

    /// The sheet at a point of the tile.
    fn sheet(&self, u: f64, v: f64) -> Sheet {
        let c = self.config;
        let (nx, ny) = (c.across.max(1) as i64, c.down.max(1) as i64);
        let (w, h) = (1.0 / nx as f64, 1.0 / ny as f64);
        let column = ((u * nx as f64).floor() as i64).rem_euclid(nx);
        let cuts = match c.style {
            PanelStyle::Enamel | PanelStyle::Container => 0,
            PanelStyle::Hull => 2,
            PanelStyle::Tech => 3,
        };
        // Cut plates do not line up from one strake to the next.
        let push = if cuts > 0 {
            self.hash((column, -1), 1)
        } else {
            0.0
        };
        let down = (v + push * h).rem_euclid(1.0) * ny as f64;
        let mut s = Sheet {
            x: u - column as f64 * w,
            y: (down - down.floor()) * h,
            w,
            h,
            id: (column, down.floor() as i64),
        };
        for cut in 0..cuts {
            // Cut in two across the longer side, or left whole.
            let whole = cut > 0 && self.hash(s.id, 10 + cut) > 0.80;
            if whole {
                break;
            }
            let at = [0.34, 0.5, 0.5, 0.66][(self.hash(s.id, 20 + cut) * 4.0) as usize & 3];
            // An id for each half that no other sheet has.
            let half = |second: bool| (s.id.0 * 2 + i64::from(second) + 31, s.id.1 * 5 + 7);
            if s.w * (0.8 + 0.4 * self.hash(s.id, 30 + cut)) > s.h {
                let second = s.x >= at * s.w;
                let id = half(second);
                if second {
                    s.x -= at * s.w;
                    s.w *= 1.0 - at;
                } else {
                    s.w *= at;
                }
                s.id = id;
            } else {
                let second = s.y >= at * s.h;
                let id = half(second);
                if second {
                    s.y -= at * s.h;
                    s.h *= 1.0 - at;
                } else {
                    s.h *= at;
                }
                s.id = id;
            }
        }
        s
    }

    /// How much of a round head of radius `r` a point `(dx, dy)` off its
    /// middle is under: 1 at the top.
    fn head(&self, dx: f64, dy: f64, r: f64) -> f64 {
        let r = r.max(1.2 / self.size as f64);
        (1.0 - (dx * dx + dy * dy) / (r * r)).max(0.0)
    }

    /// Rivets in a line along the edges of a sheet.
    fn rivets(&self, s: &Sheet, inset: f64, step: f64, r: f64) -> f64 {
        if s.w < 5.0 * inset || s.h < 5.0 * inset {
            return 0.0;
        }
        // Evenly from corner to corner, so both ends have one.
        let along = |t: f64, length: f64| {
            let run = length - 2.0 * inset;
            let n = (run / step).round().max(1.0);
            let k = ((t - inset) / run * n).round().clamp(0.0, n);
            t - inset - k * run / n
        };
        let nearest = |t: f64, length: f64| {
            if t < 0.5 * length {
                t - inset
            } else {
                t - length + inset
            }
        };
        self.head(along(s.x, s.w), nearest(s.y, s.h), r)
            .max(self.head(nearest(s.x, s.w), along(s.y, s.h), r))
    }

    fn enamel(&self, s: &Sheet) -> Face {
        let c = self.config;
        let round = 0.10 * s.w.min(s.h);
        let d = s.inside(round) - 0.5 * c.seam;
        // The edge is turned in: a long soft shoulder.
        let shoulder = smoothstep(0.0, 0.09 * s.w.min(s.h), d);
        let mut face = Face {
            height: 0.30 * shoulder,
            light: 1.0,
            rough: 1.0,
            open: 1.0,
            lamp: 0.0,
        };
        if c.rivets {
            let inset = 0.13 * s.w.min(s.h);
            let near = |t: f64, l: f64| {
                if t < 0.5 * l {
                    t - inset
                } else {
                    t - l + inset
                }
            };
            let (dx, dy) = (near(s.x, s.w), near(s.y, s.h));
            let r = 0.034 * s.w.min(s.h);
            let head = self.head(dx, dy, r);
            if head > 0.0 {
                face.height += 0.05 * head.sqrt();
                face.light = 0.45 + 0.4 * head;
                face.rough = 1.5;
            } else if self.head(dx, dy, 1.7 * r) > 0.0 {
                // It is drawn down a little about the screw.
                face.light = 0.84;
            }
        }
        face
    }

    fn hull(&self, s: &Sheet) -> Face {
        let c = self.config;
        let d = s.inside(0.02) - 0.5 * c.seam;
        let small = s.w.min(s.h);
        let mut face = Face {
            // Not all plates lie equally deep.
            height: (0.10 + 0.05 * self.hash(s.id, 40)) * smoothstep(0.0, 0.006, d),
            light: 0.90 + 0.20 * self.hash(s.id, 41),
            rough: 0.9 + 0.25 * self.hash(s.id, 42) as f32,
            open: 1.0,
            lamp: 0.0,
        };
        if c.rivets && self.hash(s.id, 43) < 0.75 {
            let head = self.rivets(s, 0.018 + 0.5 * c.seam, 0.034, 0.0042);
            face.height += 0.035 * head.sqrt();
            face.light *= 1.0 + 0.16 * head;
        }
        // Here and there a hatch let into the plate.
        if self.hash(s.id, 44) < 0.30 && small > 0.14 {
            let hatch = s.within(0.26 * small).inside(0.03);
            let line = 1.0 - smoothstep(0.0, 0.004_f64.max(1.2 / self.size as f64), hatch.abs());
            face.height -= 0.07 * line;
            face.light *= 1.0 - 0.45 * line;
            if hatch > 0.0 {
                face.light *= 0.95;
            }
        }
        face
    }

    fn container(&self, s: &Sheet, u: f64) -> Face {
        let c = self.config;
        // Rails along the top and the foot; posts only where there are more
        // sheets than one side by side.
        let rail = (0.5 * c.seam).max(1.0 / self.size as f64);
        let mut to_frame = (s.y - rail).min(s.h - rail - s.y);
        if c.across > 1 {
            to_frame = to_frame.min((s.x - rail).min(s.w - rail - s.x));
        }
        if to_frame < 0.0 {
            return Face {
                height: 0.34,
                light: 1.0,
                rough: 1.0,
                open: 1.0,
                lamp: 0.0,
            };
        }
        // A rib: flat out, a slope, flat in, a slope.
        let t = (u * c.ribs.max(1) as f64).fract();
        let fold = (t - 0.5).abs() * 2.0;
        let out = smoothstep(0.36, 0.60, fold);
        let near = 1.0 - smoothstep(0.0, 0.025, to_frame);
        Face {
            height: 0.24 * out,
            light: 0.88 + 0.12 * out - 0.15 * near,
            rough: 1.0,
            open: (0.72 + 0.28 * out - 0.2 * near) as f32,
            lamp: 0.0,
        }
    }

    fn tech(&self, s: &Sheet) -> Face {
        let c = self.config;
        let texel = 1.0 / self.size as f64;
        let d = s.inside(0.006) - 0.5 * c.seam;
        let small = s.w.min(s.h);
        let mut face = Face {
            height: (0.10 + 0.10 * self.hash(s.id, 40)) * smoothstep(0.0, 0.006, d),
            light: 0.82 + 0.36 * self.hash(s.id, 41),
            rough: 0.85 + 0.35 * self.hash(s.id, 42) as f32,
            open: 1.0,
            lamp: 0.0,
        };
        let inner = s.within(0.18 * small + 0.5 * c.seam);
        let deep = inner.inside(0.004);
        let kind = self.hash(s.id, 43);
        let lamps = c.lamps.clamp(0.0, 1.0);
        if small < 10.0 * texel {
            return face;
        }
        if kind < lamps {
            // A strip of light along the longer side, in a dark bed.
            let (across, along, length) = if s.w > s.h {
                (s.y - 0.5 * s.h, s.x - 0.5 * s.w, s.w)
            } else {
                (s.x - 0.5 * s.w, s.y - 0.5 * s.h, s.h)
            };
            let wide = (0.10 * small).max(1.5 * texel);
            let off = across.abs().max(along.abs() - 0.30 * length);
            let bed = 1.0 - smoothstep(wide, wide + 2.0 * texel, off);
            let on = 1.0 - smoothstep(0.55 * wide, 0.55 * wide + 1.5 * texel, off);
            face.height -= 0.08 * bed;
            face.light *= 1.0 - 0.8 * bed;
            // Some of them are out.
            face.lamp = (on * (0.35 + 0.65 * smoothstep(0.15, 0.6, self.hash(s.id, 44)))) as f32;
        } else if deep > 0.0 {
            let rest = (kind - lamps) / (1.0 - lamps).max(1e-6);
            if rest < 0.34 {
                // A vent: slots across.
                let n = (inner.h / (0.022_f64).max(5.0 * texel)).round().max(1.0);
                let t = (inner.y / inner.h * n).fract();
                let slot = smoothstep(0.35, 0.5, t) * (1.0 - smoothstep(0.85, 1.0, t));
                face.height -= 0.12 * slot;
                face.light *= 1.0 - 0.62 * slot;
                face.open = (1.0 - 0.5 * slot) as f32;
            } else if rest < 0.62 {
                // A cover, a step higher, with its screws.
                face.height += 0.08 * smoothstep(0.0, 0.005, deep);
                face.light *= 1.08;
                let head = self.rivets(&inner, 0.014, 1.0, 0.0045);
                face.light *= 1.0 - 0.35 * head;
            } else if rest < 0.76 {
                // A run of pipes.
                let n = (inner.w / (0.030_f64).max(6.0 * texel)).round().max(1.0);
                let t = (inner.x / inner.w * n).fract() * 2.0 - 1.0;
                let pipe = (1.0 - t * t).sqrt();
                face.height += 0.12 * (pipe - 0.5);
                face.light *= 0.70 + 0.40 * pipe;
            }
        }
        face
    }
}

impl SurfaceCell for PanelCell<'_> {
    fn sample(&self, _x: u32, _y: u32, u: f64, v: f64) -> SurfaceSample {
        let c = self.config;
        let texel = 1.0 / self.size as f64;
        let s = self.sheet(u, v);
        let face = match c.style {
            PanelStyle::Enamel => self.enamel(&s),
            PanelStyle::Hull => self.hull(&s),
            PanelStyle::Container => self.container(&s, u),
            PanelStyle::Tech => self.tech(&s),
        };
        let own = if self.hash(s.id, 50) < c.second {
            c.color_second
        } else {
            c.color_panel
        };
        let cloud = fbm(u, v, 4.0, 5, c.seed ^ 0x91, self.size);
        let mut color = own;
        let mut rough = f64::from(c.roughness * face.rough) + 0.05 * cloud;
        let mut metal = c.metallic;

        // The band of stripes, painted over the sheets.  At 45 degrees they go on
        // round the tile whichever edge they cross.
        let hazard = c.hazard.clamp(0.0, 1.0);
        if v >= 1.0 - hazard && hazard > 0.0 {
            let n = c.stripes.max(1) as f64;
            let t = ((u + v) * n).fract();
            let soft = (0.8 * n * texel).min(0.2);
            let light = smoothstep(0.0, soft, t) * (1.0 - smoothstep(0.5, 0.5 + soft, t));
            let paint = between(c.color_stripe_dark, c.color_stripe, light);
            // Scuffed where it is knocked against.
            let scuff = fbm(u, v, 14.0, 4, c.seed ^ 0x92, self.size)
                + 0.5 * perlin(u, v, 9, 60, c.seed ^ 0x93);
            let worn = smoothstep(0.62, 0.80, scuff);
            color = between(paint, own, worn);
            metal *= worn as f32;
        }

        // The seam, on all but a container, whose frame has the seam's colour.
        let seam = match c.style {
            PanelStyle::Container => f64::from(face.height > 0.30),
            PanelStyle::Enamel => {
                1.0 - smoothstep(-texel, texel, s.inside(0.10 * s.w.min(s.h)) - 0.5 * c.seam)
            }
            _ => {
                1.0 - smoothstep(
                    -texel,
                    texel,
                    s.inside(0.01) - (0.5 * c.seam).max(0.6 * texel),
                )
            }
        };
        let light = face.light * (1.0 + 0.05 * cloud);
        let mut color = color.map(|k| (f64::from(k) * light) as f32);
        color = between(color, c.color_seam, seam).map(|k| k.clamp(0.0, 1.0));
        if c.style != PanelStyle::Container {
            rough += 0.3 * seam;
            metal *= 1.0 - seam as f32;
        }

        SurfaceSample {
            height: face.height + 0.006 * cloud,
            color: between(color, c.color_lamp, 0.6 * f64::from(face.lamp)),
            roughness: rough.clamp(0.04, 1.0) as f32,
            metallic: metal.clamp(0.0, 1.0),
            occlusion: face.open * (1.0 - 0.4 * seam as f32),
            emissive: c.color_lamp.map(|k| k * face.lamp),
            alpha: 1.0,
        }
    }
}

impl PanelGenerator {
    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let c = &self.config;
        generate_surface_with(
            width,
            height,
            c.normal_strength,
            ws,
            &PanelCell {
                config: c,
                size: width.min(height) as usize,
            },
            SurfaceOptions::default()
                .with_emissive(c.style == PanelStyle::Tech && c.lamps > 0.0)
                .with_weathering(&c.weathering),
        )
    }
}

impl TextureGenerator for PanelGenerator {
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
