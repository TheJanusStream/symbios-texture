//! A house front: storeys of windows, some of them lit, for buildings that
//! stand too far away to have windows of their own.
//!
//! One picture does for the wall, the glass and the rooms behind it.  The
//! glow map holds the lit rooms alone, so that the same front is a dark one
//! by day and a lit one by night: the renderer turns the glow up and down.
//!
//! V runs down the front.  One tile is `bays` windows by `storeys` floors, and
//! which rooms are lit repeats with it, so give a tall tower many of each.

use crate::{
    drawing::between,
    generator::{TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions},
    lattice::{fbm, perlin},
    math::{cell_hash, smoothstep},
    surface::{SurfaceCell, SurfaceOptions, SurfaceSample, generate_surface_with},
    weathering::WeatheringConfig,
};

/// Configures the appearance of a [`FacadeGenerator`].
///
/// The default is a town house of plaster; [`office`](Self::office) is a
/// tower with bands of glass.  Fields left out of a saved config take the
/// default's value.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FacadeConfig {
    /// Another evening: other rooms are lit.
    pub seed: u32,
    /// Windows across one tile.
    pub bays: usize,
    /// Storeys in one tile.
    pub storeys: usize,
    /// A window's share of the width it has; 1 is a band of glass.
    pub window_width: f64,
    /// A window's share of the height of its storey.
    pub window_height: f64,
    /// Panes side by side in a window.
    pub panes: usize,
    /// Share of the rooms with a light on.
    pub lit: f64,
    /// 0 every room by itself, 1 whole storeys at a time, as in an office.
    pub by_storey: f64,
    /// Share of the windows with a blind part of the way down.
    pub blinds: f64,
    /// The wall, linear RGB.
    pub color_wall: [f32; 3],
    /// Frames and bars, linear RGB.
    pub color_frame: [f32; 3],
    /// Sills and the band between two storeys, linear RGB.
    pub color_trim: [f32; 3],
    /// Glass by day, linear RGB.
    pub color_glass: [f32; 3],
    /// The light of a room, linear RGB.
    pub color_light: [f32; 3],
    /// Optional ageing pass over the wall.
    pub weathering: WeatheringConfig,
    /// Normal map strength.
    pub normal_strength: f32,
}

impl Default for FacadeConfig {
    fn default() -> Self {
        Self {
            seed: 5,
            bays: 6,
            storeys: 6,
            window_width: 0.50,
            window_height: 0.56,
            panes: 2,
            lit: 0.36,
            by_storey: 0.0,
            blinds: 0.35,
            color_wall: [0.36, 0.31, 0.25],
            color_frame: [0.10, 0.095, 0.09],
            color_trim: [0.47, 0.43, 0.37],
            color_glass: [0.030, 0.045, 0.060],
            color_light: [1.0, 0.66, 0.32],
            weathering: WeatheringConfig::default(),
            normal_strength: 2.2,
        }
    }
}

impl FacadeConfig {
    /// A tower of offices: bands of glass, lit a storey at a time, in the
    /// cooler light of lamps in a ceiling.
    pub fn office() -> Self {
        Self {
            bays: 10,
            storeys: 12,
            window_width: 1.0,
            window_height: 0.64,
            panes: 1,
            lit: 0.42,
            by_storey: 0.55,
            blinds: 0.25,
            color_wall: [0.16, 0.17, 0.18],
            color_frame: [0.05, 0.055, 0.06],
            color_trim: [0.22, 0.23, 0.24],
            color_glass: [0.035, 0.058, 0.075],
            color_light: [0.95, 0.90, 0.72],
            normal_strength: 1.6,
            ..Self::default()
        }
    }
}

/// Procedural house-front texture generator.
///
/// Drives [`TextureGenerator::generate`] using a [`FacadeConfig`].  The map
/// has an emissive channel unless no room is lit.
pub struct FacadeGenerator {
    config: FacadeConfig,
}

impl FacadeGenerator {
    /// Create a new generator with the given configuration.
    pub fn new(config: FacadeConfig) -> Self {
        Self { config }
    }
}

/// Where a window begins under the top of its storey.
const HEAD: f64 = 0.18;
/// Least width of a frame, in the width of a bay.
const FRAME: f64 = 0.035;

struct FacadeCell<'a> {
    config: &'a FacadeConfig,
    bays: usize,
    storeys: usize,
    size: usize,
}

/// What stands at one place of a window.
struct Pane {
    /// Across the window, 0 to 1.
    across: f64,
    /// Down the window, 0 to 1.
    down: f64,
}

impl FacadeCell<'_> {
    /// Glass, and the room or the blind behind it.
    fn glass(&self, u: f64, v: f64, cell: (i64, i64), at: &Pane) -> SurfaceSample {
        let c = self.config;
        let r = |k: u32| cell_hash(cell.0, cell.1, c.seed.wrapping_add(k));
        let floor = |k: u32| cell_hash(-1, cell.1, c.seed.wrapping_add(k));
        // A storey goes as a whole for a part of its rooms.
        let by = c.by_storey.clamp(0.0, 1.0);
        let lit = if r(11) < by { floor(1) } else { r(1) } < c.lit;
        let blind = if r(2) < c.blinds {
            0.15 + 0.70 * r(3)
        } else {
            0.0
        };

        // No two rooms alike: how bright, how warm, where its lamp hangs, and
        // darker towards the floor.
        let bright = (0.30 + 0.42 * r(4)) * (1.0 - 0.5 * by) + 0.38 * by;
        let warm = (r(5) - 0.5) * (1.0 - by);
        let lamp = {
            let (x, y) = (at.across - 0.2 - 0.6 * r(6), at.down - 0.22);
            1.0 - smoothstep(0.0, 0.7, (x * x + 0.6 * y * y).sqrt())
        };
        let glow = (bright + 0.5 * lamp - 0.38 * at.down).max(0.05);
        let light = [
            c.color_light[0],
            c.color_light[1] * (1.0 - 0.34 * warm as f32),
            c.color_light[2] * (1.0 - 0.95 * warm as f32),
        ]
        .map(|k| k.max(0.0) * glow as f32);

        // The head and the sides of the opening shade the glass.
        let shade = (0.45 + 0.55 * smoothstep(0.0, 0.22, at.down)) as f32;

        if at.down < blind {
            let slat = (0.84 + 0.16 * (((at.down * 22.0).fract() - 0.5).abs() * 2.0)) as f32;
            let cloth = (0.78 + 0.35 * r(7)) as f32 * slat;
            let glow = if lit { 0.36 * slat } else { 0.0 };
            return SurfaceSample {
                emissive: light.map(|k| k * glow),
                ..SurfaceSample::matte(0.44, [0.34, 0.32, 0.28].map(|k| k * cloth * shade), 0.6)
            };
        }
        // The sky in the glass: light at the top, and never two panes hung alike.
        let sky =
            (1.0 - at.down) * 0.8 + 0.5 * r(8) + 0.35 * fbm(u, v, 3.0, 3, c.seed ^ 0x71, self.size);
        let glass = c
            .color_glass
            .map(|k| k * (0.55 + 1.3 * sky.max(0.0)) as f32 * shade);
        if !lit {
            return SurfaceSample::matte(0.40, glass, 0.12);
        }
        // Furniture and whoever is at home stand dark before the light.
        let piece = (at.across * 5.0) as i64 + 5 * cell.0;
        let line = 0.62 + 0.40 * cell_hash(piece, cell.1, c.seed.wrapping_add(12));
        let things = smoothstep(line, line + 0.04, at.down) as f32;
        SurfaceSample {
            emissive: light.map(|k| k * (1.0 - (0.75 - 0.4 * by as f32) * things)),
            // By day a room with its lamp on is only a little lighter.
            ..SurfaceSample::matte(
                0.40,
                between(glass, c.color_light.map(|k| k * 0.14), 0.5),
                0.2,
            )
        }
    }
}

impl SurfaceCell for FacadeCell<'_> {
    fn sample(&self, _x: u32, _y: u32, u: f64, v: f64) -> SurfaceSample {
        let c = self.config;
        let (bays, storeys) = (self.bays as f64, self.storeys as f64);
        let (bx, by) = (u * bays, v * storeys);
        let cell = (bx.floor() as i64, by.floor() as i64);
        // Across the bay from its middle, and down the storey from its top.
        let (x, y) = (bx - bx.floor() - 0.5, by - by.floor());
        // A texel is this much of a bay, and of a storey.
        let (tx, ty) = (bays / self.size as f64, storeys / self.size as f64);

        let band = c.window_width >= 0.995;
        let half = 0.5 * c.window_width.clamp(0.05, 1.0);
        let foot = HEAD + c.window_height.clamp(0.05, 0.98 - HEAD);
        let (fx, fy) = (FRAME.max(1.1 * tx), FRAME.max(1.1 * ty));
        let sides = if band {
            f64::MAX
        } else {
            (half - x.abs()) / fx
        };
        let inside = sides.min((y - HEAD) / fy).min((foot - y) / fy);

        let blot = fbm(u, v, 3.0, 4, c.seed ^ 0x71, self.size);
        let grains = (self.size as i64 / 3).max(1);
        let grit = perlin(u, v, grains, grains, c.seed ^ 0x72);

        if inside > 1.0 {
            let at = Pane {
                across: (x + half) / (2.0 * half),
                down: (y - HEAD) / (foot - HEAD),
            };
            // Bars between the panes, and one across the upper third.  A band of
            // glass has a bar at every bay.
            let panes = c.panes.clamp(1, 12) as f64;
            let along = (at.across * panes).fract();
            let near = along.min(1.0 - along) * 2.0 * half / panes;
            let upright = (band || (at.across > 0.02 && at.across < 0.98)) && near < 0.5 * fx;
            let across = !band && ((at.down - 0.30) * (foot - HEAD)).abs() < 0.45 * fy;
            if upright || across {
                return SurfaceSample {
                    occlusion: 0.85,
                    ..SurfaceSample::matte(0.56, c.color_frame, 0.5)
                };
            }
            return self.glass(u, v, cell, &at);
        }

        let clouds = (1.0 + 0.10 * blot + 0.05 * grit) as f32;
        if inside > 0.0 {
            return SurfaceSample::matte(0.60, c.color_frame.map(|k| (k * clouds).min(1.0)), 0.5);
        }
        // A sill stands out under the window, a band runs along every floor.
        let sill =
            (band || x.abs() < half + 0.05) && y >= foot && y < foot + 0.05_f64.max(1.5 * ty);
        let string = y > 1.0 - 0.03_f64.max(ty);
        if sill || string {
            let high = if sill { 0.98 } else { 0.90 };
            return SurfaceSample::matte(high, c.color_trim.map(|k| (k * clouds).min(1.0)), 0.72);
        }
        // Rain runs down from the ends of a sill, and the sill shades the wall.
        let run = if y > foot && !band {
            (1.0 - smoothstep(0.0, 0.05, (x.abs() - half).abs()))
                * (1.0 - smoothstep(0.0, 0.30, y - foot))
        } else {
            0.0
        };
        let under = if y > foot && (band || x.abs() < half + 0.05) {
            1.0 - smoothstep(0.05, 0.12, y - foot)
        } else {
            0.0
        };
        let own = cell_hash(cell.0, cell.1, c.seed.wrapping_add(8));
        let light =
            (1.0 + 0.14 * blot + 0.07 * grit - 0.24 * run * (0.4 + own) - 0.22 * under) as f32;
        SurfaceSample::matte(
            0.80 + 0.012 * grit,
            c.color_wall.map(|k| (k * light).clamp(0.0, 1.0)),
            0.88,
        )
    }
}

impl FacadeGenerator {
    fn generate_inner(
        &self,
        width: u32,
        height: u32,
        ws: Option<&mut Workspace>,
    ) -> Result<TextureMap, TextureError> {
        validate_dimensions(width, height)?;
        let c = &self.config;
        let size = width.min(height) as usize;
        // A window under six texels wide is a dot.
        let most = (size / 6).max(1);
        let cell = FacadeCell {
            config: c,
            bays: c.bays.clamp(1, most),
            storeys: c.storeys.clamp(1, most),
            size,
        };
        generate_surface_with(
            width,
            height,
            c.normal_strength,
            ws,
            &cell,
            SurfaceOptions::default()
                .with_emissive(c.lit > 0.0)
                .with_weathering(&c.weathering),
        )
    }
}

impl TextureGenerator for FacadeGenerator {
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
