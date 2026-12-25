//! The kinds that are not in [`for_each_generator!`](crate::for_each_generator),
//! as one value.
//!
//! An application that saves the listed names in its records cannot take a
//! new one without locking its older builds out of them;
//! [`registry`](crate::registry) tells the whole of it.  So it takes this
//! enum, once.  It is `non_exhaustive`, and its serde form is the name under
//! `kind` beside the fields that were set:
//!
//! ```
//! use symbios_texture::unlisted::Unlisted;
//!
//! let hedge: Unlisted = serde_json::from_str(r#"{ "kind": "foliage", "leaves": 24.0 }"#)?;
//! assert_eq!(hedge.label(), "Foliage");
//! let map = hedge.generate(64, 64).expect("a valid size");
//! assert_eq!(map.width, 64);
//! # Ok::<(), serde_json::Error>(())
//! ```
//!
//! Every field may be left out, now and in later versions.  To save one or to
//! take one from somebody else, use [`Unlisted::to_address`] and
//! [`Unlisted::from_address`]: the second reads what plain serde refuses, and
//! brings every number within its range before anything is drawn.

use std::hash::{Hash, Hasher};

pub use crate::address::{AddressError, MAX_ADDRESS_BYTES, TEXTURE_ADDRESS, is_texture_address};
use crate::{
    envelope::ClampToEnvelope,
    fingerprint::{Fnv1a, hash_value},
    generator::{TextureError, TextureGenerator, TextureMap, linear_to_srgb, srgb_to_linear},
};

macro_rules! define_unlisted {
    ($(($variant:ident, $module:ident, $config_ty:ty, $generator_ty:ty, $kind:ident)),* $(,)?) => {
        /// A config of one of the unlisted kinds.
        #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        #[non_exhaustive]
        pub enum Unlisted {
            $(
                #[doc = concat!("See [`", stringify!($module), "`](crate::", stringify!($module), ").")]
                $variant($config_ty)
            ),*
        }

        impl Unlisted {
            /// The kind's name, for a cache key or a menu.
            pub fn label(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => stringify!($variant)),*
                }
            }

            /// One of each with its default settings, in the table's order.
            pub fn all_defaults() -> Vec<Self> {
                vec![$(Self::$variant(<$config_ty>::default())),*]
            }

            /// Whether it is an alpha card, for a clamping sampler, and not a
            /// surface that repeats.
            pub fn is_card(&self) -> bool {
                match self {
                    $(Self::$variant(_) => stringify!($kind) == "Card"),*
                }
            }

            /// Draw it on the calling thread.
            pub fn generate(&self, width: u32, height: u32) -> Result<TextureMap, TextureError> {
                match self {
                    $(Self::$variant(c) => <$generator_ty>::new(c.clone()).generate(width, height)),*
                }
            }

            /// A number for a cache key: the same for the same settings on
            /// every machine.
            pub fn fingerprint(&self) -> u64 {
                let mut h = Fnv1a::new();
                self.label().hash(&mut h);
                match self {
                    $(Self::$variant(c) => hash_value(c, &mut h)),*
                }
                h.finish()
            }
        }

        impl ClampToEnvelope for Unlisted {
            fn clamp_to_envelope(&mut self) {
                match self {
                    $(Self::$variant(c) => c.clamp_to_envelope()),*
                }
            }
        }
    };
}

crate::for_each_unlisted_generator!(define_unlisted);

impl Unlisted {
    /// Its mean colour, sRGB in `[0, 1]`: a base colour for the part it lies
    /// on, for builds that cannot draw it.
    ///
    /// It is worked out from a small picture, some milliseconds' work, so ask
    /// when a texture is chosen and not when it is shown.
    pub fn mean_color(&self) -> [f32; 3] {
        const SIDE: u32 = 128;
        let Ok(map) = self.generate(SIDE, SIDE) else {
            return [0.5; 3];
        };
        let texels = map.albedo.as_chunks::<4>().0;
        std::array::from_fn(|k| {
            let sum: f64 = texels.iter().map(|t| f64::from(srgb_to_linear(t[k]))).sum();
            f32::from(linear_to_srgb((sum / texels.len() as f64) as f32)) / 255.0
        })
    }
}

/// What a person may start from, by name, for the tests.
#[cfg(test)]
pub(crate) fn presets() -> Vec<(&'static str, Unlisted)> {
    use crate::{facade::FacadeConfig, foliage::FoliageConfig, panel::PanelConfig};
    use Unlisted::{Facade, Foliage, Panel};
    vec![
        ("hedge", Foliage(FoliageConfig::default())),
        ("ivy", Foliage(FoliageConfig::ivy())),
        ("creeper", Foliage(FoliageConfig::creeper())),
        ("autumn", Foliage(FoliageConfig::creeper().autumn())),
        (
            "half grown",
            Foliage(FoliageConfig {
                cover: 0.5,
                ..FoliageConfig::ivy()
            }),
        ),
        ("hull", Panel(PanelConfig::default())),
        ("enamel", Panel(PanelConfig::enamel())),
        ("container", Panel(PanelConfig::container())),
        ("tech", Panel(PanelConfig::tech().with_hazard(0.2))),
        ("stripes", Panel(PanelConfig::enamel().with_hazard(1.0))),
        ("house", Facade(FacadeConfig::default())),
        ("office", Facade(FacadeConfig::office())),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        facade::FacadeConfig, foliage::FoliageConfig, panel::PanelConfig, test_support::luminance,
    };

    /// The step over the tile's edge is no larger than the largest inside it:
    /// sheets, storeys and the stripes' upper edge all have hard steps too.
    #[test]
    fn every_preset_tiles() {
        const N: usize = 128;
        for (name, kind) in presets() {
            let light = luminance(&kind.generate(N as u32, N as u32).expect("a valid size"));
            for across in [false, true] {
                let at = |a: usize, b: usize| light[if across { b * N + a } else { a * N + b }];
                let step = |a: usize| -> f64 {
                    (0..N).map(|b| (at(a, b) - at((a + 1) % N, b)).abs()).sum()
                };
                let most = (0..N - 1).map(step).fold(0.0, f64::max);
                assert!(
                    step(N - 1) <= 1.1 * most,
                    "{name}: a seam of {:.0} against {most:.0}",
                    step(N - 1)
                );
            }
        }
    }

    #[test]
    fn the_same_settings_draw_the_same_bytes() {
        for (name, kind) in presets() {
            let (a, b) = (kind.generate(64, 32), kind.generate(64, 32));
            let (a, b) = (a.expect("valid"), b.expect("valid"));
            assert_eq!(a.albedo, b.albedo, "{name}");
            assert_eq!(a.normal, b.normal, "{name}");
            assert_eq!(a.emissive, b.emissive, "{name}");
        }
    }

    /// Nothing a stranger may send, once clamped, stops the drawing.
    #[test]
    fn the_ends_of_every_range_can_be_drawn() {
        for kind in Unlisted::all_defaults() {
            let mut json = serde_json::to_value(&kind).expect("serialises");
            for end in [0.0, 1.0e9] {
                for value in json.as_object_mut().expect("an object").values_mut() {
                    if value.is_f64() {
                        *value = end.into();
                    } else if value.is_u64() {
                        *value = (end as u64 / 10).into();
                    }
                }
                let mut wild: Unlisted = serde_json::from_value(json.clone()).expect("reads");
                wild.clamp_to_envelope();
                for size in [1, 7, 64] {
                    wild.generate(size, size).expect("draws");
                }
            }
        }
    }

    /// The reason for the second table: a name of it in the first would become
    /// a record type of its own in an application.
    #[test]
    fn no_kind_is_in_both_tables() {
        macro_rules! names {
            ($(($variant:ident, $m:ident, $c:ty, $g:ty, $k:ident)),* $(,)?) => {
                vec![$(stringify!($variant)),*]
            };
        }
        let listed: Vec<&str> = crate::for_each_generator!(names);
        assert_eq!(listed.len(), 61, "a new kind goes into the unlisted table");
        for kind in Unlisted::all_defaults() {
            assert!(
                !listed.contains(&kind.label()),
                "{} is in both",
                kind.label()
            );
        }
    }

    #[test]
    fn a_setting_left_out_takes_its_default() {
        let read = |text: &str| serde_json::from_str::<Unlisted>(text).expect("reads");
        let bare = read(r#"{ "kind": "panel" }"#);
        let Unlisted::Panel(config) = &bare else {
            panic!("{bare:?}")
        };
        assert_eq!(config.across, PanelConfig::default().across);
        assert_eq!(
            bare.fingerprint(),
            Unlisted::Panel(PanelConfig::default()).fingerprint()
        );
        let other = read(r#"{ "kind": "panel", "across": 5 }"#);
        assert_ne!(bare.fingerprint(), other.fingerprint());
    }

    fn green(map: &TextureMap) -> Vec<f64> {
        map.albedo
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| f64::from(t[1]))
            .collect()
    }

    /// The first sketch had a leaf to each cell of a grid, and rows of them
    /// showed.  Rows are a rhythm of the lines' means at the leaves' spacing;
    /// scattered leaves have none that stands out from the rest.
    #[test]
    fn leaves_do_not_stand_in_rows() {
        const N: usize = 256;
        for config in [FoliageConfig::default(), FoliageConfig::ivy()] {
            let map = Unlisted::Foliage(config).generate(N as u32, N as u32);
            let light = green(&map.expect("valid"));
            let mean = light.iter().sum::<f64>() / light.len() as f64;
            let all = light.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / light.len() as f64;
            for across in [false, true] {
                let lines: Vec<f64> = (0..N)
                    .map(|i| {
                        (0..N)
                            .map(|j| light[if across { i * N + j } else { j * N + i }])
                            .sum::<f64>()
                            / N as f64
                    })
                    .collect();
                // The strongest single wave in the lines' means.
                let loudest = (2..N / 6)
                    .map(|k| {
                        let (mut s, mut c) = (0.0, 0.0);
                        for (i, l) in lines.iter().enumerate() {
                            let turn = std::f64::consts::TAU * (k * i) as f64 / N as f64;
                            s += (l - mean) * turn.sin();
                            c += (l - mean) * turn.cos();
                        }
                        2.0 * (s * s + c * c) / (N * N) as f64
                    })
                    .fold(0.0, f64::max);
                assert!(
                    loudest < 0.010 * all,
                    "rows: {:.4} of the whole contrast is one wave",
                    loudest / all
                );
            }
        }
    }

    /// The glow map holds the lit rooms and nothing else, and their share is
    /// what was asked for.
    #[test]
    fn only_lit_rooms_glow() {
        let front = |lit: f64| {
            let config = FacadeConfig {
                bays: 12,
                storeys: 12,
                blinds: 0.0,
                lit,
                ..FacadeConfig::default()
            };
            Unlisted::Facade(config).generate(256, 256).expect("valid")
        };
        assert!(front(0.0).emissive.is_none(), "no room, no map");
        let share = |lit: f64| {
            let glow = front(lit).emissive.expect("a glow map");
            let lit = glow.as_chunks::<4>().0.iter().filter(|t| t[0] > 40);
            lit.count() as f64 / (256.0 * 256.0)
        };
        let (some, all) = (share(0.3), share(1.0));
        assert!(
            (0.12..0.32).contains(&all),
            "windows are {all} of the front"
        );
        assert!((some / all - 0.3).abs() < 0.1, "{} of them lit", some / all);
    }

    #[test]
    fn stripes_only_where_they_were_asked_for() {
        let yellow = |config: PanelConfig| {
            let map = Unlisted::Panel(config).generate(128, 128).expect("valid");
            let is = |t: &[u8; 4]| t[0] > 150 && t[2] < 90;
            let rows = map.albedo.as_chunks::<{ 4 * 128 }>().0;
            let lowest = rows
                .iter()
                .position(|row| row.as_chunks::<4>().0.iter().any(is));
            let share = map
                .albedo
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|t| is(t))
                .count();
            (lowest, share as f64 / (128.0 * 128.0))
        };
        assert_eq!(yellow(PanelConfig::enamel()).0, None);
        let (from, share) = yellow(PanelConfig::enamel().with_hazard(0.25));
        assert!((94..=98).contains(&from.expect("stripes")), "{from:?}");
        // Half of the band, less the scuffs.
        assert!((0.08..0.13).contains(&share), "{share}");
    }

    /// The colour a build without these kinds shows is that of the texture in
    /// the size the game bakes.
    #[test]
    fn the_mean_colour_is_that_of_the_large_picture() {
        for (name, kind) in presets() {
            let map = kind.generate(256, 256).expect("valid");
            let texels = map.albedo.as_chunks::<4>().0;
            for (k, mean) in kind.mean_color().into_iter().enumerate() {
                let sum: f64 = texels.iter().map(|t| f64::from(srgb_to_linear(t[k]))).sum();
                let large = f32::from(linear_to_srgb((sum / texels.len() as f64) as f32)) / 255.0;
                assert!(
                    (mean - large).abs() < 0.03,
                    "{name}: {mean} against {large}"
                );
            }
        }
    }
}
