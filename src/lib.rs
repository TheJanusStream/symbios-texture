//! `symbios-texture` — the Bevy-free core of `bevy_symbios_texture`.
//!
//! This crate holds every pure procedural-generation module (bark, rock,
//! brick, leaf, sprite atlases, …), their `Config`/`Generator` types, the
//! [`TextureGenerator`] trait, the raw [`TextureMap`] pixel/mip pipeline, the
//! [`ToroidalNoise`] seamless-tiling wrapper, the shared
//! [`sprite`]/[`surface`] sampling kits, the per-config
//! [`symbios_genetics::Genotype`] implementations, the [`fingerprint`]
//! structural config hashing, and the canonical generator [`registry`].
//!
//! Two macros in [`registry`] are the crate's source of truth: one row per
//! generator in [`for_each_generator!`], and one row per *field* in
//! [`for_each_texture_field!`]. The second generates the `Genotype` impls and
//! the [`ClampToEnvelope`] record-boundary clamp here, and the config editors
//! in the wrapper crate. An application that mirrors these configs onto a
//! wire format can drive its mirror and its sanitiser from the same rows
//! rather than keeping a copy of every range.
//!
//! Kinds that such an application must not take for listed ones stand in a
//! second pair of tables; [`unlisted`] says why and is the way to them.
//!
//! It depends only on bevy-free crates (`noise`, `rand`, `rayon`, `serde`,
//! `symbios-genetics`).  The Bevy-coupled plugin, async generation pool, asset
//! adapters, resource cache, and egui UI live in the `bevy_symbios_texture`
//! wrapper crate, which re-exports this crate wholesale so the public API is
//! unchanged.
//!
//! [`TextureGenerator`]: generator::TextureGenerator
//! [`TextureMap`]: generator::TextureMap
//! [`ToroidalNoise`]: noise::ToroidalNoise

// Compile the README's code blocks as doctests so the examples shown on
// GitHub / crates.io can never drift out of sync with the API.
#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;

mod address;
pub mod ashlar;
pub mod asphalt;
pub mod bark;
pub mod brick;
pub mod broadleaf;
pub mod cactus;
pub mod chain_link;
pub mod chitin;
pub mod cobblestone;
pub mod concrete;
pub mod corrugated;
pub mod cracked_earth;
mod drawing;
pub mod dry_stone;
pub mod enamel;
pub mod encaustic;
pub mod envelope;
pub mod fabric;
pub mod facade;
pub mod fingerprint;
pub mod fire_book;
pub mod flame;
pub mod flower;
pub mod foliage;
pub mod forest_floor;
pub mod frond;
pub mod fur;
pub mod generator;
pub mod genetics;
pub mod grass;
pub mod gravel;
pub mod ground;
pub mod hex_blend;
mod hex_lattice;
pub mod ice;
pub mod iron_grille;
mod lattice;
pub mod lava;
pub mod leaf;
pub mod leaf_sprite;
pub mod lichen;
pub mod log_end;
pub mod log_wall;
pub mod marble;
mod math;
pub mod metal;
pub mod moss;
pub mod needle;
pub mod noise;
pub mod normal;
pub mod obsidian;
pub mod palette;
pub mod panel;
pub mod parquet;
pub mod pavers;
pub mod petal;
mod pieces;
pub mod plank;
pub mod puff;
pub mod reed;
pub mod registry;
pub mod ring;
pub mod rock;
pub mod roof_tile;
pub mod sand;
pub mod shard;
pub mod shingle;
pub mod snow;
pub mod snowflake;
pub mod soft_disc;
pub mod solar_panel;
pub mod spark;
pub mod sprite;
pub mod stained_glass;
pub mod stucco;
pub mod surface;
#[cfg(test)]
mod test_support;
pub mod thatch;
pub mod truchet;
pub mod twig;
pub mod unlisted;
pub mod wainscoting;
pub mod weathering;
pub mod window;

pub use broadleaf::{BroadleafConfig, BroadleafGenerator};
pub use cactus::{CactusSkinConfig, CactusSkinGenerator};
pub use envelope::ClampToEnvelope;
pub use frond::{FrondConfig, FrondGenerator};
pub use generator::{
    MAX_DIMENSION, TextureError, TextureGenerator, TextureMap, Workspace, validate_dimensions,
};
pub use grass::{GrassTuftConfig, GrassTuftGenerator};
pub use hex_blend::{HexBlendConfig, hex_blend};
pub use leaf::{LeafConfig, LeafGenerator, LeafSample, LeafSampler, sample_leaf};
pub use lichen::{LichenConfig, LichenGenerator};
pub use moss::{MossConfig, MossGenerator};
pub use needle::{NeedleConfig, NeedleGenerator};
pub use noise::ToroidalNoise;
pub use reed::{ReedConfig, ReedGenerator};
pub use sprite::{CellRng, SpriteCell, SpriteSample, generate_atlas};
pub use surface::{SurfaceCell, SurfaceSample, generate_surface};
pub use twig::{TwigConfig, TwigGenerator};
