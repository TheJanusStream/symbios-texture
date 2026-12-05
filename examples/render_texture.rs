//! Render a single generator to PNG — the smallest end-to-end usage.
//!
//! ```sh
//! cargo run --example render_texture
//! ```
//!
//! Writes `examples/output/rock_demo_albedo.png`,
//! `..._normal.png` and `..._orm.png`. See `render_all` for a gallery of every
//! generator in the crate.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use symbios_texture::rock::{RockConfig, RockGenerator};
use symbios_texture::{MAX_DIMENSION, TextureGenerator, TextureMap};

const SIZE: u32 = 512;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const { assert!(SIZE <= MAX_DIMENSION) };

    // Start from a sensible default and adjust just what interests you. Config
    // fields are plain public data, so any can be tweaked or serialized.
    let config = RockConfig {
        seed: 4242,
        scale: 4.5,
        color_light: [0.42, 0.40, 0.36],
        color_dark: [0.16, 0.15, 0.13],
        ..RockConfig::default()
    };
    let generator = RockGenerator::new(config);

    // One call produces albedo (sRGB), a tangent-space normal map and an ORM
    // (occlusion/roughness/metallic) map, each RGBA8 and row-major.
    let map = generator.generate(SIZE, SIZE)?;
    println!(
        "generated {}×{} — albedo {} B, normal {} B, orm {} B",
        map.width,
        map.height,
        map.albedo.len(),
        map.normal.len(),
        map.roughness.len()
    );

    let out_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/output");
    fs::create_dir_all(&out_dir)?;
    write_map(&out_dir, "rock_demo_albedo.png", &map.albedo, &map)?;
    write_map(&out_dir, "rock_demo_normal.png", &map.normal, &map)?;
    write_map(&out_dir, "rock_demo_orm.png", &map.roughness, &map)?;
    println!("wrote 3 PNGs to {}", out_dir.display());
    Ok(())
}

/// Write one map buffer (base level only — no mipmaps were requested) to PNG.
fn write_map(
    dir: &Path,
    name: &str,
    rgba: &[u8],
    map: &TextureMap,
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(dir.join(name))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), map.width, map.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&rgba[..map.base_len()])?;
    Ok(())
}
