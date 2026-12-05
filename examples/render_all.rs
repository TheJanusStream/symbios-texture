//! Render **every** generator in the crate to PNG images.
//!
//! The generator list comes straight from [`symbios_texture::for_each_generator!`],
//! so this example stays complete as generators are added or removed — it never
//! names a generator itself.
//!
//! ```sh
//! cargo run --example render_all            # 256×256 tiles
//! cargo run --example render_all -- 512     # larger tiles
//! ```
//!
//! Output goes to `examples/output/`:
//!
//! * `<name>.png` — a horizontal strip of every map a generator produces:
//!   albedo, normal, ORM, and (for glowing materials such as lava) emissive.
//! * `contact_sheet.png` — one albedo thumbnail per generator, laid out in a
//!   roughly square grid.
//! * `manifest.txt` — the generator order, so a thumbnail can be identified
//!   by its row/column.
//!
//! Alpha cards (leaves, particles, …) are composited over a checkerboard so
//! their cut-out shape is visible.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use symbios_texture::{MAX_DIMENSION, TextureError, TextureGenerator, TextureMap};

/// Default edge length of each generated tile, in texels.
const DEFAULT_TILE: u32 = 256;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let tile = match args.next() {
        Some(raw) => raw.parse::<u32>()?,
        None => DEFAULT_TILE,
    };
    if tile == 0 || tile > MAX_DIMENSION {
        return Err(format!("tile size must be in 1..={MAX_DIMENSION}, got {tile}").into());
    }
    let out_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/output"));
    fs::create_dir_all(&out_dir)?;

    let textures = render_all(tile)?;

    for (name, map) in &textures {
        let (w, h, strip) = map_strip(map, tile);
        let path = out_dir.join(format!("{name}.png"));
        write_png(&path, w, h, &strip)?;
    }

    let (w, h, sheet, cols) = contact_sheet(&textures, tile);
    write_png(&out_dir.join("contact_sheet.png"), w, h, &sheet)?;
    write_manifest(&out_dir, &textures, cols, tile)?;

    println!(
        "\nWrote {} textures + contact sheet ({}×{}) to {}",
        textures.len(),
        w,
        h,
        out_dir.display()
    );
    Ok(())
}

/// Generate one [`TextureMap`] per registered generator, using each config's
/// `Default`.
///
/// The `collect!` macro is invoked once by `for_each_generator!` with a row per
/// generator: `(Variant, module, Config, Generator, Kind)`.
fn render_all(tile: u32) -> Result<Vec<(&'static str, TextureMap)>, TextureError> {
    macro_rules! collect {
        ($(($variant:ident, $module:ident, $config:ty, $generator:ty, $kind:ident)),* $(,)?) => {{
            let mut out = Vec::new();
            $(
                let generator = <$generator>::new(<$config>::default());
                print!("generating {}… ", stringify!($module));
                std::io::stdout().flush().ok();
                let map = generator.generate(tile, tile)?;
                println!("ok");
                out.push((stringify!($module), map));
            )*
            out
        }};
    }

    Ok(symbios_texture::for_each_generator!(collect))
}

/// Build a horizontal strip `albedo | normal | ORM [| emissive]` for one map,
/// compositing each RGBA base level over a checkerboard.
fn map_strip(map: &TextureMap, tile: u32) -> (u32, u32, Vec<u8>) {
    let base = map.base_len();
    let mut channels = vec![
        &map.albedo[..base],
        &map.normal[..base],
        &map.roughness[..base],
    ];
    if let Some(emissive) = &map.emissive {
        channels.push(&emissive[..base]);
    }

    let width = tile * channels.len() as u32;
    let mut canvas = checker_canvas(width, tile);
    for (i, channel) in channels.iter().enumerate() {
        blit(&mut canvas, width, channel, tile, tile, i as u32 * tile, 0);
    }
    (width, tile, canvas)
}

/// Build a roughly square contact sheet of albedo thumbnails, returning the
/// canvas, its size, and the column count used.
fn contact_sheet(textures: &[(&str, TextureMap)], tile: u32) -> (u32, u32, Vec<u8>, usize) {
    let cols = (textures.len() as f64).sqrt().ceil().max(1.0) as usize;
    let rows = textures.len().div_ceil(cols);
    let width = cols as u32 * tile;
    let height = rows as u32 * tile;

    let mut canvas = checker_canvas(width, height);
    for (i, (_, map)) in textures.iter().enumerate() {
        let ox = (i % cols) as u32 * tile;
        let oy = (i / cols) as u32 * tile;
        blit(
            &mut canvas,
            width,
            &map.albedo[..map.base_len()],
            tile,
            tile,
            ox,
            oy,
        );
    }
    (width, height, canvas, cols)
}

/// A canvas pre-filled with a subtle checkerboard, so alpha cut-outs read as
/// transparent.
fn checker_canvas(width: u32, height: u32) -> Vec<u8> {
    const CELL: u32 = 16;
    let mut buf = vec![0u8; width as usize * height as usize * 4];
    for y in 0..height {
        for x in 0..width {
            let shade = if ((x / CELL) + (y / CELL)) & 1 == 0 {
                96
            } else {
                128
            };
            let i = ((y * width + x) * 4) as usize;
            buf[i] = shade;
            buf[i + 1] = shade;
            buf[i + 2] = shade;
            buf[i + 3] = 255;
        }
    }
    buf
}

/// Alpha-composite an RGBA `src` onto `dst` at `(ox, oy)`, treating `dst` as
/// opaque.
fn blit(
    dst: &mut [u8],
    dst_width: u32,
    src: &[u8],
    src_width: u32,
    src_height: u32,
    ox: u32,
    oy: u32,
) {
    for y in 0..src_height {
        let d_row = ((oy + y) * dst_width + ox) as usize * 4;
        let s_row = (y * src_width) as usize * 4;
        for x in 0..src_width as usize {
            let s = s_row + x * 4;
            let d = d_row + x * 4;
            let a = src[s + 3] as u32;
            for c in 0..3 {
                let sc = src[s + c] as u32;
                let dc = dst[d + c] as u32;
                dst[d + c] = ((sc * a + dc * (255 - a)) / 255) as u8;
            }
            dst[d + 3] = 255;
        }
    }
}

fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    Ok(())
}

fn write_manifest(
    out_dir: &Path,
    textures: &[(&str, TextureMap)],
    cols: usize,
    tile: u32,
) -> std::io::Result<()> {
    let mut text = String::new();
    text.push_str(&format!(
        "# symbios-texture gallery — {} generators at {tile}×{tile}, {cols} columns\n",
        textures.len()
    ));
    text.push_str("row\tcol\tname\temissive\n");
    for (i, (name, map)) in textures.iter().enumerate() {
        let row = i / cols + 1;
        let col = i % cols + 1;
        let emissive = if map.emissive.is_some() { "yes" } else { "no" };
        text.push_str(&format!("{row}\t{col}\t{name}\t{emissive}\n"));
    }
    fs::write(out_dir.join("manifest.txt"), text)
}
