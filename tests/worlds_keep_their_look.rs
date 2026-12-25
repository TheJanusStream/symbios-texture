//! Redrawing a texture may change its looks, but not the world it lies in.
//!
//! People coloured and scaled their worlds against the pictures of 0.8.1.  So
//! two things of a redrawn kind are held here, over settings that are really
//! used (Overlands' catalogue of buildings and props, and the grounds it
//! seeds worlds with): its **mean colour**, which is what a wall is from
//! afar, and the **size of its features**, which is what a wall's height is
//! judged by.
//!
//! `fixtures/used_settings.json` has up to sixteen settings of every redrawn
//! kind, the ones least like each other, with the default first, and the two
//! measures as 0.8.1 baked them at 128 texels.  It is a record of that
//! release: there is no way to bless it again, and a kind that has to leave a
//! bound says why in this file.

use serde_json::Value;
use symbios_texture::{
    for_each_generator,
    generator::{TextureGenerator, TextureMap},
};

const SIZE: usize = 128;

/// Put the settings of a fixture line over a default's.
fn put(over: &mut Value, settings: &Value) {
    match (over, settings) {
        (Value::Object(o), Value::Object(s)) => {
            for (key, value) in s {
                put(o.get_mut(key).expect("a setting there is"), value);
            }
        }
        (o, s) => *o = s.clone(),
    }
}

macro_rules! bake_by_name {
    ($(($Variant:ident, $method:ident, $Cfg:path, $Gen:path, $Kind:ident)),* $(,)?) => {
        fn bake(kind: &str, settings: &Value) -> TextureMap {
            match kind {
                $(stringify!($Variant) => {
                    let mut whole = serde_json::to_value(<$Cfg>::default()).expect("serialises");
                    put(&mut whole, settings);
                    let config: $Cfg = serde_json::from_value(whole).expect("a valid config");
                    <$Gen>::new(config).generate(SIZE as u32, SIZE as u32).expect("a bake")
                })*
                _ => panic!("no kind {kind}"),
            }
        }
    };
}
for_each_generator!(bake_by_name);

fn linear(byte: u8) -> f64 {
    let c = f64::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn light(c: [f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn pixels(map: &TextureMap) -> Vec<[f64; 3]> {
    map.albedo[..SIZE * SIZE * 4]
        .chunks(4)
        .map(|p| [linear(p[0]), linear(p[1]), linear(p[2])])
        .collect()
}

fn mean(pixels: &[[f64; 3]]) -> [f64; 3] {
    std::array::from_fn(|k| pixels.iter().map(|p| p[k]).sum::<f64>() / pixels.len() as f64)
}

/// The step at which the picture has lost half its likeness to itself, across
/// and down averaged, as a share of the tile.  Measured on a 64 texel copy:
/// this is the size of what there is to see, not of the grain on it.
fn size(pixels: &[[f64; 3]]) -> f64 {
    const S: usize = 64;
    let by = SIZE / S;
    let small: Vec<f64> = (0..S * S)
        .map(|i| {
            let (x, y) = (i % S * by, i / S * by);
            let square = (0..by * by).map(|k| light(pixels[(y + k / by) * SIZE + x + k % by]));
            square.sum::<f64>() / (by * by) as f64
        })
        .collect();
    let middle = small.iter().sum::<f64>() / small.len() as f64;
    let spread: f64 = small.iter().map(|v| (v - middle).powi(2)).sum();
    if spread < 1e-9 * small.len() as f64 {
        return 0.0;
    }
    let half = |dx: usize, dy: usize| {
        let mut last = 1.0;
        for step in 1..S / 2 {
            let alike: f64 = (0..S * S)
                .map(|i| {
                    let (x, y) = ((i % S + dx * step) % S, (i / S + dy * step) % S);
                    (small[i] - middle) * (small[y * S + x] - middle)
                })
                .sum::<f64>()
                / spread;
            if alike < 0.5 {
                return (step as f64 - 1.0 + (last - 0.5) / (last - alike)) / S as f64;
            }
            last = alike;
        }
        0.5
    };
    0.5 * (half(1, 0) + half(0, 1))
}

/// Every line of the fixture: kind, settings, mean colour and size in 0.8.1.
fn used() -> Vec<(String, Value, [f64; 3], f64)> {
    let lines: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/used_settings.json")).expect("the fixture");
    lines
        .into_iter()
        .map(|line| {
            let mean = std::array::from_fn(|k| line["mean"][k].as_f64().expect("a mean"));
            (
                line["kind"].as_str().expect("a kind").to_owned(),
                line["settings"].clone(),
                mean,
                line["size"].as_f64().expect("a size"),
            )
        })
        .collect()
}

/// Mean colour: every channel of every setting, not only on average.
#[test]
fn mean_colours_stay() {
    for (kind, settings, was, _) in used() {
        // The default of stained glass laid lead over whole panes by mistake
        // (three cells across, see `noise::sites_around`).  Glass there now is.
        if kind == "StainedGlass" && settings == Value::Object(Default::default()) {
            continue;
        }
        let is = mean(&pixels(&bake(&kind, &settings)));
        // Marble's veins are drawn out of what was static before; it is
        // allowed the most.
        let bound = if kind == "Marble" { 0.09 } else { 0.06 };
        for k in 0..3 {
            // Against at least half the picture's lightness: a channel that
            // is next to nothing cannot be seen moving.
            let off = (is[k] - was[k]).abs() / (was[k].max(0.5 * light(was)) + 0.004);
            assert!(
                off < bound,
                "{kind}: channel {k} was {was:.3?}, is {is:.3?} with {settings}"
            );
        }
    }
}

/// Size of the features: the middle one of a kind's settings, because one
/// setting alone may have hardly any contrast to measure by.
#[test]
fn feature_sizes_stay() {
    // Not here, and why.  Marble and ice were static, one texel large, and
    // are veins and cracks now.  Concrete's soft bands became thin seams,
    // thatch's shaded bands straws, shingles got the slits between them, and
    // wainscoting its panels: their *counts* are held below.  Stained glass
    // changed in its default only.
    let measured = [
        "Rock", "Ground", "Stucco", "Asphalt", "Bark", "Obsidian", "Brick", "Plank", "Pavers",
        "Ashlar", "RoofTile",
    ];
    let used = used();
    for kind in measured {
        let mut ratios: Vec<f64> = used
            .iter()
            .filter(|(k, _, _, was)| k == kind && *was > 0.0)
            .map(|(_, settings, _, was)| size(&pixels(&bake(kind, settings))) / was)
            .collect();
        ratios.sort_by(f64::total_cmp);
        let middle = ratios[ratios.len() / 2];
        // Rock and bark sit near the upper end: they have as many faces and
        // furrows as they had, without the fine noise that broke them up.
        assert!(
            (0.6..1.85).contains(&middle),
            "{kind}: features are {middle:.2} times the size they were"
        );
    }
}

/// What lies in rows still lies in as many: the picture is likest itself one
/// row further on, not half a row.
#[test]
fn rows_stay_as_many() {
    for (kind, setting, rows) in [
        ("Thatch", "layer_count", 8),
        ("Shingle", "scale", 8),
        ("Concrete", "formwork_lines", 4),
    ] {
        let settings = serde_json::json!({ setting: rows as f64 });
        let p = pixels(&bake(kind, &settings));
        let profile: Vec<f64> = p
            .chunks(SIZE)
            .map(|row| row.iter().map(|c| light(*c)).sum::<f64>() / SIZE as f64)
            .collect();
        let middle = profile.iter().sum::<f64>() / SIZE as f64;
        let alike = |step: usize| -> f64 {
            (0..SIZE)
                .map(|y| (profile[y] - middle) * (profile[(y + step) % SIZE] - middle))
                .sum::<f64>()
                / profile.iter().map(|v| (v - middle).powi(2)).sum::<f64>()
        };
        let (whole, half) = (alike(SIZE / rows), alike(SIZE / rows / 2));
        assert!(
            whole > 0.3 && whole > half + 0.3,
            "{kind}: {rows} rows asked for, likeness {whole:.2} at one row and {half:.2} at half"
        );
    }
}

/// Ground whose two colours are nearly the same is snow or sand to the world
/// that uses it: nothing may lie on it that has a colour of its own.
#[test]
fn snow_and_sand_get_no_stones() {
    for (a, b) in [
        ([0.86, 0.90, 0.95], [0.74, 0.79, 0.87]),
        ([0.78, 0.68, 0.48], [0.68, 0.58, 0.40]),
    ] {
        let settings = serde_json::json!({ "color_dry": a, "color_moist": b });
        let p = pixels(&bake("Ground", &settings));
        let middle = light(mean(&p));
        let most = p
            .iter()
            .map(|c| (light(*c) / middle - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(most < 0.35, "a texel is {most:.2} off the ground's mean");
    }
}
