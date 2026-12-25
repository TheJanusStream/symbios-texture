use super::*;

/// The same book small enough to bake in a debug test.
fn small(kind: FireBookKind) -> FireBook {
    FireBook {
        kind,
        seeds: vec![1],
        detail: 0.5,
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The first channel's cells, in order.
fn cells(atlas: &BookAtlas, channel: usize) -> Vec<Vec<u8>> {
    let (cols, _) = atlas.kind.layout();
    let (w, h) = (atlas.cell_width as usize, atlas.cell_height as usize);
    (0..atlas.frames() as usize)
        .map(|i| {
            let (ox, oy) = ((i % cols as usize) * w, (i / cols as usize) * h);
            let mut cell = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    cell.push(
                        atlas.pixels[((oy + y) * atlas.width() as usize + ox + x) * 4 + channel],
                    );
                }
            }
            cell
        })
        .collect()
}

/// Every book's bytes, blessed. The same five numbers come out of a
/// `wasm32-unknown-unknown` build of this crate run in a browser's engine
/// (2026-12-25); a change that keeps these on one machine and not on another
/// has let something in that is not `+ - * /`, `sqrt` or `floor`.
#[test]
fn every_book_bakes_its_blessed_bytes() {
    let hashes: Vec<String> = FireBookKind::ALL
        .into_iter()
        .map(|kind| format!("{kind:?} {:016x}", fnv(&small(kind).bake().pixels)))
        .collect();
    assert_eq!(
        hashes,
        [
            "Calm 89eec1edd56f750f",
            "Tongues c76a1c74efc14074",
            "Sheet fd992f6a5e4aae46",
            "Jet fac73498e5626729",
            "Smoke aab708ae0350edd8",
        ]
    );
}

/// The step from a loop's last moment to its first is no larger than the
/// largest step inside it, so the eye finds no seam.
#[test]
fn a_loop_closes_without_a_jump() {
    for kind in FireBookKind::ALL.into_iter().filter(|k| k.loops()) {
        let cells = cells(&small(kind).bake(), 0);
        let step = |a: &[u8], b: &[u8]| -> u64 {
            a.iter()
                .zip(b)
                .map(|(a, b)| u64::from(a.abs_diff(*b)))
                .sum()
        };
        let inside = cells
            .windows(2)
            .map(|w| step(&w[0], &w[1]))
            .max()
            .expect("moments");
        let seam = step(&cells[cells.len() - 1], &cells[0]);
        assert!(seam <= inside, "{kind:?}: seam {seam}, inside {inside}");
        assert!(inside > 0, "{kind:?} stands still");
    }
}

/// No moment touches its cell's walls: the sampler would show it in the
/// neighbour's, and a flame would end in a straight cut.
#[test]
fn no_moment_touches_its_walls() {
    for kind in FireBookKind::ALL {
        let atlas = small(kind).bake();
        let channel = if kind == FireBookKind::Smoke { 3 } else { 0 };
        let (w, h) = (atlas.cell_width as usize, atlas.cell_height as usize);
        for (i, cell) in cells(&atlas, channel).iter().enumerate() {
            let edge = (0..w)
                .flat_map(|x| [cell[x], cell[(h - 1) * w + x]])
                .chain((0..h).flat_map(|y| [cell[y * w], cell[y * w + w - 1]]))
                .max();
            assert!(edge <= Some(12), "{kind:?} moment {i}: {edge:?} at a wall");
            assert!(cell.iter().any(|&v| v > 60), "{kind:?} moment {i} is empty");
        }
    }
}

/// A flame stands on its foot in every moment: something burns in the lowest
/// fifth of the cell.
#[test]
fn a_flame_never_leaves_its_foot() {
    for kind in FireBookKind::ALL.into_iter().filter(|k| k.loops()) {
        let atlas = small(kind).bake();
        let w = atlas.cell_width as usize;
        for (i, cell) in cells(&atlas, 0).iter().enumerate() {
            let foot = &cell[cell.len() - cell.len() / 5 / w * w..];
            assert!(foot.iter().any(|&v| v > 60), "{kind:?} moment {i} floats");
        }
    }
}

/// Seeds go into channels of their own, and an image without seeds, or with
/// too many, is still an image.
#[test]
fn a_seed_has_a_channel_of_its_own() {
    let book = |seeds: Vec<u32>| FireBook {
        kind: FireBookKind::Calm,
        seeds,
        detail: 0.5,
    };
    let three = book(vec![1, 2, 3]).bake();
    for (channel, seed) in [1u32, 2, 3].into_iter().enumerate() {
        assert_eq!(
            cells(&three, channel),
            cells(&book(vec![seed]).bake(), 0),
            "seed {seed}"
        );
    }
    assert_ne!(cells(&three, 0), cells(&three, 1));
    assert!(cells(&three, 3).iter().flatten().all(|&v| v == 0));
    assert_eq!(book(vec![]).bake(), book(vec![0]).bake());
    assert_eq!(book((0..9).collect()).bake(), book((0..4).collect()).bake());
}

/// The mip chain never averages two moments together, and says how long it is.
#[test]
fn mips_keep_the_moments_apart() {
    for kind in FireBookKind::ALL {
        for detail in [0.5, 1.0, 2.0] {
            let book = FireBook {
                kind,
                seeds: vec![1],
                detail,
            };
            let (cw, ch) = book.cell();
            // The pixels do not matter here, their number does.
            let (cols, rows) = kind.layout();
            let atlas = BookAtlas {
                kind,
                cell_width: cw,
                cell_height: ch,
                pixels: vec![7; (cols * cw * rows * ch * 4) as usize],
                mip_level_count: 1,
            }
            .with_mips();
            let smallest = atlas.mip_level_count - 1;
            assert!(atlas.mip_level_count >= 2, "{kind:?} at {detail}");
            assert_eq!((cw >> smallest) << smallest, cw, "{kind:?} at {detail}");
            assert_eq!((ch >> smallest) << smallest, ch, "{kind:?} at {detail}");
            assert_eq!(atlas.pixels.len(), atlas.byte_len());
            assert!(atlas.pixels.iter().all(|&v| v == 7));
        }
    }
}

/// Silly settings end in a flame or in nothing, quickly and without a panic,
/// and never in a number that is none.
#[test]
fn silly_settings_are_held() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30, 0.0] {
        let detail = FireBook {
            kind: FireBookKind::Sheet,
            seeds: vec![1],
            detail: bad,
        }
        .cell();
        assert!((24..=192).contains(&detail.0) && (32..=256).contains(&detail.1));
        let flame = Burning {
            seed: u32::MAX,
            air: (bad, bad),
            cell: (bad, bad),
            frames: 0,
            pace: bad,
            bed: bad,
            burners: usize::MAX,
            lift: bad,
            cool: bad,
            curl: bad,
            gust: bad,
            blow: bad,
            draught: bad,
            squeeze: bad,
            swell: bad,
        };
        let moments = burning(&flame, 16, 32);
        assert_eq!(moments.len(), 4);
        for v in moments.iter().flatten() {
            assert!((0.0..=1.2).contains(v), "{bad}: {v}");
        }
    }
    assert_eq!(smoke(1, 0).density[0].len(), 16 * 16);
    assert_eq!(calm(1, 0, 0)[0].len(), 8 * 8);
}

/// A ramp's light never outruns its cover's shine, and cold air is clear.
#[test]
fn a_ramp_starts_from_nothing() {
    let fire = FlameColours::FIRE;
    assert_eq!(fire.paint(0.0), [0.0; 4]);
    assert_eq!(fire.paint(1.0), [1.0, 0.72, 0.24, 1.0]);
    let mut last = 0.0;
    for i in 0..=100 {
        let [r, g, b, a] = fire.paint(i as f32 / 100.0);
        assert!(r <= a && g <= a && b <= a);
        assert!(g >= last, "green falls at {i}");
        last = g;
    }
}
