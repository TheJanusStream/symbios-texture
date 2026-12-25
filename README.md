# symbios-texture

Procedural PBR texture generation, engine-free. This crate is the core of
`bevy_symbios_texture`: every generator here is pure CPU code with no Bevy
dependency, so it can be used from any Rust project (or headless tooling)
that wants deterministic, seamlessly tiling textures.

The Bevy-coupled plugin — async generation pool, asset adapters, resource
cache, and egui editor UI — lives in the `bevy_symbios_texture` wrapper
crate, which re-exports this crate wholesale.

## What you get

- **64 generators** covering building materials (brick, ashlar, plank,
  stucco, metal, enamel, roof tile, log wall, dry stone, …), natural
  surfaces (rock, ground, sand, snow, ice, lava, cracked earth, gravel, …),
  vegetation (bark, leaf, grass, moss, lichen, cactus, forest floor, …),
  animal coats (fur), and particle sprites (spark, puff, snowflake,
  flame, …).
- **Full PBR output**: every generator produces an albedo map (sRGB), a
  tangent-space normal map, and an ORM (occlusion/roughness/metallic) map;
  glowing materials (lava) add an emissive map. Optional CPU-side mipmap
  chains with type-correct filtering (linear-light for sRGB, renormalising
  for normals).
- **Seamless tiling**: surface generators sample noise on a 4-D torus
  ([`ToroidalNoise`]) or on a flat lattice that wraps, so every tileable texture wraps perfectly at all four
  edges — no seams, no mirroring tricks.
- **Sprite atlases**: card generators can bake an `N × M` atlas of shape
  variants of the same configuration in a single image, for per-particle
  variety from one texture.
- **Evolvable configs**: every config struct implements
  [`symbios_genetics::Genotype`] (mutation + crossover), so textures can be
  bred with `SimpleGA`, `Nsga2`, or `MapElites`.
- **Deterministic**: the same config and size always produce the same bytes,
  across runs and platforms. Parallel generation (rayon) is byte-identical
  to serial. Configs are serde-serializable and structurally fingerprintable
  for cache keys.

## Quick start

```rust
use symbios_texture::{TextureGenerator, TextureMap};
use symbios_texture::rock::{RockConfig, RockGenerator};

fn main() -> Result<(), symbios_texture::TextureError> {
    let generator = RockGenerator::new(RockConfig::default());

    // Albedo + normal + ORM, RGBA8, row-major.
    let map: TextureMap = generator.generate(512, 512)?;
    assert_eq!(map.albedo.len(), 512 * 512 * 4);

    // Optionally append the full mipmap chain on the CPU.
    let map = map.with_mips();
    assert!(map.mip_level_count > 1);
    Ok(())
}
```

Dimensions are validated: zero or anything above
[`MAX_DIMENSION`](https://docs.rs/symbios-texture) (4096 per side, chosen to
bound peak memory) returns a `TextureError` instead of panicking.

### Reusing allocations

At high resolutions each intermediate `f64` grid is large (128 MB at
4096²). A [`Workspace`] pools those buffers across generations:

```rust
use symbios_texture::{TextureGenerator, Workspace};
use symbios_texture::thatch::{ThatchConfig, ThatchGenerator};

let generator = ThatchGenerator::new(ThatchConfig::default());
let mut workspace = Workspace::new();

// First call allocates; subsequent calls reuse the same heap buffers.
let a = generator.generate_with_workspace(1024, 1024, &mut workspace).unwrap();
let b = generator.generate_with_workspace(1024, 1024, &mut workspace).unwrap();
assert_eq!(a.albedo, b.albedo);
```

### Evolving configs

```rust
use rand::{SeedableRng, rngs::StdRng};
use symbios_genetics::Genotype;
use symbios_texture::bark::BarkConfig;

// Seeded, so an evolution run is replayable — the crate takes `rand`
// without OS entropy, and every texture is a pure function of its seed.
let mut rng = StdRng::seed_from_u64(42);
let mut parent_a = BarkConfig::default();
let parent_b = BarkConfig { seed: 7, ..BarkConfig::default() };

parent_a.mutate(&mut rng, 0.2);              // perturb ~20% of fields
let child = parent_a.crossover(&parent_b, &mut rng);
```

Mutation respects each field's natural range (and post-hooks re-snap
tiling invariants like brick row offsets), so evolved configs always stay
valid.

## Generator roster

The canonical list lives in [`src/registry.rs`](src/registry.rs), which the
wrapper crate consumes via the `for_each_generator!` macro. Two kinds:

- **Surface** — tileable, opaque, meant for repeat samplers.
- **Card** — alpha-masked cutouts (foliage, windows, particles), meant for
  clamp-to-edge samplers; most can bake variant atlases.

- **Surface** (39): ashlar, asphalt, bark, brick, cactus (skin), chitin,
  cobblestone, concrete, corrugated, cracked earth, dry stone, enamel,
  encaustic, fabric, forest floor, fur, gravel, ground, ice, lava, lichen,
  log wall, marble, metal, moss, obsidian, parquet, pavers, plank, rock,
  roof tile, sand, shingle, snow, solar panel, stucco, thatch, truchet,
  wainscoting
- **Card** (22): broadleaf, chain link, flame, flower, frond, grass tuft,
  iron grille, leaf, leaf sprite, log end, needle, petal, puff, reed, ring,
  shard, snowflake, soft disc, spark, stained glass, twig, window

Three more kinds, all of them surfaces, are in a table of their own,
`for_each_unlisted_generator!`, and are reached through
[`unlisted::Unlisted`](src/unlisted.rs): **foliage** (hedge, ivy, creeper, in
autumn too), **panel** (hull, enamel, container, tech, with hazard stripes if
wanted) and **facade** (a house front with lit windows). An application that
saves the names of the listed kinds in its records can take these without
locking its older builds out of them; the docs of
[`registry`](src/registry.rs) tell why.

Each module follows the same shape: a serde-serializable `*Config` struct
with documented fields and sensible `Default`s, plus a `*Generator` that
implements [`TextureGenerator`].

## Crate layout

- [`generator`](src/generator.rs) — the [`TextureGenerator`] trait,
  [`TextureMap`] output type, mipmap generation, dimension validation.
- [`noise`](src/noise.rs) — [`ToroidalNoise`] seamless-tiling wrapper,
  grid samplers, and the seamless cellular (Worley / Voronoi) family:
  `cellular` (F1/F2 plus the owning cell), `cellular_edge` (true distance
  to the cell wall, for cracks of constant width), and `cellular_smooth`
  (softmin F1 for organic plating), all sharing one `CellularParams`
  layout with selectable distance metric and site jitter. Plus `stripe`,
  a seamless oriented wave field (sine / triangle / sawtooth / square,
  warpable into flowing grain) for wood, brushed metal and fabric ribs.
- `lattice` (private) - the flat wrapping noise and the things drawn on it
  that the generators redrawn in 0.8.2 are made of: broken faces, stones,
  straws, blades. Takes cells to the tile, not a radius, and ends its octaves
  where the picture can no longer hold them.
- `drawing` (private) - a surface drawn whole before it is packed, so that its
  mean colour can be held and wide dark patches, which show the repeat along a
  wall, evened out.
- `pieces` (private) - what laid pieces share (brick, plank, shingle, pavers,
  ashlar, roof tile): joints that sway a little, faces with shades of their
  own.
- [`surface`](src/surface.rs) / [`sprite`](src/sprite.rs) — shared drivers
  for the tileable-surface and sprite-atlas families (buffer packing,
  normal derivation, atlas layout).
- [`weathering`](src/weathering.rs) — optional ageing post-pass applied by
  `generate_surface_weathered`: edge wear on convex arrises, corrosion
  blotches grown out of crevices (with their own crust relief), grime
  settled into recesses and onto upward-facing lips, and runoff streaks
  drawn down from ledges. `WeatheringConfig::default()` disables every
  layer, so embedding it costs nothing until a layer is turned up.

  Every generator depicting a **built or dressed** surface carries a
  `weathering` block: ashlar, asphalt, brick, chain link, chitin,
  cobblestone, concrete, corrugated, dry stone, enamel, encaustic, fabric,
  iron grille, log wall, marble, metal, obsidian, parquet, pavers, plank,
  rock, roof tile, shingle, solar panel, stained glass, stucco, thatch,
  truchet, wainscoting and window. The four alpha cards among them bake through the same driver
  with `SurfaceOptions::card`, and weathering reads their transparent
  texels without writing them. Natural surfaces are deliberately
  excluded — sand, snow, moss, bark and their kin already read as
  weathered, and a second ageing pass over them fights the generator
  rather than helping it - fur among them; `leaf`, `log_end` and `twig` are the
  three modules that still hand-roll a pixel loop, and nothing is waiting
  on them.
- [`fire_book`](src/fire_book.rs) — flipbooks of fire and smoke: a calm
  flame, licking tongues, a roaring sheet, a jet and a rolling puff, each
  one image of consecutive moments that loop (a puff plays once). A flame is
  stored as heat and coloured by a ramp, up to four seeds an image. Not in
  the registry: a book is an animation, not a material.
- [`hex_blend`](src/hex_blend.rs) — bake-time de-repetition: rebuilds a
  tileable texture as a tile with no structure wider than a chosen cell, by
  blending three randomly windowed copies of an example on a hexagonal
  lattice in a per-channel Gaussianised space (Heitz & Neyret's
  histogram-preserving blend), so the result keeps the example's histogram
  and contrast rather than going grey. For splats laid across hundreds of
  metres, whose repeat the eye reads off large structure. The output tiles
  exactly; the example may be oversized so each window shows different
  content. Bake time only — 512² from a 768² example in about 19 ms.
- [`palette`](src/palette.rs) — `CosinePalette`, a four-vector colour ramp
  (`bias + amplitude·cos(2π(frequency·t + phase))`) for when one scalar has
  to drive a varied sweep of colour that a two-colour lerp flattens.
- [`normal`](src/normal.rs) — heightmap → tangent-space normal map.
- [`genetics`](src/genetics.rs) — `Genotype` impls for all configs.
- [`envelope`](src/envelope.rs) — `ClampToEnvelope`, the range every
  field is allowed to hold, for configs arriving from untrusted peers.
- [`fingerprint`](src/fingerprint.rs) — stable structural hashing of
  configs for cache keys.
- [`registry`](src/registry.rs) — the generator table and the per-field
  table, both macros.
- One module per generator (`bark`, `rock`, `brick`, …).

## Adding a generator

1. Write the module: a config struct (serde + `Default`) and a
   `TextureGenerator` impl, with tests.
2. Add one row to `for_each_unlisted_generator!` in
   [`src/registry.rs`](src/registry.rs) (pick `Surface` or `Card`).  A row in
   the listed table is a new record type to an application that saves those
   names.
3. Add one entry per field to `for_each_unlisted_texture_field!` in
   [`src/registry.rs`](src/registry.rs) — the range, the mutation step
   and the UI label, authored once.
4. Add it to the roster table above.

## Redrawing a generator

A generator may be drawn anew, but the worlds it lies in stay as they are:
`tests/worlds_keep_their_look.rs` holds the mean colour and the size of the
features of every redrawn kind over settings that are really used. Judge a
drawing by eye as well, tiled and lit from the side, at 256 texels.

## License

MIT — see [LICENSE](LICENSE).

[`ToroidalNoise`]: src/noise.rs
[`TextureGenerator`]: src/generator.rs
[`TextureMap`]: src/generator.rs
[`Workspace`]: src/generator.rs
[`symbios_genetics::Genotype`]: https://crates.io/crates/symbios-genetics
