//! [`Unlisted`] as the text of an address that is nobody's.
//!
//! An application saves a texture of an unlisted kind where it would save the
//! address of a picture.  A build that knows no such kinds keeps the address
//! letter for letter, asks for a picture there, finds nobody, and shows the
//! part in its plain base colour ([`registry`](crate::registry) tells why that
//! is wanted).  Names under `.invalid` can never be anybody's (RFC 2606).
//!
//! ```text
//! https://texture.invalid/#{"kind":"foliage","accent":0.16,"accent_...
//! ```

use serde_json::{Map, Value};

use crate::{envelope::ClampToEnvelope, unlisted::Unlisted};

/// What every such address begins with.
pub const TEXTURE_ADDRESS: &str = "https://texture.invalid/";

/// The most bytes an address may have.  What applications allow a picture's
/// address is often no more, and a longer one would come back cut off.
pub const MAX_ADDRESS_BYTES: usize = 2048;

/// Why there is no texture in an address.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AddressError {
    /// It is an address like any other.
    Elsewhere,
    /// It is one of ours, and the text in it cannot be read.
    Unreadable,
    /// It is one of ours, of a kind this version does not have.
    UnknownKind(String),
}

impl std::fmt::Display for AddressError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Elsewhere => write!(f, "not the address of a texture"),
            Self::Unreadable => write!(f, "a texture's address with text that cannot be read"),
            Self::UnknownKind(kind) => write!(f, "a texture of the unknown kind {kind:?}"),
        }
    }
}

impl std::error::Error for AddressError {}

/// Whether `address` is a texture's, and so not a place to fetch from.
///
/// True also of one that [`Unlisted::from_address`] cannot read.
pub fn is_texture_address(address: &str) -> bool {
    address.starts_with(TEXTURE_ADDRESS)
}

impl Unlisted {
    /// The address it travels under.
    ///
    /// Every setting is in it, so a default that changes later changes no
    /// texture that was saved.  Numbers are brought within their ranges and to
    /// four places, and the settings stand in the order of their names: equal
    /// textures have equal addresses.
    pub fn to_address(&self) -> String {
        let mut text = format!("{TEXTURE_ADDRESS}#");
        write(&self.tidied(), &mut text);
        text
    }

    /// The texture an address carries, fit to be drawn.
    ///
    /// The text may come from a stranger, from an agent, or from a later
    /// version of this crate.  A setting that is missing, or is not of its
    /// type, has its default; one that is unknown is passed over; a number out
    /// of its range is brought to the end of it; a word may be written small,
    /// as the kinds are (`container` for `Container`).  Two textures whose addresses
    /// differ only in such things come out equal, and share a cache key.
    pub fn from_address(address: &str) -> Result<Self, AddressError> {
        let text = address
            .strip_prefix(TEXTURE_ADDRESS)
            .ok_or(AddressError::Elsewhere)?;
        let text = text.strip_prefix('#').ok_or(AddressError::Unreadable)?;
        if address.len() > MAX_ADDRESS_BYTES {
            return Err(AddressError::Unreadable);
        }
        let given: Value = serde_json::from_str(text).map_err(|_| AddressError::Unreadable)?;
        let kind = given
            .get("kind")
            .and_then(Value::as_str)
            .ok_or(AddressError::Unreadable)?;
        let mut settings = Self::all_defaults()
            .iter()
            .map(settings)
            .find(|known| known["kind"] == kind)
            .ok_or_else(|| AddressError::UnknownKind(kind.to_owned()))?;
        let words = overlay(&mut settings, &given);
        // A word is one of a few, and only the config knows which: each is tried
        // by itself, so that an unknown one costs nothing but itself.
        for (name, word) in words {
            let before = settings[&name].take();
            let fits = [as_a_name(&word), word].into_iter().any(|spelling| {
                settings[&name] = spelling.into();
                serde_json::from_value::<Self>(settings.clone()).is_ok()
            });
            if !fits {
                settings[&name] = before;
            }
        }
        let read: Self = serde_json::from_value(settings).map_err(|_| AddressError::Unreadable)?;
        serde_json::from_value(read.tidied()).map_err(|_| AddressError::Unreadable)
    }

    /// The settings within their ranges, to four places.
    fn tidied(&self) -> Value {
        let mut within = self.clone();
        within.clamp_to_envelope();
        let mut value = settings(&within);
        round(&mut value);
        value
    }
}

/// A config as the tree of its settings.
fn settings(config: &Unlisted) -> Value {
    serde_json::to_value(config).expect("a config is numbers, words and lists of them")
}

/// Put into `known` what `given` has for it: numbers for numbers, switches for
/// switches.  Words of the uppermost level are not put in but handed back.
fn overlay(known: &mut Value, given: &Value) -> Vec<(String, String)> {
    let mut words = Vec::new();
    match (known, given) {
        (Value::Object(known), Value::Object(given)) => {
            for (name, setting) in known.iter_mut().filter(|(name, _)| *name != "kind") {
                match given.get(name) {
                    Some(Value::String(word)) if setting.is_string() => {
                        words.push((name.clone(), word.clone()));
                    }
                    Some(value) => {
                        overlay(setting, value);
                    }
                    None => {}
                }
            }
        }
        (Value::Array(known), Value::Array(given)) if known.len() == given.len() => {
            for (setting, value) in known.iter_mut().zip(given) {
                overlay(setting, value);
            }
        }
        (Value::Bool(known), Value::Bool(given)) => *known = *given,
        (Value::Number(known), Value::Number(given)) => {
            // Never infinite: text with such a number is not read at all.
            let number = given.as_f64().unwrap_or(0.0);
            if known.is_f64() {
                // Within single precision, which some of them are held in.
                let most = f64::from(f32::MAX);
                *known = number_of(number.clamp(-most, most));
            } else if let Some(whole) = given.as_u64() {
                // Counts and seeds: 32 bits everywhere, on the web too.
                *known = whole.min(u64::from(u32::MAX)).into();
            } else {
                // Under zero, or written with a point. `as` ends at both ends.
                *known = (number.round() as u32).into();
            }
        }
        _ => {}
    }
    words
}

/// `machine_room` as the configs spell their words: `MachineRoom`.
fn as_a_name(word: &str) -> String {
    word.split('_')
        .flat_map(|part| {
            let mut letters = part.chars();
            let first = letters.next().into_iter().flat_map(char::to_uppercase);
            first.chain(letters).collect::<Vec<_>>()
        })
        .collect()
}

fn number_of(number: f64) -> serde_json::Number {
    serde_json::Number::from_f64(number).unwrap_or_else(|| 0.into())
}

/// Every number with a point to four places.
fn round(value: &mut Value) {
    match value {
        Value::Object(map) => map.values_mut().for_each(round),
        Value::Array(list) => list.iter_mut().for_each(round),
        Value::Number(n) if n.is_f64() => {
            let exact = n.as_f64().unwrap_or(0.0);
            // `+ 0.0` turns the zero under nought into the plain one.
            *n = number_of((exact * 1.0e4).round() / 1.0e4 + 0.0);
        }
        _ => {}
    }
}

/// `value` as text, its kind first and then by name.  Written out here because
/// the order of a `serde_json` map hangs on a feature that any other crate of
/// the build may switch on.
fn write(value: &Value, text: &mut String) {
    let list =
        |items: Vec<(Option<&String>, &Value)>, [open, close]: [char; 2], text: &mut String| {
            text.push(open);
            for (at, (name, item)) in items.into_iter().enumerate() {
                if at > 0 {
                    text.push(',');
                }
                if let Some(name) = name {
                    text.push('"');
                    text.push_str(name);
                    text.push_str("\":");
                }
                write(item, text);
            }
            text.push(close);
        };
    match value {
        Value::Object(map) => list(by_name(map), ['{', '}'], text),
        Value::Array(items) => list(items.iter().map(|i| (None, i)).collect(), ['[', ']'], text),
        plain => text.push_str(&plain.to_string()),
    }
}

fn by_name(map: &Map<String, Value>) -> Vec<(Option<&String>, &Value)> {
    let mut items: Vec<_> = map.iter().map(|(name, item)| (Some(name), item)).collect();
    items.sort_by_key(|(name, _)| (*name != Some(&"kind".to_owned()), *name));
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        foliage::FoliageConfig,
        panel::{PanelConfig, PanelStyle},
        unlisted::presets,
    };

    fn read(text: &str) -> Result<Unlisted, AddressError> {
        Unlisted::from_address(&format!("{TEXTURE_ADDRESS}#{text}"))
    }

    fn panel(text: &str) -> PanelConfig {
        match read(text) {
            Ok(Unlisted::Panel(config)) => config,
            other => panic!("{text}: {other:?}"),
        }
    }

    #[test]
    fn every_preset_comes_back_from_its_address() {
        for (name, kind) in presets() {
            let address = kind.to_address();
            assert!(is_texture_address(&address), "{name}");
            let back = Unlisted::from_address(&address).expect(name);
            assert_eq!(back, kind, "{name}");
            assert_eq!(back.to_address(), address, "{name}");
            assert_eq!(back.fingerprint(), kind.fingerprint(), "{name}");
        }
    }

    #[test]
    fn an_unknown_kind_is_an_error_and_other_text_too() {
        assert_eq!(
            read(r#"{"kind":"clouds","leaves":3}"#),
            Err(AddressError::UnknownKind("clouds".into()))
        );
        assert_eq!(
            read(r#"{"kind":"Foliage"}"#),
            Err(AddressError::UnknownKind("Foliage".into()))
        );
        let deep = "[".repeat(1500);
        for text in [
            "",
            "{}",
            "[]",
            "null",
            r#"{"kind":7}"#,
            r#"{"kind":"foliage""#,
            "é",
            &deep,
        ] {
            assert_eq!(read(text), Err(AddressError::Unreadable), "{text}");
        }
        let long = format!(
            r#"{{"kind":"foliage","note":"{}"}}"#,
            "x".repeat(MAX_ADDRESS_BYTES)
        );
        assert_eq!(read(&long), Err(AddressError::Unreadable));
        for (address, why) in [
            ("https://example.org/a.png", AddressError::Elsewhere),
            (
                "https://words.invalid/?face=plain#Hello",
                AddressError::Elsewhere,
            ),
            ("", AddressError::Elsewhere),
            (TEXTURE_ADDRESS, AddressError::Unreadable),
        ] {
            assert_eq!(Unlisted::from_address(address), Err(why), "{address}");
        }
    }

    #[test]
    fn unknown_settings_are_passed_over_and_missing_ones_have_their_default() {
        let bare = read(r#"{"kind":"foliage"}"#);
        assert_eq!(bare, Ok(Unlisted::Foliage(FoliageConfig::default())));
        assert_eq!(
            read(r#"{"kind":"foliage","dew":{"drops":[1,2]},"v":2}"#),
            bare
        );

        // One that is not of its type costs nothing but itself.
        let config = panel(
            r#"{"kind":"panel","across":5,"down":"many","style":"Submarine","rivets":"no",
                "color_panel":[0.1,0.2],"color_seam":[0.1,null,0.3],"weathering":7}"#,
        );
        let usual = PanelConfig::default();
        assert_eq!(config.across, 5);
        assert_eq!(config.color_seam, [0.1, usual.color_seam[1], 0.3]);
        assert_eq!(
            config,
            PanelConfig {
                across: 5,
                color_seam: config.color_seam,
                ..usual
            }
        );
        // Small letters are the kinds' own spelling, so words may have them too.
        for word in ["Tech", "tech"] {
            let text = format!(r#"{{"kind":"panel","style":"{word}"}}"#);
            assert_eq!(panel(&text).style, PanelStyle::Tech, "{word}");
        }
        assert_eq!(as_a_name("machine_room"), "MachineRoom");
    }

    #[test]
    fn numbers_from_outside_are_brought_within_their_ranges() {
        let config = panel(
            r#"{"kind":"panel","seed":-1,"across":-3,"down":1e30,"ribs":7.6,"stripes":99999999999,
                "seam":1e30,"hazard":-1e30,"metallic":1e300,"color_panel":[-4,1e30,0.5],
                "weathering":{"streaks":{"amount":1e30}}}"#,
        );
        assert_eq!((config.seed, config.across, config.down), (0, 1, 12));
        assert_eq!((config.ribs, config.stripes), (8, 32));
        assert_eq!(
            (config.seam, config.hazard, config.metallic),
            (0.1, 0.0, 1.0)
        );
        assert_eq!(config.color_panel, [0.0, 1.0, 0.5]);
        assert_eq!(config.weathering.streaks.amount, 1.0);
        // What is no number in JSON either: the text is not read, or the
        // setting is passed over.
        for text in [
            r#"{"kind":"panel","seam":NaN}"#,
            r#"{"kind":"panel","seam":1e999}"#,
        ] {
            assert_eq!(read(text), Err(AddressError::Unreadable), "{text}");
        }
        assert_eq!(
            panel(r#"{"kind":"panel","seam":null}"#),
            PanelConfig::default()
        );

        // One made in the program with a NaN can be written, and read again.
        let odd = Unlisted::Panel(PanelConfig {
            seam: f64::NAN,
            roughness: f32::INFINITY,
            ..PanelConfig::default()
        });
        let back = Unlisted::from_address(&odd.to_address()).expect("reads");
        assert!(matches!(back, Unlisted::Panel(c) if c.seam == 0.0 && c.roughness == 1.0));
    }

    #[test]
    fn equal_textures_have_equal_addresses() {
        let texts = [
            r#"{"kind":"foliage","leaves":24,"accent":0,"hang":0.3}"#,
            r#"{"hang":0.30000001,"accent":-0.0,"leaves":24.0,"kind":"foliage"}"#,
            r#"{"kind":"foliage","accent":-7,"leaves":2.4e1,"hang":3e-1,"dew":true}"#,
        ];
        let kinds = texts.map(|text| read(text).expect(text));
        for kind in &kinds {
            assert_eq!(kind.to_address(), kinds[0].to_address());
            assert_eq!(kind.fingerprint(), kinds[0].fingerprint());
        }
        // The very text, or worlds saved by one version would bake twice beside
        // those of the next.
        assert_eq!(
            Unlisted::Foliage(FoliageConfig::default()).to_address(),
            "https://texture.invalid/#{\"kind\":\"foliage\",\"accent\":0.16,\
             \"color_accent\":[0.145,0.25,0.054],\"color_deep\":[0.01,0.022,0.008],\
             \"color_leaf\":[0.06,0.142,0.031],\"cover\":1.0,\"fingers\":1,\"hang\":0.15,\
             \"leaf_width\":0.62,\"leaves\":20.0,\"normal_strength\":3.0,\"seed\":3}"
        );
    }

    /// Every number as long as four places and its range let it be, every word
    /// the longest there is.
    #[test]
    fn the_longest_address_is_short_enough() {
        fn lengthen(value: &mut Value) {
            match value {
                Value::Object(map) => map.values_mut().for_each(lengthen),
                Value::Array(list) => list.iter_mut().for_each(lengthen),
                Value::Bool(b) => *b = false,
                // 0.8765 would do for most; the widest range ends at 64.
                Value::Number(n) if n.is_f64() => *n = number_of(63.8765),
                Value::Number(n) => *n = u32::MAX.into(),
                _ => {}
            }
        }
        for kind in Unlisted::all_defaults() {
            let mut value = settings(&kind);
            lengthen(&mut value);
            if kind.label() == "Panel" {
                value["style"] = "Container".into();
            }
            // Unclamped, so longer than any that can be written.
            let mut text = format!("{TEXTURE_ADDRESS}#");
            write(&value, &mut text);
            assert!(
                text.len() < MAX_ADDRESS_BYTES,
                "{}: {} bytes",
                kind.label(),
                text.len()
            );
        }
    }
}
