//! Build script validating `data/gamedb.toml` and generating a sorted static lookup table
//! (`gamedb_generated.rs`) for zero-allocation binary-search lookup inside `no_std` `psx-core`.

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

#[derive(Default)]
struct RawGame {
    serials: Vec<String>,
    title: Option<String>,
    disable_cd_speedup_on_xa_str: bool,
    vram_readback_mode: Option<String>,
    force_mask_bit: bool,
    disable_widescreen_hack: bool,
    disable_pgxp_2d: bool,
    default_controller: Option<String>,
    libcrypt_pal: bool,
    cpu_overclock_pct: Option<u16>,
    line: usize,
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn parse_string(val: &str, line_no: usize) -> String {
    let trimmed = val.trim();
    assert!(
        trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"'),
        "gamedb.toml:{line_no}: expected quoted string, got `{trimmed}`"
    );
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                other => panic!("gamedb.toml:{line_no}: unsupported escape sequence `\\{other:?}`"),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_string_array(val: &str, line_no: usize) -> Vec<String> {
    let trimmed = val.trim();
    assert!(
        trimmed.starts_with('[') && trimmed.ends_with(']'),
        "gamedb.toml:{line_no}: expected array `[...]`, got `{trimmed}`"
    );
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| parse_string(item, line_no))
        .collect()
}

fn parse_bool(val: &str, line_no: usize) -> bool {
    match val.trim() {
        "true" => true,
        "false" => false,
        other => panic!("gamedb.toml:{line_no}: expected bool, got `{other}`"),
    }
}

fn validate_serial(serial: &str, line_no: usize) {
    let bytes = serial.as_bytes();
    assert!(
        bytes.len() == 10
            && bytes[0..4].iter().all(u8::is_ascii_uppercase)
            && bytes[4] == b'-'
            && bytes[5..10].iter().all(u8::is_ascii_digit),
        "gamedb.toml:{line_no}: invalid PS1 serial `{serial}` (expected `XXXX-00000`)"
    );
}

fn rust_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let toml_path = manifest_dir.join("data").join("gamedb.toml");
    println!("cargo:rerun-if-changed={}", toml_path.display());

    let contents = fs::read_to_string(&toml_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", toml_path.display()));

    let mut games: Vec<RawGame> = Vec::new();
    let mut current: Option<RawGame> = None;

    for (idx, raw_line) in contents.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[game]]" {
            if let Some(prev) = current.take() {
                games.push(prev);
            }
            current = Some(RawGame {
                line: line_no,
                ..RawGame::default()
            });
            continue;
        }
        let game = current
            .as_mut()
            .unwrap_or_else(|| panic!("gamedb.toml:{line_no}: key-value before `[[game]]`"));
        let (key, val) = line
            .split_once('=')
            .unwrap_or_else(|| panic!("gamedb.toml:{line_no}: expected `key = value`"));
        let key = key.trim();
        let val = val.trim();

        match key {
            "serials" => game.serials = parse_string_array(val, line_no),
            "title" => game.title = Some(parse_string(val, line_no)),
            "disable_cd_speedup_on_xa_str" => {
                game.disable_cd_speedup_on_xa_str = parse_bool(val, line_no);
            }
            "vram_readback_mode" => game.vram_readback_mode = Some(parse_string(val, line_no)),
            "force_mask_bit" => game.force_mask_bit = parse_bool(val, line_no),
            "disable_widescreen_hack" => game.disable_widescreen_hack = parse_bool(val, line_no),
            "disable_pgxp_2d" => game.disable_pgxp_2d = parse_bool(val, line_no),
            "default_controller" => game.default_controller = Some(parse_string(val, line_no)),
            "libcrypt_pal" => game.libcrypt_pal = parse_bool(val, line_no),
            "cpu_overclock_pct" => {
                let pct: u16 = val.parse().unwrap_or_else(|_| {
                    panic!("gamedb.toml:{line_no}: invalid u16 `cpu_overclock_pct` = `{val}`")
                });
                assert!(
                    (100..=500).contains(&pct),
                    "gamedb.toml:{line_no}: `cpu_overclock_pct` must be in 100..=500, got {pct}"
                );
                game.cpu_overclock_pct = Some(pct);
            }
            other => panic!("gamedb.toml:{line_no}: unknown key `{other}`"),
        }
    }
    if let Some(last) = current.take() {
        games.push(last);
    }

    let mut by_serial: BTreeMap<String, String> = BTreeMap::new();
    for game in &games {
        assert!(
            !game.serials.is_empty(),
            "gamedb.toml:{}: `[[game]]` missing non-empty `serials`",
            game.line
        );
        let title = game.title.as_deref().unwrap_or_else(|| {
            panic!("gamedb.toml:{}: `[[game]]` missing `title`", game.line);
        });
        let readback_expr = match game.vram_readback_mode.as_deref().unwrap_or("Default") {
            "Default" => "VramReadbackMode::Default",
            "Fast" => "VramReadbackMode::Fast",
            "AccurateCompute" => "VramReadbackMode::AccurateCompute",
            "Disabled" => "VramReadbackMode::Disabled",
            other => panic!(
                "gamedb.toml:{}: invalid `vram_readback_mode` `{other}`",
                game.line
            ),
        };
        let controller_expr = match game.default_controller.as_deref() {
            None => "None",
            Some("Digital") => "Some(ControllerKind::Digital)",
            Some("DualShock") => "Some(ControllerKind::DualShock)",
            Some(other) => panic!(
                "gamedb.toml:{}: invalid `default_controller` `{other}`",
                game.line
            ),
        };
        let oc_expr = match game.cpu_overclock_pct {
            None => String::from("None"),
            Some(pct) => format!("Some({pct})"),
        };

        for serial in &game.serials {
            validate_serial(serial, game.line);
            let mut item = String::new();
            writeln!(item, "    GameDbEntry {{").unwrap();
            writeln!(item, "        serial: {},", rust_escape(serial)).unwrap();
            writeln!(item, "        title: {},", rust_escape(title)).unwrap();
            writeln!(
                item,
                "        disable_cd_speedup_on_xa_str: {},",
                game.disable_cd_speedup_on_xa_str
            )
            .unwrap();
            writeln!(item, "        vram_readback_mode: {readback_expr},").unwrap();
            writeln!(item, "        force_mask_bit: {},", game.force_mask_bit).unwrap();
            writeln!(
                item,
                "        disable_widescreen_hack: {},",
                game.disable_widescreen_hack
            )
            .unwrap();
            writeln!(item, "        disable_pgxp_2d: {},", game.disable_pgxp_2d).unwrap();
            writeln!(item, "        default_controller: {controller_expr},").unwrap();
            writeln!(item, "        libcrypt_pal: {},", game.libcrypt_pal).unwrap();
            writeln!(item, "        cpu_overclock_pct: {oc_expr},").unwrap();
            write!(item, "    }},").unwrap();

            assert!(
                by_serial.insert(serial.clone(), item).is_none(),
                "gamedb.toml:{}: duplicate serial `{serial}`",
                game.line
            );
        }
    }

    let mut generated = String::new();
    writeln!(
        generated,
        "// @generated by crates/psx-core/build.rs from data/gamedb.toml — DO NOT EDIT."
    )
    .unwrap();
    writeln!(generated, "pub static GAMEDB: &[GameDbEntry] = &[").unwrap();
    for entry_code in by_serial.values() {
        writeln!(generated, "{entry_code}").unwrap();
    }
    writeln!(generated, "];").unwrap();

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    fs::write(out_dir.join("gamedb_generated.rs"), generated)
        .expect("failed to write gamedb_generated.rs");
}
