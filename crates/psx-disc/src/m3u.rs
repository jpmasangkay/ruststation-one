//! `.m3u` multi-disc playlist loader supporting runtime disc swapping (`F9`).

use crate::{AsyncDiscReader, open_single_disc};
use psx_core::disc::DiscSource;
use std::path::{Path, PathBuf};

/// Hard upper bound on discs listed in a single `.m3u` playlist.
pub const MAX_PLAYLIST_DISCS: usize = 16;

/// Resolved multi-disc set (`.m3u` playlist or single-disc wrapper).
#[derive(Clone, Debug)]
pub struct DiscSet {
    paths: Vec<PathBuf>,
    current: usize,
}

impl DiscSet {
    /// Opens either a multi-disc `.m3u` playlist or wraps a single `.cue`/`.iso`/`.chd`/`.bin` path.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let is_m3u = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("m3u"));

        if !is_m3u {
            return Ok(Self {
                paths: vec![path.to_path_buf()],
                current: 0,
            });
        }

        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read M3U '{}': {e}", path.display()))?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut paths = Vec::new();

        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if paths.len() >= MAX_PLAYLIST_DISCS {
                break;
            }
            let entry = Path::new(line);
            let resolved = if entry.is_absolute() {
                entry.to_path_buf()
            } else {
                base_dir.join(entry)
            };
            paths.push(resolved);
        }

        if paths.is_empty() {
            return Err(format!(
                "M3U playlist '{}' contains no discs",
                path.display()
            ));
        }

        Ok(Self { paths, current: 0 })
    }

    #[must_use]
    pub fn disc_count(&self) -> usize {
        self.paths.len()
    }

    #[must_use]
    pub fn current_index(&self) -> usize {
        self.current
    }

    #[must_use]
    pub fn current_path(&self) -> &Path {
        &self.paths[self.current]
    }

    pub fn open_current(&self) -> Result<Box<dyn DiscSource>, String> {
        open_single_disc(&self.paths[self.current])
    }

    /// Advances to the next disc in the playlist (wrapping around) and opens it.
    pub fn cycle_next(&mut self) -> Result<(usize, Box<dyn DiscSource>), String> {
        let next = (self.current + 1) % self.paths.len();
        let disc = open_single_disc(&self.paths[next])?;
        self.current = next;
        Ok((next, disc))
    }

    /// Advances to the next disc and wraps it in `AsyncDiscReader`.
    pub fn cycle_next_async(&mut self) -> Result<(usize, Box<dyn DiscSource>), String> {
        let (idx, disc) = self.cycle_next()?;
        Ok((idx, Box::new(AsyncDiscReader::new(disc))))
    }
}
