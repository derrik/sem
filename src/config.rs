use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_MODEL: &str = "all-MiniLM-L6-v2";
pub const CHUNK_TOKEN_LIMIT: usize = 512;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct IndexConfig {
    pub schema_version: u32,
    pub model_name: String,
    pub chunk_token_limit: usize,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            model_name: DEFAULT_MODEL.to_string(),
            chunk_token_limit: CHUNK_TOKEN_LIMIT,
        }
    }
}

impl IndexConfig {
    pub fn load(sem_dir: &Path) -> Result<Self> {
        let path = sem_dir.join("config.json");
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&data).with_context(|| "Failed to parse config.json")
    }

    pub fn save(&self, sem_dir: &Path) -> Result<()> {
        let path = sem_dir.join("config.json");
        let data = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, data).with_context(|| format!("Failed to write {}", path.display()))
    }

    pub fn matches_current(&self) -> bool {
        *self == Self::default()
    }
}

/// Walk up from `start` to find a `.sem/` directory, like git finds `.git/`.
pub fn find_sem_dir(start: &Path) -> Option<PathBuf> {
    let mut current = start.to_path_buf();
    loop {
        let candidate = current.join(".sem");
        if candidate.is_dir() {
            return Some(candidate);
        }
        if !current.pop() {
            return None;
        }
    }
}

/// Returns the global models directory: ~/.sem/models/
pub fn models_dir() -> Result<PathBuf> {
    let home = dirs_next::home_dir().context("Could not determine home directory")?;
    Ok(home.join(".sem").join("models"))
}
