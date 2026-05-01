use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// A single indexed chunk with its embedding.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct IndexEntry {
    /// Relative path to the source file.
    pub path: String,
    /// The chunk text.
    pub text: String,
    /// Optional heading context.
    pub heading: Option<String>,
    /// The embedding vector.
    pub embedding: Vec<f32>,
}

/// The full search index.
#[derive(Debug, Serialize, Deserialize, Default)]
pub struct SearchIndex {
    pub entries: Vec<IndexEntry>,
}

/// File metadata for incremental indexing.
#[derive(Debug, Serialize, Deserialize, Default)]
pub struct FileHashes {
    /// Map from relative path to last modified time (as seconds since epoch).
    pub files: HashMap<String, u64>,
}

impl SearchIndex {
    pub fn load(sem_dir: &Path) -> Result<Self> {
        let path = sem_dir.join("index.bin");
        if !path.exists() {
            return Ok(Self::default());
        }
        let data = std::fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))?;
        bincode::deserialize(&data).with_context(|| "Failed to deserialize index")
    }

    pub fn save(&self, sem_dir: &Path) -> Result<()> {
        let path = sem_dir.join("index.bin");
        let data = bincode::serialize(self).context("Failed to serialize index")?;
        std::fs::write(&path, data).with_context(|| format!("Failed to write {}", path.display()))
    }
}

impl FileHashes {
    pub fn load(sem_dir: &Path) -> Result<Self> {
        let path = sem_dir.join("file_hashes.json");
        if !path.exists() {
            return Ok(Self::default());
        }
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&data).with_context(|| "Failed to parse file_hashes.json")
    }

    pub fn save(&self, sem_dir: &Path) -> Result<()> {
        let path = sem_dir.join("file_hashes.json");
        let data = serde_json::to_string(self)?;
        std::fs::write(&path, data).with_context(|| format!("Failed to write {}", path.display()))
    }
}

/// Get modification time of a file as seconds since epoch.
pub fn file_mtime(path: &Path) -> Result<u64> {
    let meta = std::fs::metadata(path).with_context(|| format!("Failed to stat {}", path.display()))?;
    let modified = meta.modified().context("Failed to get mtime")?;
    Ok(modified
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs())
}

/// Discover all .md files recursively under `root`.
pub fn discover_markdown_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in walkdir::WalkDir::new(root)
        .follow_links(true)
        .into_iter()
        .filter_entry(|e| {
            // Skip hidden directories and .sem/
            let name = e.file_name().to_string_lossy();
            !name.starts_with('.')
        })
    {
        let entry = entry?;
        if entry.file_type().is_file() {
            if let Some(ext) = entry.path().extension() {
                if ext == "md" {
                    files.push(entry.into_path());
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Determine which files need re-indexing.
pub struct IncrementalPlan {
    /// Files that are new or modified.
    pub changed: Vec<PathBuf>,
    /// Relative paths of files that were deleted.
    pub deleted: Vec<String>,
    /// Files that are unchanged.
    pub unchanged: Vec<String>,
}

pub fn compute_incremental_plan(
    root: &Path,
    current_files: &[PathBuf],
    old_hashes: &FileHashes,
) -> Result<IncrementalPlan> {
    let mut changed = Vec::new();
    let mut unchanged = Vec::new();
    let mut current_rel_paths = std::collections::HashSet::new();

    for file in current_files {
        let rel = file
            .strip_prefix(root)
            .unwrap_or(file)
            .to_string_lossy()
            .to_string();
        current_rel_paths.insert(rel.clone());

        let mtime = file_mtime(file)?;
        match old_hashes.files.get(&rel) {
            Some(&old_mtime) if old_mtime == mtime => {
                unchanged.push(rel);
            }
            _ => {
                changed.push(file.clone());
            }
        }
    }

    let deleted: Vec<String> = old_hashes
        .files
        .keys()
        .filter(|k| !current_rel_paths.contains(*k))
        .cloned()
        .collect();

    Ok(IncrementalPlan {
        changed,
        deleted,
        unchanged,
    })
}
