pub mod chunker;
pub mod store;

use anyhow::{bail, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use std::path::Path;
use std::time::Instant;

use crate::config::{IndexConfig, CHUNK_TOKEN_LIMIT};
use crate::embed::model::Embedder;
use store::{
    compute_incremental_plan, discover_markdown_files, file_mtime, FileHashes, IndexEntry,
    SearchIndex,
};

pub fn run_index(root: &Path, full: bool) -> Result<()> {
    let start = Instant::now();
    let sem_dir = root.join(".sem");
    std::fs::create_dir_all(&sem_dir).context("Failed to create .sem directory")?;

    let current_config = IndexConfig::default();

    // Check for config mismatch.
    if sem_dir.join("config.json").exists() {
        let existing = IndexConfig::load(&sem_dir)?;
        if existing != current_config && !full {
            bail!(
                "Index config has changed. Run `sem index --full` to rebuild.\n\
                 Current: {:?}\n\
                 Stored:  {:?}",
                current_config,
                existing
            );
        }
    }

    // Load the embedding model.
    let model_start = Instant::now();
    let embedder = Embedder::load()?;
    eprintln!("Model loaded. [{:.2}s]", model_start.elapsed().as_secs_f64());

    // Discover files.
    let files = discover_markdown_files(root)?;
    eprintln!("Found {} .md files.", files.len());

    if files.is_empty() {
        current_config.save(&sem_dir)?;
        SearchIndex::default().save(&sem_dir)?;
        FileHashes::default().save(&sem_dir)?;
        return Ok(());
    }

    let (changed, deleted_count, unchanged_count, mut index) = if full {
        (files.clone(), 0usize, 0usize, SearchIndex::default())
    } else {
        let old_hashes = FileHashes::load(&sem_dir)?;
        let mut index = SearchIndex::load(&sem_dir)?;
        let plan = compute_incremental_plan(root, &files, &old_hashes)?;

        // Remove entries for changed/deleted files.
        let remove_set: std::collections::HashSet<&str> = plan
            .changed
            .iter()
            .map(|p| {
                p.strip_prefix(root)
                    .unwrap_or(p)
                    .to_str()
                    .unwrap_or("")
            })
            .chain(plan.deleted.iter().map(|s| s.as_str()))
            .collect();

        index.entries.retain(|e| !remove_set.contains(e.path.as_str()));

        let deleted_count = plan.deleted.len();
        let unchanged_count = plan.unchanged.len();

        if !plan.deleted.is_empty() {
            eprintln!("Removed {} deleted files from index.", plan.deleted.len());
        }
        if unchanged_count > 0 {
            eprintln!("Skipping {} unchanged files.", unchanged_count);
        }

        (plan.changed, deleted_count, unchanged_count, index)
    };

    let new_count = changed.len();
    if new_count == 0 {
        eprintln!(
            "Index is up to date ({} files, {} chunks). [{:.2}s]",
            unchanged_count,
            index.entries.len(),
            start.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // Chunking phase.
    eprintln!("Chunking {} files...", new_count);
    let chunk_start = Instant::now();

    let tokenizer = embedder.tokenizer();
    let mut new_hashes = FileHashes::load(&sem_dir).unwrap_or_default();
    let mut all_new_entries: Vec<(IndexEntry, String, u64)> = Vec::new();

    for file in &changed {
        let rel = file
            .strip_prefix(root)
            .unwrap_or(file)
            .to_string_lossy()
            .to_string();

        let content = std::fs::read_to_string(file)
            .with_context(|| format!("Failed to read {}", file.display()))?;

        let chunks = chunker::chunk_markdown(&content, tokenizer, CHUNK_TOKEN_LIMIT);
        let mtime = file_mtime(file)?;
        let num_chunks = chunks.len();

        for chunk in chunks {
            let text = if let Some(ref heading) = chunk.heading {
                format!("{}\n\n{}", heading, chunk.text)
            } else {
                chunk.text
            };

            all_new_entries.push((
                IndexEntry {
                    path: rel.clone(),
                    text,
                    heading: chunk.heading,
                    embedding: Vec::new(),
                },
                rel.clone(),
                mtime,
            ));
        }

        if num_chunks > 1 {
            eprintln!("  {} → {} chunks", rel, num_chunks);
        }
    }

    let total_chunks = all_new_entries.len();
    eprintln!(
        "Chunked {} files → {} chunks. [{:.2}s]",
        new_count,
        total_chunks,
        chunk_start.elapsed().as_secs_f64()
    );

    // Embedding phase.
    let batch_size = 32;
    let embed_start = Instant::now();

    let pb = ProgressBar::new(total_chunks as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("Embedding [{elapsed_precise}] {bar:40.cyan/dim} {pos}/{len} chunks ({per_sec})")
            .unwrap(),
    );

    for batch_start in (0..total_chunks).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(total_chunks);
        let texts: Vec<&str> = all_new_entries[batch_start..batch_end]
            .iter()
            .map(|(e, _, _)| e.text.as_str())
            .collect();

        let embeddings = embedder.embed_batch(&texts)?;

        for (i, embedding) in embeddings.into_iter().enumerate() {
            all_new_entries[batch_start + i].0.embedding = embedding;
        }

        pb.inc((batch_end - batch_start) as u64);
    }

    pb.finish_and_clear();
    eprintln!(
        "Embedded {} chunks. [{:.2}s]",
        total_chunks,
        embed_start.elapsed().as_secs_f64()
    );

    // Update hashes and index.
    for (entry, rel, mtime) in all_new_entries {
        new_hashes.files.insert(rel, mtime);
        index.entries.push(entry);
    }

    // Remove deleted files from hashes.
    if !full {
        let old_hashes = FileHashes::load(&sem_dir).unwrap_or_default();
        let current_rel: std::collections::HashSet<String> = files
            .iter()
            .map(|f| {
                f.strip_prefix(root)
                    .unwrap_or(f)
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        for key in old_hashes.files.keys() {
            if !current_rel.contains(key) {
                new_hashes.files.remove(key);
            }
        }
    }

    // Save everything.
    let save_start = Instant::now();
    index.save(&sem_dir)?;
    new_hashes.save(&sem_dir)?;
    current_config.save(&sem_dir)?;
    eprintln!("Index saved. [{:.2}s]", save_start.elapsed().as_secs_f64());

    let elapsed = start.elapsed();
    eprintln!(
        "\nDone. {} files ({} new/updated, {} removed, {} unchanged). {} total chunks. [{:.2}s total]",
        files.len(),
        new_count,
        deleted_count,
        unchanged_count,
        index.entries.len(),
        elapsed.as_secs_f64()
    );

    Ok(())
}
