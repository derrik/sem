use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::config::{find_sem_dir, IndexConfig};
use crate::embed::model::Embedder;
use crate::index::store::SearchIndex;

const STALENESS_DAYS: u64 = 3;

#[derive(Debug, Serialize)]
pub struct SearchResult {
    pub query: String,
    pub path: String,
    pub rank: usize,
    pub score: f32,
    pub text: String,
}

pub enum OutputMode {
    Plain,
    Json,
    Jsonl,
    PathsOnly,
}

pub fn run_search(
    queries: &[String],
    num_results: usize,
    output_mode: OutputMode,
) -> Result<()> {
    let start = Instant::now();
    let cwd = std::env::current_dir()?;
    let sem_dir = find_sem_dir(&cwd).ok_or_else(|| {
        anyhow::anyhow!("No index found. Run `sem index` to build one.")
    })?;

    // Check config.
    let config = IndexConfig::load(&sem_dir)?;
    if !config.matches_current() {
        bail!(
            "Index was built with different settings. Run `sem index --full` to rebuild."
        );
    }

    // Check staleness.
    check_staleness(&sem_dir)?;

    // Load index.
    let index = SearchIndex::load(&sem_dir)?;
    if index.entries.is_empty() {
        eprintln!("Index is empty. Run `sem index` to populate it.");
        return Ok(());
    }

    // Load model for query embedding.
    let embedder = Embedder::load()?;

    // Embed all queries in a batch.
    let query_refs: Vec<&str> = queries.iter().map(|q| q.as_str()).collect();
    let query_embeddings = embedder.embed_batch(&query_refs)?;

    // Collect all results.
    let mut all_results: Vec<SearchResult> = Vec::new();

    for (qi, query_embedding) in query_embeddings.iter().enumerate() {
        let mut scored: Vec<(usize, f32)> = index
            .entries
            .iter()
            .enumerate()
            .map(|(i, entry)| (i, cosine_similarity(query_embedding, &entry.embedding)))
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(num_results);

        for (rank, (idx, score)) in scored.into_iter().enumerate() {
            let entry = &index.entries[idx];
            all_results.push(SearchResult {
                query: queries[qi].clone(),
                path: entry.path.clone(),
                rank: rank + 1,
                score,
                text: entry.text.clone(),
            });
        }
    }

    let elapsed = start.elapsed();

    // Log usage (best-effort, never fails the search).
    log_usage(&sem_dir, &all_results, elapsed.as_secs_f64());

    // Output.
    match output_mode {
        OutputMode::Plain => {
            print_plain(&all_results, queries.len() > 1);
            eprintln!("[{:.2}s]", elapsed.as_secs_f64());
        }
        OutputMode::Json => {
            println!("{}", serde_json::to_string_pretty(&all_results)?);
            eprintln!("[{:.2}s]", elapsed.as_secs_f64());
        }
        OutputMode::Jsonl => {
            for result in &all_results {
                println!("{}", serde_json::to_string(result)?);
            }
            eprintln!("[{:.2}s]", elapsed.as_secs_f64());
        }
        OutputMode::PathsOnly => {
            let mut seen = HashSet::new();
            for result in &all_results {
                if seen.insert(result.path.clone()) {
                    println!("{}", result.path);
                }
            }
            eprintln!("[{:.2}s]", elapsed.as_secs_f64());
        }
    }

    Ok(())
}

fn print_plain(results: &[SearchResult], multi_query: bool) {
    let mut current_query: Option<&str> = None;

    for result in results {
        if multi_query {
            if current_query != Some(&result.query) {
                if current_query.is_some() {
                    println!();
                }
                println!("Query: {}", result.query);
                println!("{}", "-".repeat(40));
                current_query = Some(&result.query);
            }
        }

        println!(
            "{}. {} (score: {:.4})",
            result.rank, result.path, result.score
        );

        // Show a preview of the text (first 200 chars).
        let preview: String = result.text.chars().take(200).collect();
        let preview = preview.replace('\n', " ");
        println!("   {}", preview.trim());
        println!();
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    // Vectors are already L2-normalized, so dot product = cosine similarity.
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[derive(Serialize)]
struct UsageEntry {
    timestamp: String,
    query: String,
    result_count: usize,
    top_score: f32,
    mean_score: f32,
    elapsed_secs: f64,
}

fn log_usage(sem_dir: &Path, results: &[SearchResult], elapsed_secs: f64) {
    // Group results by query and log one entry per query.
    let mut current_query: Option<&str> = None;
    let mut batch: Vec<&SearchResult> = Vec::new();

    let flush = |batch: &[&SearchResult], sem_dir: &Path, elapsed: f64| {
        if batch.is_empty() {
            return;
        }
        let scores: Vec<f32> = batch.iter().map(|r| r.score).collect();
        let top_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mean_score = scores.iter().sum::<f32>() / scores.len() as f32;

        let entry = UsageEntry {
            timestamp: format_iso8601(SystemTime::now()),
            query: batch[0].query.clone(),
            result_count: batch.len(),
            top_score,
            mean_score,
            elapsed_secs: elapsed,
        };

        if let Ok(line) = serde_json::to_string(&entry) {
            let log_path = sem_dir.join("usage.log");
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let _ = writeln!(f, "{}", line);
            }
        }
    };

    for result in results {
        if current_query != Some(&result.query) {
            flush(&batch, sem_dir, elapsed_secs);
            batch.clear();
            current_query = Some(&result.query);
        }
        batch.push(result);
    }
    flush(&batch, sem_dir, elapsed_secs);
}

fn format_iso8601(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs();
    // Break epoch seconds into date/time components.
    let days = secs / 86400;
    let time_of_day = secs % 86400;
    let hours = time_of_day / 3600;
    let minutes = (time_of_day % 3600) / 60;
    let seconds = time_of_day % 60;

    // Convert days since epoch to Y-M-D (civil calendar).
    // Algorithm from Howard Hinnant's date library.
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y, m, d, hours, minutes, seconds
    )
}

fn check_staleness(sem_dir: &Path) -> Result<()> {
    let index_path = sem_dir.join("index.bin");
    if !index_path.exists() {
        return Ok(());
    }

    let meta = std::fs::metadata(&index_path)?;
    let modified = meta.modified()?;
    let age = SystemTime::now()
        .duration_since(modified)
        .unwrap_or_default();

    let days = age.as_secs() / 86400;
    if days >= STALENESS_DAYS {
        eprintln!(
            "warning: index is {} days old. Run `sem index` to update.",
            days
        );
    }

    Ok(())
}
