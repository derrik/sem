mod cli;
mod config;
mod embed;
mod index;
mod search;

use anyhow::Result;
use clap::Parser;
use cli::{Cli, Command};
use search::OutputMode;

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Some(Command::Index { full }) => {
            let root = std::env::current_dir()?;
            index::run_index(&root, full)?;
        }
        Some(Command::Status) => {
            cmd_status()?;
        }
        Some(Command::Search { ref queries }) => {
            let mode = output_mode(&cli);
            search::run_search(queries, cli.num_results, mode)?;
        }
        None => {
            let queries = if cli.queries.is_empty() {
                let stdin = std::io::read_to_string(std::io::stdin())?;
                let q: Vec<String> = stdin
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect();
                if q.is_empty() {
                    eprintln!("Usage: sem <query> or sem search <query>");
                    std::process::exit(1);
                }
                q
            } else {
                cli.queries.clone()
            };
            let mode = output_mode(&cli);
            search::run_search(&queries, cli.num_results, mode)?;
        }
    }

    Ok(())
}

fn output_mode(cli: &Cli) -> OutputMode {
    if cli.json {
        OutputMode::Json
    } else if cli.jsonl {
        OutputMode::Jsonl
    } else if cli.paths_only {
        OutputMode::PathsOnly
    } else {
        OutputMode::Plain
    }
}

fn cmd_status() -> Result<()> {
    let cwd = std::env::current_dir()?;

    match config::find_sem_dir(&cwd) {
        None => {
            println!("No index found. Run `sem index` to build one.");
        }
        Some(sem_dir) => {
            // Config
            match config::IndexConfig::load(&sem_dir) {
                Ok(cfg) => {
                    println!("Model:          {}", cfg.model_name);
                    println!("Schema version: {}", cfg.schema_version);
                    println!("Chunk limit:    {} tokens", cfg.chunk_token_limit);
                    if !cfg.matches_current() {
                        println!("WARNING: config mismatch — run `sem index --full` to rebuild.");
                    }
                }
                Err(_) => {
                    println!("Config:         missing or corrupt");
                }
            }

            // Index
            let index_path = sem_dir.join("index.bin");
            if index_path.exists() {
                let index = index::store::SearchIndex::load(&sem_dir)?;
                let file_count: std::collections::HashSet<&str> = index
                    .entries
                    .iter()
                    .map(|e| e.path.as_str())
                    .collect();

                println!("Files indexed:  {}", file_count.len());
                println!("Total chunks:   {}", index.entries.len());

                let meta = std::fs::metadata(&index_path)?;
                let size = meta.len();
                println!("Index size:     {}", format_bytes(size));

                if let Ok(modified) = meta.modified() {
                    let age = std::time::SystemTime::now()
                        .duration_since(modified)
                        .unwrap_or_default();
                    let hours = age.as_secs() / 3600;
                    if hours < 24 {
                        println!("Index age:      {} hours", hours);
                    } else {
                        println!("Index age:      {} days", hours / 24);
                    }
                }
            } else {
                println!("Index:          not built yet");
            }

            println!("Index location: {}", sem_dir.display());
        }
    }

    Ok(())
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{} B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}
