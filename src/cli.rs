use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "sem", about = "Semantic search over markdown files")]
#[command(version)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Queries to search for (default action)
    pub queries: Vec<String>,

    /// Output as JSON array
    #[arg(long, global = true)]
    pub json: bool,

    /// Output as JSONL (one JSON object per line)
    #[arg(long, global = true)]
    pub jsonl: bool,

    /// Output file paths only (deduplicated)
    #[arg(long, global = true)]
    pub paths_only: bool,

    /// Number of results per query
    #[arg(short = 'n', long = "num-results", default_value = "5", global = true)]
    pub num_results: usize,
}

#[derive(Subcommand)]
pub enum Command {
    /// Build or update the search index
    Index {
        /// Force full reindex (required on config mismatch)
        #[arg(long)]
        full: bool,
    },

    /// Search indexed markdown files
    Search {
        /// Queries to search for
        queries: Vec<String>,
    },

    /// Show index status and health
    Status,
}
