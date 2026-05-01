use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use tokenizers::Tokenizer;

/// A chunk of text from a markdown file.
#[derive(Debug)]
pub struct Chunk {
    /// The text content of this chunk.
    pub text: String,
    /// Heading context (e.g. "## Setup") if this chunk starts with or follows a heading.
    pub heading: Option<String>,
}

/// Split a markdown file into chunks based on token count.
///
/// - Files with <= `token_limit` tokens are returned as a single chunk.
/// - Larger files are split at markdown headings (any level).
/// - If a heading-delimited section still exceeds `token_limit`, it is kept as-is
///   (we don't split mid-paragraph in v1).
pub fn chunk_markdown(content: &str, tokenizer: &Tokenizer, token_limit: usize) -> Vec<Chunk> {
    // Fast path: if the whole file fits, return it as one chunk.
    let total_tokens = count_tokens(content, tokenizer);
    if total_tokens <= token_limit {
        return vec![Chunk {
            text: content.to_string(),
            heading: None,
        }];
    }

    // Split by headings.
    let sections = split_by_headings(content);

    sections
        .into_iter()
        .filter(|chunk| !chunk.text.trim().is_empty())
        .collect()
}

/// Count tokens in a string using the model's tokenizer.
pub fn count_tokens(text: &str, tokenizer: &Tokenizer) -> usize {
    tokenizer
        .encode(text, false)
        .map(|enc| enc.get_ids().len())
        .unwrap_or(0)
}

/// Split markdown content by headings into sections.
fn split_by_headings(content: &str) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut current_text = String::new();
    let mut current_heading: Option<String> = None;
    let mut in_heading = false;
    let mut heading_text = String::new();

    let parser_with_offsets = Parser::new(content).into_offset_iter();

    for (event, range) in parser_with_offsets {
        match event {
            Event::Start(Tag::Heading { level, .. }) => {
                // A new heading starts a new section.
                if !current_text.trim().is_empty() || current_heading.is_some() {
                    chunks.push(Chunk {
                        text: current_text.trim().to_string(),
                        heading: current_heading.take(),
                    });
                    current_text = String::new();
                }
                in_heading = true;
                heading_text.clear();
                let _ = (level, range.start);
            }
            Event::End(TagEnd::Heading(_)) => {
                current_heading = Some(heading_text.trim().to_string());
                in_heading = false;
            }
            Event::Text(text) | Event::Code(text) => {
                if in_heading {
                    heading_text.push_str(&text);
                } else {
                    current_text.push_str(&text);
                    current_text.push(' ');
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if !in_heading {
                    current_text.push('\n');
                }
            }
            Event::Start(Tag::Paragraph) => {}
            Event::End(TagEnd::Paragraph) => {
                if !in_heading {
                    current_text.push('\n');
                }
            }
            Event::Start(Tag::Item) => {}
            Event::End(TagEnd::Item) => {
                if !in_heading {
                    current_text.push('\n');
                }
            }
            _ => {}
        }
    }

    // Don't forget the last section.
    if !current_text.trim().is_empty() || current_heading.is_some() {
        chunks.push(Chunk {
            text: current_text.trim().to_string(),
            heading: current_heading,
        });
    }

    // If no headings were found, return the whole file as one chunk.
    if chunks.is_empty() {
        chunks.push(Chunk {
            text: content.to_string(),
            heading: None,
        });
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> Tokenizer {
        // Use a simple whitespace-based approximation for tests.
        // In production we use the real model tokenizer.
        Tokenizer::from_pretrained("bert-base-uncased", None).unwrap()
    }

    #[test]
    fn test_small_file_single_chunk() {
        let content = "Hello world, this is a small file.";
        let tokenizer = test_tokenizer();
        let chunks = chunk_markdown(content, &tokenizer, 512);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, content);
    }

    #[test]
    fn test_heading_split() {
        let content = "# Introduction\n\nSome intro text.\n\n# Methods\n\nSome methods text.\n";
        let tokenizer = test_tokenizer();
        // Use a very small limit to force splitting.
        let chunks = chunk_markdown(content, &tokenizer, 1);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].heading, Some("Introduction".to_string()));
        assert_eq!(chunks[1].heading, Some("Methods".to_string()));
    }
}
