use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer;

const MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";

pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl Embedder {
    pub fn load() -> Result<Self> {
        let device = Device::Cpu;
        let api = Api::new().context("Failed to initialize HuggingFace Hub API")?;
        let repo = api.repo(Repo::new(MODEL_ID.to_string(), RepoType::Model));

        eprintln!("Loading model {}...", MODEL_ID);

        eprintln!("  Fetching config...");
        let config_path = repo
            .get("config.json")
            .context("Failed to download config.json")?;
        eprintln!("  Fetching tokenizer...");
        let tokenizer_path = repo
            .get("tokenizer.json")
            .context("Failed to download tokenizer.json")?;
        eprintln!("  Fetching weights...");
        let weights_path = repo
            .get("model.safetensors")
            .context("Failed to download model weights")?;

        eprintln!("  Building model...");
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(&config_path).context("Failed to read config.json")?,
        )
        .context("Failed to parse config.json")?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], candle_core::DType::F32, &device)
                .context("Failed to load model weights")?
        };

        let model = BertModel::load(vb, &config).context("Failed to build model")?;

        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    /// Embed a single text and return the normalized embedding vector.
    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let results = self.embed_batch(&[text])?;
        Ok(results.into_iter().next().unwrap())
    }

    /// Embed a batch of texts and return normalized embedding vectors.
    pub fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;

        let max_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);

        let mut all_input_ids = Vec::new();
        let mut all_attention_mask = Vec::new();
        let mut all_token_type_ids = Vec::new();

        for encoding in &encodings {
            let ids = encoding.get_ids();
            let mask = encoding.get_attention_mask();
            let type_ids = encoding.get_type_ids();

            let mut padded_ids = ids.to_vec();
            let mut padded_mask = mask.to_vec();
            let mut padded_type_ids = type_ids.to_vec();

            padded_ids.resize(max_len, 0);
            padded_mask.resize(max_len, 0);
            padded_type_ids.resize(max_len, 0);

            all_input_ids.extend(padded_ids);
            all_attention_mask.extend(padded_mask);
            all_token_type_ids.extend(padded_type_ids);
        }

        let batch_size = encodings.len();

        let input_ids = Tensor::from_vec(all_input_ids, (batch_size, max_len), &self.device)?;
        let attention_mask =
            Tensor::from_vec(all_attention_mask, (batch_size, max_len), &self.device)?;
        let token_type_ids =
            Tensor::from_vec(all_token_type_ids, (batch_size, max_len), &self.device)?;

        let embeddings = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;

        // Mean pooling: average token embeddings, masked by attention
        let attention_mask_f32 = attention_mask.to_dtype(candle_core::DType::F32)?;
        let mask_expanded = attention_mask_f32.unsqueeze(2)?; // (batch, seq, 1)

        let masked = embeddings.broadcast_mul(&mask_expanded)?;
        let summed = masked.sum(1)?; // (batch, hidden)
        let counts = mask_expanded.sum(1)?; // (batch, 1)
        let mean_pooled = summed.broadcast_div(&counts)?;

        // L2 normalize
        let norms = mean_pooled
            .sqr()?
            .sum_keepdim(1)?
            .sqrt()?;
        let normalized = mean_pooled.broadcast_div(&norms)?;

        // Extract as Vec<Vec<f32>>
        let mut results = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let vec = normalized.get(i)?.to_vec1::<f32>()?;
            results.push(vec);
        }

        Ok(results)
    }

    /// Returns the embedding dimensionality (384 for MiniLM-L6-v2).
    pub fn dim(&self) -> usize {
        384
    }

    /// Borrow the tokenizer for chunk token counting.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
}
