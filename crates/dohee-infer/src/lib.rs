use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::AddBos;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
static BACKEND_MUTEX: Mutex<()> = Mutex::new(());

/// Global process-wide singleton accessor for `LlamaBackend`.
/// Guarantees that `LlamaBackend::init()` is invoked at most once per process,
/// even when accessed across multiple threads concurrently.
pub fn backend() -> Result<&'static LlamaBackend> {
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    let _guard = BACKEND_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    let mut b = LlamaBackend::init().context("Failed to initialize llama.cpp backend")?;
    b.void_logs();
    let _ = BACKEND.set(b);
    Ok(BACKEND.get().expect("Backend once_lock initialized"))
}

pub struct DoheeModel {
    pub model: LlamaModel,
}

impl DoheeModel {
    pub fn new(backend: &LlamaBackend, path: impl AsRef<Path>, gpu_layers: u32) -> Result<Self> {
        let mut model_params = LlamaModelParams::default();
        if gpu_layers > 0 {
            model_params = model_params.with_n_gpu_layers(gpu_layers);
        }

        let model = LlamaModel::load_from_file(backend, path, &model_params)
            .context("Failed to load llama model from file")?;

        Ok(Self { model })
    }

    pub fn n_vocab(&self) -> i32 {
        self.model.n_vocab()
    }

    pub fn n_ctx_train(&self) -> u32 {
        self.model.n_ctx_train()
    }

    pub fn tokenize(
        &self,
        text: &str,
        add_bos: AddBos,
    ) -> Result<Vec<llama_cpp_2::token::LlamaToken>> {
        self.model
            .str_to_token(text, add_bos)
            .context("Failed to tokenize text")
    }

    pub fn token_to_piece(
        &self,
        token: llama_cpp_2::token::LlamaToken,
        decoder: &mut encoding_rs::Decoder,
    ) -> Result<String> {
        self.model
            .token_to_piece(token, decoder, true, None)
            .context("Failed to decode token to piece")
    }

    pub fn is_eog(&self, token: llama_cpp_2::token::LlamaToken) -> bool {
        self.model.is_eog_token(token)
    }
}

pub struct InferenceSession<'a> {
    pub ctx: llama_cpp_2::context::LlamaContext<'a>,
    pub batch: LlamaBatch<'a>,
    pub n_past: i32,
    pub decoder: encoding_rs::Decoder,
}

impl<'a> InferenceSession<'a> {
    pub fn new(
        backend: &'a LlamaBackend,
        model: &'a DoheeModel,
        ctx_size: u32,
        threads: Option<i32>,
    ) -> Result<Self> {
        let mut ctx_params = LlamaContextParams::default();
        if ctx_size > 0 {
            ctx_params = ctx_params.with_n_ctx(Some(NonZeroU32::new(ctx_size).unwrap()));
            ctx_params = ctx_params.with_n_batch(ctx_size);
        }
        if let Some(t) = threads {
            ctx_params = ctx_params.with_n_threads(t);
        }

        let ctx = model
            .model
            .new_context(backend, ctx_params)
            .context("Failed to create context")?;

        let batch_size = if ctx_size > 0 { ctx_size } else { 2048 };
        let batch = LlamaBatch::new(batch_size as usize, 1);

        Ok(Self {
            ctx,
            batch,
            n_past: 0,
            decoder: encoding_rs::UTF_8.new_decoder(),
        })
    }

    pub fn advance(&mut self, model: &DoheeModel, text: &str) -> Result<()> {
        let tokens = model.tokenize(text, AddBos::Never)?;
        if tokens.is_empty() {
            return Ok(());
        }

        let chunk_size = 512;
        for chunk in tokens.chunks(chunk_size) {
            self.batch.clear();
            let last_index = (chunk.len() - 1) as i32;
            for (i, &token) in chunk.iter().enumerate() {
                let is_last = i as i32 == last_index;
                self.batch
                    .add(token, self.n_past + i as i32, &[0], is_last)?;
            }

            self.ctx
                .decode(&mut self.batch)
                .context("Failed to decode prompt batch chunk")?;

            self.n_past += chunk.len() as i32;
        }

        Ok(())
    }

    pub fn sample_next(
        &mut self,
        model: &DoheeModel,
        sampler: &mut LlamaSampler,
    ) -> Result<Option<String>> {
        let token = sampler.sample(&self.ctx, self.batch.n_tokens() - 1);
        sampler.accept(token);

        if model.is_eog(token) {
            return Ok(None);
        }

        let piece = model.token_to_piece(token, &mut self.decoder)?;

        self.batch.clear();
        self.batch.add(token, self.n_past, &[0], true)?;

        self.ctx
            .decode(&mut self.batch)
            .context("Failed to decode sampled token")?;

        self.n_past += 1;
        Ok(Some(piece))
    }
}

pub fn default_sampler(seed: u32, temperature: f32) -> LlamaSampler {
    if temperature <= 0.0 {
        LlamaSampler::chain_simple([LlamaSampler::greedy()])
    } else {
        LlamaSampler::chain_simple([
            LlamaSampler::temp(temperature),
            LlamaSampler::dist(seed),
            LlamaSampler::greedy(),
        ])
    }
}

pub fn grammar_sampler(
    model: &DoheeModel,
    seed: u32,
    temperature: f32,
    grammar_str: &str,
) -> Result<LlamaSampler> {
    let sampler = LlamaSampler::grammar(&model.model, grammar_str, "root")
        .context("Failed to construct grammar sampler")?;

    if temperature <= 0.0 {
        Ok(LlamaSampler::chain_simple([
            sampler,
            LlamaSampler::greedy(),
        ]))
    } else {
        Ok(LlamaSampler::chain_simple([
            LlamaSampler::temp(temperature),
            LlamaSampler::dist(seed),
            sampler,
            LlamaSampler::greedy(),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_concurrent_backend_init() {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    let b = backend();
                    if let Err(ref e) = b {
                        eprintln!("Backend init error: {:?}", e);
                    }
                    assert!(b.is_ok());
                    let ptr1 = b.unwrap() as *const LlamaBackend as usize;
                    ptr1
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for ptr in &results {
            assert_eq!(
                *ptr, results[0],
                "All threads must receive identical LlamaBackend reference"
            );
        }
    }
}
