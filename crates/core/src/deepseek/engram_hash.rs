//! Reconstruct the DeepSeek V4.1 Engram addresses from the original checkpoint.

use super::Model;
use anyhow::{Context, Result, anyhow, ensure};
use std::{collections::HashMap, path::Path};
use tokenizers::{
    NormalizedString, Normalizer, Tokenizer,
    normalizers::{
        Replace, Sequence, Strip, StripAccents,
        replace::ReplacePattern,
        unicode::{NFD, NFKC},
        utils::Lowercase,
    },
};

struct Bucket {
    prime: u64,
    offset: usize,
}

struct Layer {
    id: usize,
    rows: usize,
    multipliers: Vec<u64>,
    buckets: Vec<Bucket>,
}

pub struct EngramHash {
    token_map: Vec<u32>,
    pad: u32,
    heads: usize,
    order: usize,
    layers: Vec<Layer>,
}

impl EngramHash {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let model = Model::open(model_dir)?;
        let c = &model.text_config;
        let order = c.engram_max_ngram_size;
        let heads = c.engram_n_heads;
        let count = order
            .saturating_sub(1)
            .checked_mul(heads)
            .context("Engram head count overflow")?;
        ensure!(
            order >= 2 && count > 0 && c.engram_vocab_size > 0,
            "invalid DeepSeek Engram hash geometry"
        );
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|err| anyhow!("open DeepSeek tokenizer: {err}"))?;
        let (token_map, vocabulary) = compress(&tokenizer)?;
        ensure!(
            vocabulary == c.engram_compressed_vocab_size,
            "DeepSeek compressed vocabulary mismatch: built {vocabulary}, expected {}",
            c.engram_compressed_vocab_size
        );
        let pad = *token_map
            .get(c.engram_pad_token_id as usize)
            .context("invalid Engram pad token")?;
        let bound = (i64::MAX as u64 / vocabulary as u64) / 2;
        ensure!(
            bound > u64::from(u32::MAX),
            "unsupported Engram vocabulary size"
        );
        let mut prime = c.engram_vocab_size - 1;
        let mut layers = Vec::new();
        for (&id, &rows) in c.engram_layer_ids.iter().zip(&c.engram_num_embeddings) {
            ensure!(
                count <= rows && rows <= i32::MAX as usize && c.engram_vocab_size <= rows as u64,
                "invalid DeepSeek Engram bucket span for layer {id}"
            );
            let mut buckets = Vec::with_capacity(count);
            let mut offset = 0_usize;
            // Requests for successive smallest unused primes are cumulative across layers.
            for _ in 0..count {
                loop {
                    prime += 1;
                    ensure!(
                        prime <= (rows - offset) as u64,
                        "DeepSeek Engram buckets exceed table"
                    );
                    if is_prime(prime) {
                        break;
                    }
                }
                buckets.push(Bucket { prime, offset });
                offset += prime as usize;
            }
            ensure!(
                offset == rows,
                "DeepSeek Engram buckets do not fill layer {id}"
            );
            let seed = (id as u64)
                .checked_mul(10007)
                .context("Engram seed overflow")?;
            let mut rng = NumpyPcg64::new(seed);
            let multipliers = (0..order).map(|_| 2 * rng.below(bound) + 1).collect();
            layers.push(Layer {
                id,
                rows,
                multipliers,
                buckets,
            });
        }
        Ok(Self {
            token_map,
            pad,
            heads,
            order,
            layers,
        })
    }

    pub fn token_map(&self) -> &[u32] {
        &self.token_map
    }

    pub fn columns(&self) -> usize {
        (self.order - 1) * self.heads
    }

    pub fn lookback(&self) -> usize {
        self.order - 1
    }

    pub fn rows_in_layer(&self, layer: usize) -> Option<usize> {
        self.layer(layer).map(|l| l.rows)
    }

    fn layer(&self, layer: usize) -> Option<&Layer> {
        self.layers
            .binary_search_by_key(&layer, |l| l.id)
            .ok()
            .map(|i| &self.layers[i])
    }

    /// Return addresses in token, n-gram, then head order. A None token
    /// ends the lookback; it and any older tokens are replaced with padding.
    pub fn rows(
        &self,
        layer: usize,
        preceding: &[Option<u32>],
        chunk: &[Option<u32>],
    ) -> Result<Vec<usize>> {
        let mut rows = Vec::new();
        self.append_rows(layer, preceding, chunk, &mut rows)?;
        Ok(rows)
    }

    pub(super) fn append_rows(
        &self,
        layer: usize,
        preceding: &[Option<u32>],
        chunk: &[Option<u32>],
        rows: &mut Vec<usize>,
    ) -> Result<()> {
        let layer = self.layer(layer).context("not a DeepSeek Engram layer")?;
        let prior = &preceding[preceding.len().saturating_sub(self.order - 1)..];
        let mut compressed = Vec::new();
        for token in prior.iter().chain(chunk).copied() {
            compressed.push(
                token
                    .map(|id| {
                        self.token_map
                            .get(id as usize)
                            .copied()
                            .context("DeepSeek Engram token out of bounds")
                    })
                    .transpose()?,
            );
        }
        let capacity = chunk
            .len()
            .checked_mul(self.columns())
            .context("Engram address count overflow")?;
        rows.reserve(capacity);
        for pos in prior.len()..compressed.len() {
            let mut rolling = 0_u64;
            let mut pad = false;
            for (shift, &multiplier) in layer.multipliers.iter().enumerate() {
                let token = pos.checked_sub(shift).and_then(|i| compressed[i]);
                let value = match token {
                    Some(id) if !pad => id,
                    _ => {
                        pad = true;
                        self.pad
                    }
                };
                rolling ^= u64::from(value) * multiplier;
                if shift > 0 {
                    let start = (shift - 1) * self.heads;
                    for bucket in &layer.buckets[start..start + self.heads] {
                        rows.push(bucket.offset + (rolling % bucket.prime) as usize);
                    }
                }
            }
        }
        Ok(())
    }
}

fn compress(tokenizer: &Tokenizer) -> Result<(Vec<u32>, usize)> {
    // Training preserves a single space as its own key and keeps raw byte
    // tokens when one token cannot decode as valid UTF-8.
    let replace = |regex: &str, text: &str| {
        Replace::new(ReplacePattern::Regex(regex.into()), text)
            .map_err(|err| anyhow!("DeepSeek normalizer pattern: {err}"))
    };
    let normalizer = Sequence::new(vec![
        NFKC.into(),
        NFD.into(),
        StripAccents.into(),
        Lowercase.into(),
        replace("[ \\t\\r\\n]+", " ")?.into(),
        replace("^ $", "\u{e000}")?.into(),
        Strip::new(true, true).into(),
        Replace::new("\u{e000}", " ")
            .map_err(|err| anyhow!("DeepSeek space normalizer: {err}"))?
            .into(),
    ]);
    let mut ids = HashMap::new();
    let mut map = Vec::with_capacity(tokenizer.get_vocab_size(true));
    for token in 0..u32::try_from(tokenizer.get_vocab_size(true))? {
        let text = tokenizer
            .decode(&[token], false)
            .map_err(|err| anyhow!("decode DeepSeek token: {err}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer
                .id_to_token(token)
                .context("missing DeepSeek byte token")?
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .map_err(|err| anyhow!("normalize DeepSeek token: {err}"))?;
            if normalized.get().is_empty() {
                text
            } else {
                normalized.get().into()
            }
        };
        let next = u32::try_from(ids.len())?;
        map.push(*ids.entry(key).or_insert(next));
    }
    Ok((map, ids.len()))
}

fn is_prime(n: u64) -> bool {
    if n.is_multiple_of(2) {
        return n == 2;
    }
    let mut p = 3;
    while p <= n / p {
        if n.is_multiple_of(p) {
            return false;
        }
        p += 2;
    }
    n >= 3
}

// The table layout uses NumPy SeedSequence followed by PCG64. Reproduce it
// here so the checkpoint can load without Python or an auxiliary seed file.
struct NumpyPcg64 {
    state: u128,
    increment: u128,
}

impl NumpyPcg64 {
    fn new(seed: u64) -> Self {
        fn hash(value: u32, state: &mut u32, mul: u32) -> u32 {
            let old = value ^ *state;
            *state = state.wrapping_mul(mul);
            let v = old.wrapping_mul(*state);
            v ^ (v >> 16)
        }
        let mut state = 0x43b0d7e5;
        let mut pool = [0_u32; 4];
        for (i, dest) in pool.iter_mut().enumerate() {
            let entropy = seed.checked_shr((32 * i) as u32).unwrap_or(0) as u32;
            *dest = hash(entropy, &mut state, 0x931e8875);
        }
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let x = hash(pool[i], &mut state, 0x931e8875);
                    let a = 0xca01f9dd_u32.wrapping_mul(pool[j]);
                    let b = 0x4973f715_u32.wrapping_mul(x);
                    let v = a.wrapping_sub(b);
                    pool[j] = v ^ (v >> 16);
                }
            }
        }
        state = 0x8b51f9dd;
        let mut words = [0_u64; 4];
        for (i, w) in words.iter_mut().enumerate() {
            let lo = hash(pool[(2 * i) % 4], &mut state, 0x58f38ded);
            let hi = hash(pool[(2 * i + 1) % 4], &mut state, 0x58f38ded);
            *w = (u64::from(hi) << 32) | u64::from(lo);
        }
        let sequence = (u128::from(words[2]) << 64) | u128::from(words[3]);
        let increment = (sequence << 1) | 1;
        let initial = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let mut rng = Self {
            state: initial.wrapping_add(increment),
            increment,
        };
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        const MULT: u128 = 47026247687942121848144207491837523525;
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.increment);
    }

    fn below(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            self.advance();
            let x = ((self.state >> 64) ^ self.state) as u64;
            let n = x.rotate_right((self.state >> 122) as u32);
            let product = u128::from(n) * u128::from(bound);
            if product as u64 >= threshold {
                return (product >> 64) as u64;
            }
        }
    }
}
