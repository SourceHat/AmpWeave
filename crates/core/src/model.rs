use crate::sha256_file;
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use serde::{Deserialize, Serialize, de};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs::{self, File},
    io::{self, BufReader, Read},
    mem::size_of,
    os::unix::fs::{FileExt, MetadataExt},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};
use zerocopy::{FromBytes, IntoBytes};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Awq,
    Exl3,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Qwen3 {
    architectures: Vec<String>,
    model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    attention_bias: bool,
    hidden_act: String,
    use_sliding_window: bool,
    rope_scaling: Option<Value>,
    quantization_config: Value,
}

impl Qwen3 {
    fn validate(&self) -> Result<Layout> {
        ensure!(
            self.model_type == "qwen3"
                && self.architectures == ["Qwen3ForCausalLM"]
                && self.hidden_act == "silu"
                && !self.attention_bias
                && !self.use_sliding_window
                && self.rope_scaling.is_none(),
            "only dense Qwen3 without sliding attention or RoPE scaling is supported"
        );
        ensure!(
            (1..=128).contains(&self.num_hidden_layers)
                && (128..=16384).contains(&self.hidden_size)
                && (128..=65536).contains(&self.intermediate_size)
                && (1..=128).contains(&self.num_attention_heads)
                && self.num_key_value_heads > 0
                && self
                    .num_attention_heads
                    .is_multiple_of(self.num_key_value_heads)
                && self.head_dim == 128
                && (128..=262144).contains(&self.vocab_size)
                && (1..=262144).contains(&self.max_position_embeddings)
                && (self.eos_token_id as usize) < self.vocab_size
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && self.rope_theta.is_finite()
                && self.rope_theta > 0.,
            "invalid Qwen3 geometry"
        );
        let q = &self.quantization_config;
        match q["quant_method"].as_str() {
            Some("awq")
                if q["bits"] == 4
                    && q["group_size"] == 128
                    && q["version"] == "gemm"
                    && q["zero_point"] == true =>
            {
                Ok(Layout::Awq)
            }
            Some("exl3") if q["version"] == "0.0.2" && q["bits"].as_f64() == Some(4.) => {
                Ok(Layout::Exl3)
            }
            _ => bail!("unsupported Qwen3 quantization"),
        }
    }

    pub fn q_width(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.num_hidden_layers * self.kv_width() * 2 * 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum Dtype {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "F8_E8M0")]
    F8E8M0,
    #[serde(rename = "I8")]
    I8,
    #[serde(rename = "U8")]
    U8,
    #[serde(rename = "U32")]
    U32,
    #[serde(rename = "BOOL")]
    Bool,
    #[serde(rename = "I64")]
    I64,
    #[serde(rename = "I16")]
    I16,
    #[serde(rename = "I32")]
    I32,
}

impl Dtype {
    pub fn bytes(self) -> u64 {
        match self {
            Self::Bool | Self::I8 | Self::U8 | Self::F8E4M3 | Self::F8E8M0 => 1,
            Self::Bf16 | Self::F16 | Self::I16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct TensorHeaders(Vec<(String, RawTensor)>);

impl<'de> Deserialize<'de> for TensorHeaders {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Headers;
        impl<'de> de::Visitor<'de> for Headers {
            type Value = TensorHeaders;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a SafeTensors header object")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut entries = Vec::new();
                while let Some(name) = map.next_key::<String>()? {
                    if name == "__metadata__" {
                        map.next_value::<de::IgnoredAny>()?;
                    } else {
                        let tensor = map.next_value::<RawTensor>().map_err(|err| {
                            <M::Error as de::Error>::custom(format_args!("tensor {name}: {err}"))
                        })?;
                        entries.push((name, tensor));
                    }
                }
                Ok(TensorHeaders(entries))
            }
        }

        deserializer.deserialize_map(Headers)
    }
}

#[derive(Debug, Serialize)]
pub struct Tensor {
    pub shard: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    offset: u64,
    bytes: u64,
}

impl Tensor {
    pub fn byte_len(&self) -> u64 {
        self.bytes
    }

    fn reader(&self, shards: &ShardFiles) -> Result<io::Take<ShardReader>> {
        Ok(shards.reader(&self.shard, self.offset)?.take(self.bytes))
    }

    fn read_words<T: Default + Clone + FromBytes + IntoBytes>(
        &self,
        shards: &ShardFiles,
    ) -> Result<Vec<T>> {
        let width = size_of::<T>() as u64;
        ensure!(
            self.dtype.bytes() == width,
            "tensor word width does not match dtype"
        );
        let mut file = self.reader(shards)?;
        let mut words = vec![T::default(); (self.bytes / width).try_into()?];
        file.read_exact(words.as_mut_slice().as_mut_bytes())?;
        Ok(words)
    }
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SnapshotSeal {
    pub schema: u32,
    pub repo: String,
    pub revision: String,
    pub sha256: BTreeMap<String, String>,
}

impl SnapshotSeal {
    pub fn read(path: &Path) -> Result<Self> {
        Ok(serde_json::from_reader(File::open(path)?)?)
    }

    pub fn verify(&self, dir: &Path) -> Result<()> {
        self.verify_with_split(dir, 256 << 20)
    }

    fn verify_with_split(&self, dir: &Path, parallel_min_bytes: u64) -> Result<()> {
        self.verify_selected(dir, parallel_min_bytes, |_| true)
    }

    pub(crate) fn verify_metadata(&self, dir: &Path) -> Result<()> {
        self.verify_selected(dir, 256 << 20, |name| !name.ends_with(".safetensors"))
    }

    fn verify_selected(
        &self,
        dir: &Path,
        parallel_min_bytes: u64,
        include: impl Fn(&str) -> bool,
    ) -> Result<()> {
        ensure!(
            self.schema == 1 && !self.repo.is_empty() && hexadecimal(&self.revision, 40),
            "invalid snapshot seal"
        );
        let mut files = Vec::with_capacity(self.sha256.len());
        for (file, digest) in &self.sha256 {
            ensure!(hexadecimal(digest, 64), "invalid digest for {file}");
            let (path, metadata) = local_file_metadata(dir, file)?;
            if !include(file) {
                continue;
            }
            files.push(SealFile {
                name: file,
                digest,
                path,
                bytes: metadata.len(),
            });
        }

        // Overlap comparable shards; a small tail cannot hide the cost of the largest read.
        if let Some((index, largest)) = files.iter().enumerate().max_by_key(|(_, f)| f.bytes)
            && files.iter().enumerate().any(|(i, f)| {
                i != index && f.bytes >= parallel_min_bytes.max(largest.bytes.div_ceil(4))
            })
            && thread::available_parallelism().is_ok_and(|n| n.get() > 1)
        {
            return thread::scope(|scope| {
                let Ok(worker) =
                    thread::Builder::new().spawn_scoped(scope, || files[index].verify())
                else {
                    return files.iter().try_for_each(SealFile::verify);
                };
                let local = files
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != index)
                    .try_for_each(|(_, f)| f.verify());
                let verified = worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("snapshot digest worker panicked"))?;
                local.and(verified)
            });
        }
        files.iter().try_for_each(SealFile::verify)
    }
}

struct SealFile<'a> {
    name: &'a str,
    digest: &'a str,
    path: PathBuf,
    bytes: u64,
}

struct DigestReader<R> {
    reader: R,
    digest: Sha256,
}

impl<R: Read> Read for DigestReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buffer)?;
        self.digest.update(&buffer[..n]);
        Ok(n)
    }
}

impl SealFile<'_> {
    fn verify(&self) -> Result<()> {
        ensure!(
            sha256_file(&self.path)? == self.digest,
            "snapshot digest mismatch: {}",
            self.name
        );
        Ok(())
    }
}

fn hexadecimal(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Debug)]
pub struct Snapshot {
    shards: ShardFiles,
    pub config: Qwen3,
    pub layout: Layout,
    pub tensors: BTreeMap<String, Tensor>,
    pub files: BTreeSet<String>,
}

fn local_file(dir: &Path, file: &str) -> Result<PathBuf> {
    Ok(local_file_metadata(dir, file)?.0)
}

fn local_file_metadata(dir: &Path, file: &str) -> Result<(PathBuf, fs::Metadata)> {
    weight_file_metadata(dir, file, false)
}

fn weight_file_metadata(dir: &Path, file: &str, linked: bool) -> Result<(PathBuf, fs::Metadata)> {
    let path = Path::new(file);
    ensure!(
        matches!(path.components().next(), Some(Component::Normal(_)))
            && path.components().count() == 1,
        "invalid snapshot filename"
    );
    let file = dir.join(path);
    let metadata = if linked {
        fs::metadata(&file)?
    } else {
        fs::symlink_metadata(&file)?
    };
    ensure!(
        metadata.file_type().is_file(),
        "expected regular snapshot file: {}",
        file.display()
    );
    Ok((file, metadata))
}

#[derive(Clone, Debug, Default)]
pub struct LoadCancel(Arc<AtomicBool>);

#[derive(Debug)]
pub struct LoadCancelled;

impl std::fmt::Display for LoadCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("model load cancelled")
    }
}

impl std::error::Error for LoadCancelled {}

impl LoadCancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn check(&self) -> std::result::Result<(), LoadCancelled> {
        if self.0.load(Ordering::Acquire) {
            Err(LoadCancelled)
        } else {
            Ok(())
        }
    }

    pub fn caused(&self, error: &anyhow::Error) -> bool {
        self.check().is_err()
            && error.chain().any(|cause| {
                cause.is::<LoadCancelled>()
                    || cause
                        .downcast_ref::<io::Error>()
                        .and_then(io::Error::get_ref)
                        .is_some_and(|inner| inner.is::<LoadCancelled>())
            })
    }
}

// Bulk readers usually stay on a few neighboring shards. Keep the descriptor
// count bounded and give each reader its own positional cursor.
struct ShardFiles {
    dir: PathBuf,
    identities: BTreeMap<String, (u64, u64)>,
    open: Mutex<VecDeque<(String, Arc<File>)>>,
    load_cancel: Option<LoadCancel>,
    linked: bool,
}

const CACHED_SHARD_HANDLES: usize = 8;

impl std::fmt::Debug for ShardFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardFiles")
            .field("dir", &self.dir)
            .field("shards", &self.identities.len())
            .finish_non_exhaustive()
    }
}

impl ShardFiles {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            identities: BTreeMap::new(),
            open: Mutex::new(VecDeque::new()),
            load_cancel: None,
            linked: false,
        }
    }

    fn keep(cache: &mut VecDeque<(String, Arc<File>)>, name: String, file: Arc<File>) {
        if cache.len() >= CACHED_SHARD_HANDLES {
            cache.pop_front();
        }
        cache.push_back((name, file));
    }

    fn retain(&mut self, name: String, file: File, metadata: &fs::Metadata) {
        self.identities
            .insert(name.clone(), (metadata.dev(), metadata.ino()));
        let cache = self
            .open
            .get_mut()
            .expect("shard headers are not yet shared");
        Self::keep(cache, name, Arc::new(file));
    }

    fn file(&self, name: &str) -> Result<Arc<File>> {
        self.check_load()?;
        let mut cache = self
            .open
            .lock()
            .map_err(|_| anyhow::anyhow!("shard handle cache unavailable"))?;
        if let Some(index) = cache.iter().position(|(key, _)| key == name) {
            let entry = cache.remove(index).expect("cached shard exists");
            let file = Arc::clone(&entry.1);
            cache.push_back(entry);
            return Ok(file);
        }
        let expected = self.identities.get(name).context("unknown weight shard")?;
        let file = File::open(weight_file_metadata(&self.dir, name, self.linked)?.0)?;
        let metadata = file.metadata()?;
        ensure!(
            (metadata.dev(), metadata.ino()) == *expected,
            "weight shard was replaced: {name}"
        );
        let file = Arc::new(file);
        Self::keep(&mut cache, name.to_owned(), Arc::clone(&file));
        Ok(file)
    }

    fn reader(&self, name: &str, offset: u64) -> Result<ShardReader> {
        Ok(ShardReader {
            file: self.file(name)?,
            offset,
            load_cancel: self.load_cancel.clone(),
        })
    }

    fn check_load(&self) -> Result<()> {
        if let Some(cancel) = &self.load_cancel {
            cancel.check()?;
        }
        Ok(())
    }
}

struct ShardReader {
    file: Arc<File>,
    offset: u64,
    load_cancel: Option<LoadCancel>,
}

impl Read for ShardReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let buffer = if let Some(cancel) = &self.load_cancel {
            cancel.check().map_err(io::Error::other)?;
            // Interrupted would make read_exact retry; cancellation is terminal.
            let count = buffer.len().min(16 << 20);
            &mut buffer[..count]
        } else {
            buffer
        };
        let bytes = self.file.read_at(buffer, self.offset)?;
        self.offset += bytes as u64;
        Ok(bytes)
    }
}

/// Header metadata and bounded, read-only access to safetensors shards.
pub struct WeightArchive {
    shards: ShardFiles,
    pub(crate) fitq: Option<Box<crate::fitq::Manifest>>,
    pub tensors: BTreeMap<String, Tensor>,
    pub files: BTreeSet<String>,
}

/// The location of a selected tensor inside a bulk read.
#[derive(Clone, Copy, Debug)]
pub struct WeightRunSpan<'a> {
    pub name: &'a str,
    pub offset: usize,
    pub bytes: usize,
}

impl WeightArchive {
    pub fn fitq(&self) -> Option<&crate::fitq::Manifest> {
        self.fitq.as_deref()
    }

    pub(crate) fn open_fitq(dir: &Path) -> Result<Self> {
        Self::open_sources(dir, None, WeightFiles::Fitq, false)
    }

    pub fn with_load_cancel(mut self, cancel: LoadCancel) -> Self {
        self.shards.load_cancel = Some(cancel);
        self
    }

    pub fn check_load(&self) -> Result<()> {
        self.shards.check_load()
    }

    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_sources(dir, None, WeightFiles::Named("model"), false)
    }

    /// Load a local, unsealed model view with indexed shards on other volumes.
    pub fn open_model_view(dir: &Path) -> Result<Self> {
        Self::open_sources(dir, None, WeightFiles::Named("model"), true)
    }

    pub(crate) fn open_with_indexed_draft(dir: &Path, draft_prefix: &str) -> Result<Self> {
        Self::open_sources(dir, Some(draft_prefix), WeightFiles::Named("model"), false)
    }

    /// Open a named safetensors file without following a separate shard index.
    pub fn open_shard(dir: &Path, name: &str) -> Result<Self> {
        Self::open_sources(dir, None, WeightFiles::Shard(name), false)
    }

    pub(crate) fn shard_metadata(&self, name: &str) -> Result<BTreeMap<String, String>> {
        ensure!(
            self.files.contains(name) && name.ends_with(".safetensors"),
            "metadata requested for an unknown weight shard"
        );
        #[derive(Deserialize)]
        struct Metadata {
            #[serde(rename = "__metadata__", default)]
            values: BTreeMap<String, String>,
        }
        let mut source = self.shards.reader(name, 0)?;
        let bytes = source.file.metadata()?.len();
        let (_, metadata): (_, Metadata) = safetensors_header(&mut source, bytes)?;
        Ok(metadata.values)
    }

    pub(crate) fn open_named(dir: &Path, stem: &str) -> Result<Self> {
        Self::open_sources(dir, None, WeightFiles::Named(stem), false)
    }

    fn open_sources(
        dir: &Path,
        draft_prefix: Option<&str>,
        weights: WeightFiles<'_>,
        linked: bool,
    ) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let LoadedHeaders {
            tensors,
            files,
            shards,
        } = read_weight_headers(&dir, true, draft_prefix, weights, linked)?;
        Ok(Self {
            shards,
            fitq: None,
            tensors,
            files,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let bytes = self.tensor(name)?.bytes;
        self.read_slice(name, 0, bytes.try_into()?)
    }

    pub fn read_u16(&self, name: &str) -> Result<Vec<u16>> {
        let mut words = self.tensor(name)?.read_words::<u16>(&self.shards)?;
        for word in &mut words {
            *word = u16::from_le(*word);
        }
        Ok(words)
    }

    /// Read a dense visual tensor as FP16, converting BF16 checkpoints on the
    /// host. Quantized model tensors never use this path.
    pub fn read_f16(&self, name: &str) -> Result<Vec<u16>> {
        let dtype = self.tensor(name)?.dtype;
        let words = self.read_u16(name)?;
        Ok(match dtype {
            Dtype::F16 => words,
            Dtype::Bf16 => words
                .into_iter()
                .map(|word| f16::from_f32(bf16::from_bits(word).to_f32()).to_bits())
                .collect(),
            _ => bail!("expected F16 or BF16 tensor: {name}"),
        })
    }

    pub fn read_slice(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        let tensor = self.tensor(name)?;
        ensure!(
            offset <= tensor.bytes && len as u64 <= tensor.bytes - offset,
            "slice outside tensor {name}"
        );
        let mut reader = self.shards.reader(&tensor.shard, tensor.offset + offset)?;
        let mut bytes = vec![0; len];
        reader.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    pub fn open_tensor(&self, name: &str) -> Result<impl Read + use<>> {
        let tensor = self.tensor(name)?;
        tensor.reader(&self.shards)
    }

    pub(crate) fn open_tensor_file(&self, name: &str) -> Result<(File, u64)> {
        let tensor = self.tensor(name)?;
        // The long-lived embedding readers always use positional reads.
        Ok((self.shards.file(&tensor.shard)?.try_clone()?, tensor.offset))
    }

    /// Read only the selected spans, in physical order within each shard.
    /// This does not verify shard digests.
    pub fn visit_tensors<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
        mut visit: impl FnMut(&str, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let spans = names
            .into_iter()
            .map(|name| Ok((name, self.tensor(name)?)))
            .collect::<Result<Vec<_>>>()?;
        self.visit_spans(spans, |name, _, reader| visit(name, reader))
    }

    /// Group nearby tensors in file order for upload from one bounded buffer.
    /// A tensor larger than the buffer is left as its own streamed run.
    pub fn visit_tensor_runs<'a>(
        &'a self,
        names: impl IntoIterator<Item = &'a str>,
        block_bytes: usize,
        max_gap: usize,
        mut visit: impl FnMut(&[WeightRunSpan<'a>], usize, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        ensure!(block_bytes != 0, "empty weight read budget");
        let mut spans = names
            .into_iter()
            .map(|name| Ok((name, self.tensor(name)?)))
            .collect::<Result<Vec<_>>>()?;
        spans.sort_unstable_by(|a, b| (&a.1.shard, a.1.offset).cmp(&(&b.1.shard, b.1.offset)));
        let mut entries = Vec::new();
        for group in spans.chunk_by(|a, b| a.1.shard == b.1.shard) {
            for pair in group.windows(2) {
                ensure!(
                    pair[0].1.offset + pair[0].1.bytes <= pair[1].1.offset,
                    "repeated or overlapping tensor: {}",
                    pair[1].0,
                );
            }
            let mut file = self.shards.reader(&group[0].1.shard, 0)?;
            let mut pending = group;
            while let Some(&(_, first)) = pending.first() {
                let start = first.offset;
                let mut end = start + first.bytes;
                let mut count = 1;
                for &(_, next) in &pending[1..] {
                    let next_end = next.offset + next.bytes;
                    if next.offset - end > max_gap as u64 || next_end - start > block_bytes as u64 {
                        break;
                    }
                    end = next_end;
                    count += 1;
                }
                let (run, rest) = pending.split_at(count);
                pending = rest;
                entries.clear();
                for &(name, t) in run {
                    entries.push(WeightRunSpan {
                        name,
                        offset: (t.offset - start).try_into()?,
                        bytes: t.bytes.try_into()?,
                    });
                }
                file.offset = start;
                let mut data = (&mut file).take(end - start);
                visit(&entries, (end - start).try_into()?, &mut data)?;
                ensure!(
                    data.limit() == 0,
                    "incomplete weight run at {}",
                    entries[0].name
                );
            }
        }
        Ok(())
    }

    /// Visit all indexed tensors in physical order, without verifying shard digests.
    pub fn visit_in_file_order(
        &self,
        visit: impl FnMut(&str, &Tensor, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        self.visit_spans(
            self.tensors
                .iter()
                .map(|(name, tensor)| (name.as_str(), tensor))
                .collect(),
            visit,
        )
    }

    fn visit_spans(
        &self,
        mut spans: Vec<(&str, &Tensor)>,
        mut visit: impl FnMut(&str, &Tensor, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        spans.sort_unstable_by(|a, b| (&a.1.shard, a.1.offset).cmp(&(&b.1.shard, b.1.offset)));
        for group in spans.chunk_by(|a, b| a.1.shard == b.1.shard) {
            let shard = &group[0].1.shard;
            let mut file = self.shards.reader(shard, 0)?;
            let mut cursor = 0;
            for &(name, tensor) in group {
                ensure!(
                    cursor <= tensor.offset,
                    "repeated or overlapping tensor: {name}"
                );
                file.offset = tensor.offset;
                let mut data = (&mut file).take(tensor.bytes);
                visit(name, tensor, &mut data)?;
                ensure!(data.limit() == 0, "incomplete read of {name}");
                cursor = tensor.offset + tensor.bytes;
            }
        }
        Ok(())
    }

    pub fn require(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<()> {
        let t = self.tensor(name)?;
        ensure!(
            t.dtype == dtype && t.shape == shape,
            "wrong tensor shape or dtype: {name}"
        );
        Ok(())
    }

    /// Give the loader exactly the bytes covered by each sealed shard, in file order.
    /// The caller must not expose the weights until all shard digests have passed.
    pub(crate) fn stream_verified(
        &self,
        digests: &BTreeMap<String, String>,
        mut load: impl FnMut(&str, &Tensor, &mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        let mut shards = BTreeMap::<&str, Vec<(&str, &Tensor)>>::new();
        for (name, tensor) in &self.tensors {
            shards
                .entry(&tensor.shard)
                .or_default()
                .push((name, tensor));
        }
        ensure!(
            shards
                .keys()
                .copied()
                .eq(digests.keys().map(String::as_str)),
            "sealed weight shards differ from the index"
        );
        for (shard, mut tensors) in shards {
            tensors.sort_unstable_by_key(|(_, t)| t.offset);
            let mut file = DigestReader {
                reader: self.shards.reader(shard, 0)?,
                digest: Sha256::new(),
            };
            let mut cursor = 0;
            for (name, tensor) in tensors {
                let gap = tensor
                    .offset
                    .checked_sub(cursor)
                    .context("overlapping indexed tensors")?;
                if gap != 0 {
                    ensure!(
                        io::copy(&mut (&mut file).take(gap), &mut io::sink())? == gap,
                        "short SafeTensors span: {shard}"
                    );
                }
                let mut payload = (&mut file).take(tensor.bytes);
                load(name, tensor, &mut payload)?;
                ensure!(payload.limit() == 0, "incomplete load of {name}");
                cursor = tensor.offset + tensor.bytes;
            }
            // An indexed draft may shadow bytes at the end of another shard.
            io::copy(&mut file, &mut io::sink())?;
            ensure!(
                hex::encode(file.digest.finalize()) == digests[shard],
                "snapshot digest mismatch: {shard}"
            );
        }
        Ok(())
    }
}

enum WeightFiles<'a> {
    Fitq,
    Named(&'a str),
    Shard(&'a str),
}

struct LoadedHeaders {
    tensors: BTreeMap<String, Tensor>,
    files: BTreeSet<String>,
    shards: ShardFiles,
}

fn safetensors_header<H: de::DeserializeOwned>(
    f: &mut impl Read,
    file_bytes: u64,
) -> Result<(u64, H)> {
    let mut size = [0; 8];
    f.read_exact(&mut size)?;
    let head_size = u64::from_le_bytes(size);
    ensure!(
        (2..=100_000_000).contains(&head_size) && head_size + 8 <= file_bytes,
        "invalid SafeTensors header length"
    );
    let mut raw = vec![0; head_size as usize];
    f.read_exact(&mut raw)?;
    Ok((head_size + 8, serde_json::from_slice(&raw)?))
}

fn read_weight_headers(
    dir: &Path,
    allow_scalar: bool,
    draft_prefix: Option<&str>,
    weights: WeightFiles<'_>,
    linked: bool,
) -> Result<LoadedHeaders> {
    let mut files = BTreeSet::new();
    let fitq = matches!(weights, WeightFiles::Fitq);
    let (shards, index) = match weights {
        WeightFiles::Shard(name) => (BTreeSet::from([name.into()]), None),
        WeightFiles::Named(_) | WeightFiles::Fitq => {
            let stem = if let WeightFiles::Named(name) = weights {
                name
            } else {
                "model"
            };
            let index_name = format!("{stem}.safetensors.index.json");
            match fs::symlink_metadata(dir.join(&index_name)) {
                Ok(_) => {
                    #[derive(Deserialize)]
                    struct Index {
                        weight_map: BTreeMap<String, String>,
                    }
                    let index: Index = serde_json::from_reader(BufReader::new(File::open(
                        weight_file_metadata(dir, &index_name, linked)?.0,
                    )?))?;
                    files.insert(index_name);
                    ensure!(!index.weight_map.is_empty(), "empty shard index");
                    (
                        index.weight_map.values().cloned().collect::<BTreeSet<_>>(),
                        Some(index.weight_map),
                    )
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    (BTreeSet::from([format!("{stem}.safetensors")]), None)
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    files.extend(shards.iter().cloned());
    let mut tensors = BTreeMap::new();
    let mut handles = ShardFiles::new(dir);
    handles.linked = linked;
    for shard in shards {
        ensure!(
            shard.ends_with(".safetensors"),
            "unexpected weight shard suffix"
        );
        let mut f = File::open(weight_file_metadata(dir, &shard, linked)?.0)?;
        let metadata = f.metadata()?;
        let file_bytes = metadata.len();
        let (base, TensorHeaders(members)) = safetensors_header(&mut f, file_bytes)?;
        if fitq {
            ensure!(
                base % 256 == 0 && file_bytes % 16384 == 0,
                "unaligned FITQ shard {shard}"
            );
        }
        let mut spans = Vec::with_capacity(members.len());
        for (name, t) in members {
            ensure!(
                (allow_scalar || !t.shape.is_empty()) && t.shape.iter().all(|&d| d > 0),
                "invalid shape of {name}"
            );
            let bytes = t
                .shape
                .iter()
                .try_fold(t.dtype.bytes(), |n, d| n.checked_mul(*d as u64))
                .context("tensor size overflow")?;
            let [begin, end] = t.data_offsets;
            ensure!(
                end <= file_bytes - base && end.checked_sub(begin) == Some(bytes),
                "invalid data offsets for {name}"
            );
            spans.push((begin, end));
            if fitq
                && (name == "__fitq_shard_pad"
                    || name
                        .strip_prefix("__fitq_pad_")
                        .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())))
            {
                ensure!(
                    t.dtype == Dtype::U8 && t.shape.len() == 1 && bytes <= 16384,
                    "invalid FITQ padding"
                );
                let mut pad = vec![0; bytes as usize];
                f.read_exact_at(&mut pad, base + begin)?;
                ensure!(pad.iter().all(|&b| b == 0), "nonzero FITQ padding");
                continue;
            }
            if fitq
                && (bytes >= 256
                    || name.ends_with(".streams")
                    || name.ends_with(".q")
                    || name.ends_with(".s_row")
                    || name.ends_with(".scales"))
            {
                ensure!(begin % 256 == 0, "unaligned FITQ part {name}");
            }
            if let Some(index) = &index
                && index.get(&name) != Some(&shard)
            {
                ensure!(
                    draft_prefix.is_some_and(|prefix| name.starts_with(prefix))
                        && index.contains_key(&name),
                    "tensor {name} is in the wrong shard"
                );
                // Validate every physical span, but expose only the authoritative copy.
                continue;
            }
            let meta = Tensor {
                shard: shard.clone(),
                dtype: t.dtype,
                shape: t.shape,
                offset: base + begin,
                bytes,
            };
            ensure!(tensors.insert(name, meta).is_none(), "duplicate tensor");
        }
        spans.sort_unstable();
        let mut cursor = 0;
        for (begin, end) in spans {
            ensure!(
                begin == cursor,
                "overlapping or non-contiguous SafeTensors spans"
            );
            cursor = end;
        }
        ensure!(
            cursor == file_bytes - base,
            "unindexed data in SafeTensors shard"
        );
        handles.retain(shard, f, &metadata);
    }
    if let Some(index) = index {
        ensure!(
            index.len() == tensors.len(),
            "shard index references missing tensors"
        );
    }
    Ok(LoadedHeaders {
        tensors,
        files,
        shards: handles,
    })
}

impl Snapshot {
    pub fn open(dir: &Path, seal: Option<&SnapshotSeal>) -> Result<Self> {
        let dir = dir.canonicalize()?;
        if let Some(seal) = seal {
            seal.verify(&dir)?;
        }
        let init = ["config.json", "tokenizer.json", "tokenizer_config.json"];
        let mut files = init.into_iter().map(str::to_owned).collect::<BTreeSet<_>>();
        for f in init {
            local_file(&dir, f)?;
        }
        for f in [
            "chat_template.jinja",
            "generation_config.json",
            "quantization_config.json",
        ] {
            if dir.join(f).exists() {
                local_file(&dir, f)?;
                files.insert(f.into());
            }
        }
        let config: Qwen3 = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let layout = config.validate()?;
        let LoadedHeaders {
            tensors,
            files: weights,
            shards,
        } = read_weight_headers(&dir, false, None, WeightFiles::Named("model"), false)?;
        files.extend(weights);
        if let Some(seal) = seal {
            for f in &files {
                ensure!(seal.sha256.contains_key(f), "unsealed snapshot file: {f}");
            }
        }
        let snapshot = Self {
            shards,
            config,
            layout,
            tensors,
            files,
        };
        snapshot.check_expected()?;
        Ok(snapshot)
    }

    pub fn stored_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.bytes).sum()
    }

    pub fn check(&self, name: &str, shape: &[usize], dtypes: &[Dtype]) -> Result<()> {
        let actual = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            actual.shape == shape && dtypes.contains(&actual.dtype),
            "wrong tensor shape or dtype: {name}"
        );
        Ok(())
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        let mut f = t.reader(&self.shards)?;
        let mut buf = vec![0; t.bytes.try_into()?];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn read_tensor_u16(&self, name: &str) -> Result<Vec<u16>> {
        let mut words = self.tensor(name)?.read_words::<u16>(&self.shards)?;
        if cfg!(target_endian = "big") {
            words.iter_mut().for_each(|w| *w = u16::from_le(*w));
        }
        Ok(words)
    }

    pub fn read_tensor_u32(&self, name: &str) -> Result<Vec<u32>> {
        let mut words = self.tensor(name)?.read_words::<u32>(&self.shards)?;
        if cfg!(target_endian = "big") {
            words.iter_mut().for_each(|w| *w = u32::from_le(*w));
        }
        Ok(words)
    }

    fn check_expected(&self) -> Result<()> {
        use Dtype::*;
        let m = &self.config;
        let float = &[F16, Bf16];
        self.check(
            "model.embed_tokens.weight",
            &[m.vocab_size, m.hidden_size],
            float,
        )?;
        self.check("model.norm.weight", &[m.hidden_size], float)?;
        if !m.tie_word_embeddings {
            if self.layout == Layout::Awq {
                self.check("lm_head.weight", &[m.vocab_size, m.hidden_size], float)?;
            } else {
                self.check_exl3("lm_head", m.hidden_size, m.vocab_size, 6)?;
            }
        }
        for i in 0..m.num_hidden_layers {
            let p = format!("model.layers.{i}");
            for name in ["input_layernorm", "post_attention_layernorm"] {
                self.check(&format!("{p}.{name}.weight"), &[m.hidden_size], float)?;
            }
            for name in ["q_norm", "k_norm"] {
                self.check(
                    &format!("{p}.self_attn.{name}.weight"),
                    &[m.head_dim],
                    float,
                )?;
            }
            for (name, input, output) in [
                ("self_attn.q_proj", m.hidden_size, m.q_width()),
                ("self_attn.k_proj", m.hidden_size, m.kv_width()),
                ("self_attn.v_proj", m.hidden_size, m.kv_width()),
                ("self_attn.o_proj", m.q_width(), m.hidden_size),
                ("mlp.gate_proj", m.hidden_size, m.intermediate_size),
                ("mlp.up_proj", m.hidden_size, m.intermediate_size),
                ("mlp.down_proj", m.intermediate_size, m.hidden_size),
            ] {
                let name = format!("{p}.{name}");
                match self.layout {
                    Layout::Awq => {
                        ensure!(
                            input.is_multiple_of(128) && output.is_multiple_of(64),
                            "unsupported AWQ projection geometry"
                        );
                        self.check(&format!("{name}.qweight"), &[input, output / 8], &[I32])?;
                        self.check(
                            &format!("{name}.qzeros"),
                            &[input / 128, output / 8],
                            &[I32],
                        )?;
                        self.check(&format!("{name}.scales"), &[input / 128, output], float)?;
                    }
                    Layout::Exl3 => self.check_exl3(&name, input, output, 4)?,
                }
            }
        }
        Ok(())
    }

    fn check_exl3(&self, name: &str, input: usize, output: usize, bits: usize) -> Result<()> {
        ensure!(
            input.is_multiple_of(128) && output.is_multiple_of(128),
            "unsupported EXL3 tile geometry"
        );
        self.check(
            &format!("{name}.trellis"),
            &[input / 16, output / 16, bits * 16],
            &[Dtype::I16],
        )?;
        self.check(&format!("{name}.suh"), &[input], &[Dtype::F16])?;
        self.check(&format!("{name}.svh"), &[output], &[Dtype::F16])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn shard(header: Value, data: &[u8]) -> Result<Vec<u8>> {
        let header = serde_json::to_vec(&header)?;
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        Ok(out)
    }

    #[test]
    fn weight_runs_leave_small_gaps_between_selected_tensors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bytes = (0u8..39).collect::<Vec<_>>();
        fs::write(
            dir.path().join("model.safetensors"),
            shard(
                json!({
                    "a": {"dtype":"U8","shape":[4],"data_offsets":[0,4]},
                    "gap": {"dtype":"U8","shape":[4],"data_offsets":[4,8]},
                    "b": {"dtype":"U8","shape":[4],"data_offsets":[8,12]},
                    "large": {"dtype":"U8","shape":[21],"data_offsets":[12,33]},
                    "tail": {"dtype":"U8","shape":[6],"data_offsets":[33,39]}
                }),
                &bytes,
            )?,
        )?;
        let archive = WeightArchive::open(dir.path())?;
        let mut lengths = Vec::new();
        archive.visit_tensor_runs(["tail", "large", "b", "a"], 16, 4, |spans, len, input| {
            let mut block = vec![0; len];
            input.read_exact(&mut block)?;
            for s in spans {
                assert_eq!(&block[s.offset..s.offset + s.bytes], archive.read(s.name)?);
            }
            lengths.push(len);
            Ok(())
        })?;
        assert_eq!(lengths, [12, 21, 6]);
        assert!(
            archive
                .visit_tensor_runs(["a", "a"], 16, 4, |_, _, _| Ok(()))
                .is_err()
        );
        assert!(
            archive
                .visit_tensor_runs(["a", "b"], 16, 4, |_, _, _| Ok(()))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn indexed_draft_uses_the_selected_copy_and_hashes_both_shards() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let a = shard(
            json!({
                "draft.m": {"dtype":"I8","shape":[1],"data_offsets":[0,1]},
                "trunk": {"dtype":"I8","shape":[1],"data_offsets":[1,2]},
            }),
            &[0, 21],
        )?;
        let b = shard(
            json!({
                "draft.m": {"dtype":"I8","shape":[1],"data_offsets":[0,1]},
            }),
            &[42],
        )?;
        fs::write(root.join("a.safetensors"), &a)?;
        fs::write(root.join("b.safetensors"), &b)?;
        fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({
                "weight_map":{"draft.m":"b.safetensors", "trunk":"a.safetensors"}
            }))?,
        )?;
        assert!(WeightArchive::open(root).is_err());
        let archive = WeightArchive::open_with_indexed_draft(root, "draft.")?;
        assert_eq!(archive.read("draft.m")?, [42]);
        let mut ordered = Vec::new();
        archive.visit_tensors(["draft.m", "trunk"], |name, reader| {
            let mut byte = [0];
            reader.read_exact(&mut byte)?;
            assert_eq!(reader.read(&mut [0])?, 0);
            ordered.push((name.to_owned(), byte[0]));
            Ok(())
        })?;
        assert_eq!(ordered, [("trunk".into(), 21), ("draft.m".into(), 42)]);
        assert!(archive.visit_tensors(["trunk"], |_, _| Ok(())).is_err());
        let digests = BTreeMap::from([
            ("a.safetensors".into(), crate::sha256(&a)),
            ("b.safetensors".into(), crate::sha256(&b)),
        ]);
        let mut got = BTreeMap::new();
        let mut load = |name: &str, _: &Tensor, source: &mut dyn Read| {
            let mut data = [0];
            source.read_exact(&mut data)?;
            got.insert(name.to_string(), data[0]);
            Ok(())
        };
        archive.stream_verified(&digests, &mut load)?;
        assert_eq!(
            got,
            BTreeMap::from([("draft.m".into(), 42), ("trunk".into(), 21)])
        );
        let mut edited = a;
        let at = edited.len() - 2;
        edited[at] = 8;
        fs::write(root.join("a.safetensors"), edited)?;
        assert!(
            archive
                .stream_verified(&digests, |_, _, source| {
                    io::copy(source, &mut io::sink())?;
                    Ok(())
                })
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn evicted_shards_reopen_only_original_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut index = BTreeMap::new();
        for id in 0..=CACHED_SHARD_HANDLES {
            let name = format!("tensor_{id}");
            let filename = format!("{id:02}.safetensors");
            let data = shard(
                json!({(name.clone()): {"dtype":"U8","shape":[2],"data_offsets":[0,2]}}),
                &[id as u8, id as u8 + 16],
            )?;
            fs::write(root.join(&filename), data)?;
            index.insert(name, filename);
        }
        fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&json!({"weight_map": index}))?,
        )?;
        let archive = WeightArchive::open(root)?;
        let mut first = archive.open_tensor("tensor_0")?;
        let path = root.join("00.safetensors");
        let original = root.join("original");
        fs::rename(&path, &original)?;
        let mut replacement = fs::read(original)?;
        *replacement.last_mut().unwrap() = 55;
        fs::write(&path, replacement)?;
        assert_eq!(archive.read("tensor_0")?, [0, 16]);

        for id in 1..=CACHED_SHARD_HANDLES {
            assert_eq!(
                archive.read(&format!("tensor_{id}"))?,
                [id as u8, id as u8 + 16]
            );
        }
        let err = archive.read("tensor_0").unwrap_err();
        assert_eq!(err.to_string(), "weight shard was replaced: 00.safetensors");
        drop(archive);
        let mut data = Vec::new();
        first.read_to_end(&mut data)?;
        assert_eq!(data, [0, 16]);
        Ok(())
    }

    #[test]
    fn an_open_weight_reader_stops_after_load_cancellation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        let header = br#"{"weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
        fs::write(
            path,
            [
                (header.len() as u64).to_le_bytes().as_slice(),
                header,
                &[2; 8],
            ]
            .concat(),
        )?;
        let cancel = LoadCancel::default();
        let archive = WeightArchive::open(dir.path())?.with_load_cancel(cancel.clone());
        let mut reader = archive.open_tensor("weight")?;
        let mut word = [0; 2];
        reader.read_exact(&mut word)?;
        assert_eq!(word, [2; 2]);
        let other = cancel.clone();
        thread::spawn(move || other.cancel()).join().unwrap();
        let io = reader.read_exact(&mut word).unwrap_err();
        assert_ne!(io.kind(), io::ErrorKind::Interrupted);
        assert!(cancel.caused(&anyhow::Error::from(io).context("load tensor")));
        assert!(cancel.caused(&archive.read_u16("weight").unwrap_err()));
        assert!(cancel.caused(&archive.read_slice("weight", 0, 2).unwrap_err()));
        assert!(!cancel.caused(&io::Error::other("real I/O failure").into()));
        assert!(!LoadCancel::default().caused(&LoadCancelled.into()));
        Ok(())
    }

    #[test]
    fn typed_reads_preserve_bits_and_require_the_expected_word_width() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard = "fixture.safetensors";
        let path = dir.path().join(shard);
        fs::write(&path, [99, 0x34, 0x12, 0xcd, 0xab, 0x78, 0x56, 0x34, 0x92])?;
        let mut shards = ShardFiles::new(dir.path());
        let file = File::open(&path)?;
        let metadata = file.metadata()?;
        shards.retain(shard.into(), file, &metadata);
        let first = Tensor {
            shard: shard.into(),
            dtype: Dtype::F16,
            shape: vec![2],
            offset: 1,
            bytes: 4,
        };
        let second = Tensor {
            shard: shard.into(),
            dtype: Dtype::I32,
            shape: vec![1],
            offset: 5,
            bytes: 4,
        };
        let words = first.read_words::<u16>(&shards)?;
        assert!(words.into_iter().map(u16::from_le).eq([0x1234, 0xabcd]));
        let words = second.read_words::<u32>(&shards)?;
        assert!(words.into_iter().map(u32::from_le).eq([0x9234_5678]));
        assert!(first.read_words::<u32>(&shards).is_err());
        fs::OpenOptions::new().write(true).open(path)?.set_len(8)?;
        assert!(second.read_words::<u32>(&shards).is_err());
        Ok(())
    }

    #[test]
    fn seal_rejects_same_size_edits_to_either_shard() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shards: [(&str, &[u8]); 2] =
            [("a.safetensors", b"short"), ("b.safetensors", b"longer")];
        let seal = SnapshotSeal {
            schema: 1,
            repo: "fixture".into(),
            revision: "a".repeat(40),
            sha256: shards
                .iter()
                .map(|&(name, bytes)| (name.to_owned(), crate::sha256(bytes)))
                .collect(),
        };
        for &(name, bytes) in &shards {
            fs::write(dir.path().join(name), bytes)?;
        }
        seal.verify_with_split(dir.path(), 1)?;
        for (name, bytes) in shards {
            let path = dir.path().join(name);
            fs::write(&path, vec![b'!'; bytes.len()])?;
            let err = seal.verify_with_split(dir.path(), 1).unwrap_err();
            assert_eq!(err.to_string(), format!("snapshot digest mismatch: {name}"));
            fs::write(path, bytes)?;
        }
        Ok(())
    }

    #[test]
    fn stream_seal_checks_the_bytes_given_to_the_loader() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard = "model.safetensors";
        let path = dir.path().join(shard);
        let mut data = self::shard(
            json!({
                "z": {"dtype":"I8","shape":[2],"data_offsets":[0,2]},
                "a": {"dtype":"I8","shape":[3],"data_offsets":[2,5]}
            }),
            &[1, 2, 3, 4, 5],
        )?;
        fs::write(&path, &data)?;
        let archive = WeightArchive::open(dir.path())?;
        let digests = BTreeMap::from([(shard.into(), crate::sha256(&data))]);
        let (mut z, mut a) = (archive.open_tensor("z")?, archive.open_tensor("a")?);
        let mut byte = [0];
        z.read_exact(&mut byte)?;
        assert_eq!(byte, [1]);
        a.read_exact(&mut byte)?;
        assert_eq!(byte, [3]);
        z.read_exact(&mut byte)?;
        assert_eq!(byte, [2]);
        assert_eq!(z.read(&mut byte)?, 0);
        assert_eq!(archive.read_slice("a", 1, 2)?, [4, 5]);
        let mut remaining = [0; 2];
        a.read_exact(&mut remaining)?;
        assert_eq!(remaining, [4, 5]);

        for verified in [false, true] {
            let mut loaded = Vec::new();
            let load = |name: &str, tensor: &Tensor, input: &mut dyn Read| {
                let mut bytes = Vec::new();
                input.read_to_end(&mut bytes)?;
                assert_eq!(bytes.len() as u64, tensor.byte_len());
                loaded.push((name.to_owned(), bytes));
                Ok(())
            };
            if verified {
                archive.stream_verified(&digests, load)?;
            } else {
                archive.visit_in_file_order(load)?;
            }
            assert_eq!(
                loaded,
                [("z".into(), vec![1, 2]), ("a".into(), vec![3, 4, 5])]
            );
        }
        assert!(archive.visit_in_file_order(|_, _, _| Ok(())).is_err());
        assert!(archive.stream_verified(&digests, |_, _, _| Ok(())).is_err());

        let mut edited = data.clone();
        *edited.last_mut().unwrap() ^= 1;
        data.push(0);
        for changed in [edited, data] {
            fs::write(&path, changed)?;
            let err = archive
                .stream_verified(&digests, |_, _, input| {
                    io::copy(input, &mut io::sink())?;
                    Ok(())
                })
                .unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("snapshot digest mismatch: {shard}")
            );
        }
        Ok(())
    }

    #[test]
    fn rejects_overlapping_shard_spans_before_reading_any_tensor() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path();
        fs::write(p.join("tokenizer.json"), b"{}")?;
        fs::write(p.join("tokenizer_config.json"), b"{}")?;
        fs::write(
            p.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":128,
                "intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":1,
                "num_key_value_heads":1,"head_dim":128,"vocab_size":256,"max_position_embeddings":2048,
                "eos_token_id":1,"tie_word_embeddings":true,"rms_norm_eps":0.000001,"rope_theta":10000,
                "attention_bias":false,"hidden_act":"silu","use_sliding_window":false,
                "quantization_config":{"quant_method":"awq","version":"gemm","bits":4,"group_size":128,"zero_point":true}
            }))?,
        )?;
        let header = serde_json::to_vec(&json!({
            "a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},
            "b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}
        }))?;
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend(header);
        f.extend([0, 0]);
        fs::write(p.join("model.safetensors"), f)?;
        let err = Snapshot::open(p, None).unwrap_err();
        assert!(err.to_string().contains("overlapping"));
        Ok(())
    }
}
