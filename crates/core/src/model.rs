use crate::sha256_file;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    mem::size_of,
    path::{Component, Path, PathBuf},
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
    #[serde(rename = "I16")]
    I16,
    #[serde(rename = "I32")]
    I32,
}

impl Dtype {
    fn bytes(self) -> u64 {
        if self == Self::I32 { 4 } else { 2 }
    }
}

#[derive(Debug, Deserialize)]
struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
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
    fn reader(&self, dir: &Path) -> Result<File> {
        let mut file = File::open(local_file(dir, &self.shard)?)?;
        file.seek(SeekFrom::Start(self.offset))?;
        Ok(file)
    }

    fn read_words<T: Default + Clone + FromBytes + IntoBytes>(&self, dir: &Path) -> Result<Vec<T>> {
        let width = size_of::<T>() as u64;
        ensure!(
            self.dtype.bytes() == width,
            "tensor word width does not match dtype"
        );
        let mut file = self.reader(dir)?;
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
        ensure!(
            self.schema == 1 && !self.repo.is_empty() && hexadecimal(&self.revision, 40),
            "invalid snapshot seal"
        );
        let mut files = Vec::with_capacity(self.sha256.len());
        for (file, digest) in &self.sha256 {
            ensure!(hexadecimal(digest, 64), "invalid digest for {file}");
            let (path, metadata) = local_file_metadata(dir, file)?;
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
    dir: PathBuf,
    pub config: Qwen3,
    pub layout: Layout,
    pub tensors: BTreeMap<String, Tensor>,
    pub files: BTreeSet<String>,
}

fn local_file(dir: &Path, file: &str) -> Result<PathBuf> {
    Ok(local_file_metadata(dir, file)?.0)
}

fn local_file_metadata(dir: &Path, file: &str) -> Result<(PathBuf, fs::Metadata)> {
    let path = Path::new(file);
    ensure!(
        matches!(path.components().next(), Some(Component::Normal(_)))
            && path.components().count() == 1,
        "invalid snapshot filename"
    );
    let file = dir.join(path);
    let metadata = fs::symlink_metadata(&file)?;
    ensure!(
        metadata.file_type().is_file(),
        "expected regular snapshot file: {}",
        file.display()
    );
    Ok((file, metadata))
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
        let (shards, index) = match fs::symlink_metadata(dir.join("model.safetensors.index.json")) {
            Ok(_) => {
                let f = "model.safetensors.index.json";
                files.insert(f.into());
                #[derive(Deserialize)]
                struct Index {
                    weight_map: BTreeMap<String, String>,
                }
                let index: Index = serde_json::from_reader(File::open(local_file(&dir, f)?)?)?;
                ensure!(!index.weight_map.is_empty(), "empty shard index");
                (
                    index.weight_map.values().cloned().collect::<BTreeSet<_>>(),
                    Some(index.weight_map),
                )
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                (BTreeSet::from(["model.safetensors".into()]), None)
            }
            Err(e) => return Err(e.into()),
        };
        files.extend(shards.iter().cloned());
        if let Some(seal) = seal {
            for f in &files {
                ensure!(seal.sha256.contains_key(f), "unsealed snapshot file: {f}");
            }
        }
        let mut tensors = BTreeMap::new();
        for shard in shards {
            ensure!(
                shard.ends_with(".safetensors"),
                "unexpected weight shard suffix"
            );
            let mut f = File::open(local_file(&dir, &shard)?)?;
            let file_bytes = f.metadata()?.len();
            let mut size = [0; 8];
            f.read_exact(&mut size)?;
            let head_size = u64::from_le_bytes(size);
            ensure!(
                (2..=100_000_000).contains(&head_size) && head_size + 8 <= file_bytes,
                "invalid SafeTensors header length"
            );
            let base = head_size + 8;
            let mut raw = vec![0; head_size as usize];
            f.read_exact(&mut raw)?;
            let mut members: BTreeMap<String, Value> = serde_json::from_slice(&raw)?;
            members.remove("__metadata__");
            let mut spans = Vec::with_capacity(members.len());
            for (name, header) in members {
                let t: RawTensor = serde_json::from_value(header).with_context(|| name.clone())?;
                ensure!(
                    !t.shape.is_empty() && t.shape.iter().all(|&d| d > 0),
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
                if let Some(index) = &index {
                    ensure!(
                        index.get(&name) == Some(&shard),
                        "tensor {name} is in the wrong shard"
                    );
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
        }
        if let Some(index) = index {
            ensure!(
                index.len() == tensors.len(),
                "shard index references missing tensors"
            );
        }
        let snapshot = Self {
            dir,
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
        let mut f = t.reader(&self.dir)?;
        let mut buf = vec![0; t.bytes.try_into()?];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn read_tensor_u16(&self, name: &str) -> Result<Vec<u16>> {
        let mut words = self.tensor(name)?.read_words::<u16>(&self.dir)?;
        if cfg!(target_endian = "big") {
            words.iter_mut().for_each(|w| *w = u16::from_le(*w));
        }
        Ok(words)
    }

    pub fn read_tensor_u32(&self, name: &str) -> Result<Vec<u32>> {
        let mut words = self.tensor(name)?.read_words::<u32>(&self.dir)?;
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

    #[test]
    fn typed_reads_preserve_bits_and_require_the_expected_word_width() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard = "fixture.safetensors";
        let path = dir.path().join(shard);
        fs::write(&path, [99, 0x34, 0x12, 0xcd, 0xab, 0x78, 0x56, 0x34, 0x92])?;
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
        let words = first.read_words::<u16>(dir.path())?;
        assert!(words.into_iter().map(u16::from_le).eq([0x1234, 0xabcd]));
        let words = second.read_words::<u32>(dir.path())?;
        assert!(words.into_iter().map(u32::from_le).eq([0x9234_5678]));
        assert!(first.read_words::<u32>(dir.path()).is_err());
        fs::OpenOptions::new().write(true).open(path)?.set_len(8)?;
        assert!(second.read_words::<u32>(dir.path()).is_err());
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
