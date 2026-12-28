//! FITQ 2.0 SafeTensors checkpoint (Morrowmake, https://github.com/Morrowmake/fitq).
mod codec;
use crate::{
    model::{Dtype, WeightArchive},
    sha256, sha256_file,
};
use anyhow::{Context, Result, ensure};
pub use codec::{Code, hadamard};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Exact,
    Signs,
}

#[derive(Debug, Deserialize)]
pub struct Shard {
    pub file: String,
    pub bytes: u64,
    pub data_offset: u64,
    pub sha256: String,
    pub group: Option<String>,
}
#[derive(Debug, Deserialize)]
struct Source {
    bytes: u64,
    sha256: String,
}
fn default_a8() -> Option<usize> {
    Some(128)
}
#[derive(Debug, Deserialize)]
pub struct Meta {
    pub snapshot: String,
    pub shards: Vec<Shard>,
    #[serde(default)]
    required_features: Vec<String>,
    #[serde(default = "default_a8")]
    pub a8_block_size: Option<usize>,
    partial: Value,
    trim: Option<Value>,
    names: BTreeMap<String, String>,
    #[serde(default)]
    source_files: BTreeMap<String, Source>,
    pub tensor_sha256: BTreeMap<String, String>,
    pub weights_sha256: String,
    pub signature: String,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub kind: Kind,
    pub layer: i32,
    pub parts: BTreeMap<String, String>,
    pub role: String,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub code: Option<Code>,
    pub effort: Option<String>,
    pub rot_in: Option<usize>,
    pub rot_out: Option<usize>,
    pub sign_in: Option<String>,
    pub unit: Option<f32>,
    pub n: Option<usize>,
    pub block: Option<usize>,
    pub tile_order: Option<String>,
    pub dtype: Option<Dtype>,
}
#[derive(Debug, Deserialize)]
pub struct Manifest {
    format: String,
    pub meta: Meta,
    pub tensors: BTreeMap<String, Record>,
    tile_order: String,
    version: u32,
}
fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|x| x.is_ascii_hexdigit() && !x.is_ascii_uppercase())
}
fn basename(s: &str) -> bool {
    !matches!(s, "" | "." | "..")
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

impl Record {
    pub fn matrix(&self) -> Result<(usize, usize)> {
        let [n, k] = self.shape.as_slice() else {
            anyhow::bail!("expected a FITQ matrix")
        };
        ensure!(
            *n > 0 && *k > 0 && n.checked_mul(*k).is_some(),
            "invalid FITQ matrix"
        );
        Ok((*n, *k))
    }
    pub fn expected(
        &self,
        name: &str,
        manifest: &Manifest,
    ) -> Result<Vec<(String, Dtype, Vec<usize>)>> {
        use Dtype::*;
        let mut spec = vec![];
        let mut part = |id: &str, suffix: &str, ty, shape| -> Result<()> {
            let physical = format!("{name}{suffix}");
            ensure!(
                self.parts.get(id) == Some(&physical),
                "wrong FITQ part {name}:{id}"
            );
            spec.push((physical, ty, shape));
            Ok(())
        };
        ensure!(
            self.shard < manifest.meta.shards.len() && self.shape.iter().all(|&d| d > 0),
            "invalid FITQ shape/shard"
        );
        if matches!(self.kind, Kind::Packed | Kind::PackedRow) {
            ensure!(
                self.unit.is_some_and(|u| u.is_normal() && u > 0.)
                    && self.effort.as_ref().is_some_and(|e| !e.is_empty())
                    && self.code.is_some(),
                "invalid code metadata"
            );
        } else {
            ensure!(
                self.unit.is_none() && self.code.is_none() && self.effort.is_none(),
                "unexpected code metadata"
            );
        }
        match self.kind {
            Kind::Exact => part(
                "data",
                "",
                self.dtype.context("missing exact dtype")?,
                self.shape.clone(),
            )?,
            Kind::Signs => {
                let n = self.n.context("missing sign length")?;
                let b = self.block.context("missing sign block")?;
                ensure!(
                    self.shape == [n] && b.is_power_of_two() && n % b == 0,
                    "invalid signs"
                );
                part("bits", ".signs", U32, vec![n.div_ceil(32)])?;
            }
            Kind::Packed | Kind::Plain8 => {
                let (n, k) = self.matrix()?;
                let ri = self.rot_in.context("missing input rotation")?;
                let ro = self.rot_out.context("missing output rotation")?;
                ensure!(
                    n % 16 == 0
                        && k % 16 == 0
                        && ri.is_power_of_two()
                        && ro.is_power_of_two()
                        && k % ri == 0
                        && n % ro == 0,
                    "invalid rotation block"
                );
                ensure!(
                    (ri == 1) == self.sign_in.is_none(),
                    "missing or unexpected input signs"
                );
                if let Some(key) = &self.sign_in {
                    let s = manifest.tensors.get(key).context("missing FITQ signs")?;
                    ensure!(
                        s.kind == Kind::Signs && s.n == Some(k) && s.block == Some(ri),
                        "invalid input signs"
                    );
                }
                if self.kind == Kind::Packed {
                    ensure!(
                        self.tile_order.as_deref() == Some("input_major"),
                        "unsupported tile order"
                    );
                    part(
                        "streams",
                        ".streams",
                        U32,
                        vec![k / 16, n / 16, self.code.unwrap().words()],
                    )?;
                } else {
                    part("u8", ".q", U8, vec![n, k])?;
                }
                part("s_row", ".s_row", F32, vec![n])?;
                if ro > 1 {
                    part("out_signs", ".out_signs", U32, vec![n.div_ceil(32)])?;
                }
            }
            Kind::Int8Row | Kind::PackedRow => {
                let (n, k) = self.matrix()?;
                part("scale", ".scales", F16, vec![n])?;
                if let Some(code) = self.code {
                    part("streams", ".streams", U32, vec![n, code.row_words(k)?])?;
                } else {
                    part("u8", ".q", U8, vec![n, k])?;
                }
            }
        }
        ensure!(spec.len() == self.parts.len(), "unexpected FITQ parts");
        Ok(spec)
    }
}
impl Manifest {
    pub fn read(root: &Path) -> Result<Self> {
        let path = root.join("fitq_manifest.json");
        let mut bytes = fs::read(&path)?;
        let sidecar = root.join("fitq_manifest.json.sha256");
        if sidecar.try_exists()? {
            ensure!(
                fs::read_to_string(sidecar)?.split_whitespace().next()
                    == Some(sha256(&bytes).as_str()),
                "FITQ manifest checksum mismatch"
            );
        }
        let raw: Self = serde_json::from_slice(&bytes)?;
        let m = &raw.meta;
        ensure!(
            raw.format == "FITQ"
                && raw.version == 2
                && matches!(m.snapshot.as_str(), "2.0" | "2.0-dev")
                && raw.tile_order == "input_major",
            "unsupported FITQ format"
        );
        ensure!(
            m.partial.is_null()
                && m.trim.is_none()
                && !raw.tensors.is_empty()
                && !m.shards.is_empty(),
            "partial or empty FITQ model"
        );
        ensure!(
            m.required_features.is_empty(),
            "unsupported FITQ required features: {:?}",
            m.required_features
        );
        ensure!(
            m.names.len() == 4
                && ["embedding", "experts", "head", "layers"]
                    .iter()
                    .all(|k| m.names.get(*k).is_some_and(|s| !s.is_empty())),
            "missing FITQ names"
        );
        ensure!(
            m.a8_block_size
                .is_none_or(|b| b >= 16 && b.is_power_of_two()),
            "invalid FITQ A8 block size"
        );
        ensure!(
            digest(&m.signature)
                && digest(&m.weights_sha256)
                && m.tensor_sha256.keys().eq(raw.tensors.keys())
                && m.tensor_sha256.values().all(|s| digest(s)),
            "invalid FITQ tensor digests"
        );
        let mut files = BTreeSet::new();
        for s in &m.shards {
            ensure!(
                basename(&s.file)
                    && s.file.ends_with(".safetensors")
                    && files.insert(&s.file)
                    && s.bytes % 16384 == 0
                    && s.data_offset % 256 == 0
                    && s.data_offset > 8
                    && s.data_offset < s.bytes
                    && digest(&s.sha256),
                "invalid FITQ shard {}",
                s.file
            );
        }
        let mut doc: Value = serde_json::from_slice(&bytes)?;
        // FITQ signs the original manifest byte stream with this value zeroed.
        let text = std::str::from_utf8(&bytes)?;
        let mut spans = text.match_indices(m.signature.as_str());
        let (pos, _) = spans.next().context("missing FITQ signature")?;
        ensure!(
            spans.next().is_none()
                && text[..pos]
                    .trim_end_matches('"')
                    .trim_end()
                    .strip_suffix(':')
                    .is_some_and(|s| s.trim_end().ends_with("\"signature\"")),
            "ambiguous FITQ signature"
        );
        bytes[pos..pos + 64].fill(b'0');
        ensure!(
            sha256(&bytes) == m.signature,
            "FITQ manifest signature mismatch"
        );
        ensure!(
            doc["meta"].get("sizes").is_none() && doc["meta"].get("stats").is_none(),
            "unexpected FITQ manifest stats"
        );
        let mut logical = doc["tensors"].take();
        drop(doc);
        for (name, v) in logical.as_object_mut().context("expected FITQ tensors")? {
            let r = &raw.tensors[name];
            r.expected(name, &raw)
                .with_context(|| format!("invalid FITQ record {name}"))?;
            let fields = v.as_object_mut().context("invalid FITQ tensor")?;
            fields.remove("shard");
            fields.remove("parts");
            if let Some(u) = r.unit {
                fields.insert("unit".into(), Value::String(format!("{:08x}", u.to_bits())));
            }
        }
        logical.sort_all_objects();
        let canonical = serde_json::json!({"tensor_sha256":m.tensor_sha256,"tensors":logical});
        ensure!(
            sha256(&serde_json::to_vec(&canonical)?) == m.weights_sha256,
            "FITQ logical weights digest mismatch"
        );
        Ok(raw)
    }

    pub fn open(root: &Path) -> Result<WeightArchive> {
        let m = Self::read(root)?;
        for (name, src) in &m.meta.source_files {
            ensure!(
                basename(name)
                    && !name.ends_with(".safetensors")
                    && !name.ends_with(".index.json")
                    && name != "fitq_manifest.json",
                "invalid FITQ source name"
            );
            let path = root.join(name);
            let stat = path.symlink_metadata()?;
            ensure!(
                stat.is_file() && stat.len() == src.bytes && sha256_file(&path)? == src.sha256,
                "FITQ source mismatch: {name}"
            );
        }
        let mut weights = WeightArchive::open_fitq(root)?;
        let mut used = BTreeSet::new();
        for s in &m.meta.shards {
            let path = root.join(&s.file);
            ensure!(
                weights.files.contains(&s.file) && path.metadata()?.len() == s.bytes,
                "FITQ shard size mismatch: {}",
                s.file
            );
            let mut b = [0u8; 8];
            std::io::Read::read_exact(&mut fs::File::open(path)?, &mut b)?;
            ensure!(
                u64::from_le_bytes(b).checked_add(8) == Some(s.data_offset),
                "FITQ header mismatch: {}",
                s.file
            );
        }
        for (name, r) in &m.tensors {
            for (key, ty, shape) in r.expected(name, &m)? {
                weights.require(&key, ty, &shape)?;
                ensure!(
                    weights.tensor(&key)?.shard == m.meta.shards[r.shard].file && used.insert(key),
                    "wrong or duplicate FITQ part: {name}"
                );
            }
        }
        ensure!(used.len() == weights.tensors.len(), "unclaimed FITQ tensor");
        weights.fitq = Some(Box::new(m));
        Ok(weights)
    }
    pub fn verify_shards(&self, weights: &WeightArchive) -> Result<()> {
        let digests = self
            .meta
            .shards
            .iter()
            .map(|s| (s.file.clone(), s.sha256.clone()))
            .collect();
        // Reuse the shard scan for the largest part of every logical tensor.
        // The other parts (signs and scales) may be out of physical order.
        let mut main = BTreeMap::new();
        for (name, record) in &self.tensors {
            let largest = record
                .parts
                .values()
                .max_by_key(|k| weights.tensors.get(*k).map(|t| t.byte_len()))
                .context("empty FITQ record")?;
            ensure!(
                main.insert(largest.as_str(), (name, record)).is_none(),
                "duplicate FITQ payload"
            );
        }
        let mut chunk = vec![0u8; 1024 * 1024];
        weights.stream_verified(&digests, |key, _, reader| {
            let Some((name, record)) = main.remove(key) else {
                std::io::copy(reader, &mut std::io::sink())?;
                return Ok(());
            };
            let mut hash = Sha256::new();
            let mut feed = |source: &mut dyn std::io::Read| -> Result<()> {
                loop {
                    let n = source.read(&mut chunk)?;
                    if n == 0 {
                        break;
                    }
                    hash.update(&chunk[..n]);
                }
                Ok(())
            };
            for part in record.parts.values() {
                if part == key {
                    feed(reader)?;
                } else {
                    feed(&mut weights.open_tensor(part)?)?;
                }
            }
            ensure!(
                hex::encode(hash.finalize()) == self.meta.tensor_sha256[name],
                "FITQ tensor checksum mismatch: {name}"
            );
            Ok(())
        })?;
        ensure!(main.is_empty(), "incomplete FITQ verification");
        Ok(())
    }
    pub fn get(&self, name: &str) -> Result<&Record> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing FITQ tensor {name}"))
    }
}
