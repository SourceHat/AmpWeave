//! Experimental NemoSand conditional-memory sidecar primitives.
//!
//! NemoSand is deliberately opt-in.  This module owns only the portable hash
//! bridge and read-only Q8_0 row access; deployment paths decide whether to
//! attach an adapter to a model.  No Meshify or GPU identity is embedded here.

use super::Gpu;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::f16;
use serde::Deserialize;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

const ROW_BYTES: usize = 272;
const HEADS_PER_NGRAM: usize = 8;
const NGRAM_SIZE: usize = 4;
const COLS: usize = 24;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    TrueHash,
    ShuffledHash,
}

#[derive(Debug, Deserialize)]
struct Meta {
    engram_ne1: u64,
    engram_data_offset: u64,
    engram_row_bytes: u64,
    token_map_size: usize,
    engram_pad_mapped_id: u32,
    layer_multipliers_u64: [u64; 8],
    head_offsets: Vec<u32>,
    head_vocab_sizes: Vec<u32>,
}

/// Read-only donor Engram table and exact rolling hash metadata.
pub struct Sidecar {
    file: File,
    path: PathBuf,
    rows: u64,
    data_offset: u64,
    row_bytes: usize,
    token_map: Vec<u32>,
    multipliers: [u64; 4],
    offsets: [u32; COLS],
    primes: [u32; COLS],
    pad: u32,
    mode: Mode,
    seed: u64,
}

/// Experimental adapter-backed injection path. It validates the published
/// M4-Sparse binary shapes and keeps the large Engram table read-only.
pub struct Runtime {
    sidecar: Sidecar,
    kv: CudaSlice<u16>,
    kv_input: usize,
    kv_output: usize,
    gate: CudaSlice<u16>,
    hidden: usize,
}

impl Runtime {
    pub fn load(
        gpu: &Gpu,
        meta: impl AsRef<Path>,
        token_map: impl AsRef<Path>,
        engram: impl AsRef<Path>,
        adapter_dir: impl AsRef<Path>,
        mode: Mode,
        seed: u64,
    ) -> Result<Self> {
        let sidecar = Sidecar::open(meta, token_map, engram, mode, seed)?;
        let input = 6144usize;
        let hidden = 3072usize;
        let raw_kv = std::fs::read(adapter_dir.as_ref().join("adapter_m4mx_slot0_kv_f16.bin"))?;
        ensure!(
            raw_kv.len().is_multiple_of(2) && raw_kv.len() / 2 / input >= hidden * 3,
            "NemoSand adapter KV shape is incompatible"
        );
        let output = raw_kv.len() / 2 / input;
        let src = raw_kv
            .chunks_exact(2)
            .map(|x| u16::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut transposed = vec![0u16; input * output];
        for o in 0..output {
            for i in 0..input {
                transposed[i * output + o] = src[o * input + i];
            }
        }
        let raw_gate = std::fs::read(adapter_dir.as_ref().join("adapter_m4mx_slot0_gate_f32.bin"))?;
        ensure!(
            raw_gate.len() == hidden * 3 * 4,
            "NemoSand gate shape must be [3, hidden]"
        );
        let gate = raw_gate
            .chunks_exact(4)
            .map(|x| f16::from_f32(f32::from_le_bytes(x.try_into().unwrap())).to_bits())
            .collect::<Vec<_>>();
        Ok(Self {
            sidecar,
            kv: gpu.upload(&transposed)?,
            kv_input: input,
            kv_output: output,
            gate: gpu.upload(&gate)?,
            hidden,
        })
    }

    pub fn inject(
        &mut self,
        gpu: &Gpu,
        token_ids: &[u32],
        hidden_state: &[f32],
        alpha: f32,
        tau: f32,
        stream_mask: [f32; 3],
    ) -> Result<Vec<f32>> {
        ensure!(
            hidden_state.len() == self.hidden,
            "NemoSand hidden width mismatch"
        );
        let ids = self.sidecar.row_ids(token_ids, 0)?;
        let mut row = vec![0.0f32; self.kv_input];
        let mut tmp = [0.0f32; 256];
        for (col, rid) in ids.iter().enumerate() {
            self.sidecar.read_row(*rid, &mut tmp)?;
            row[col * 256..(col + 1) * 256].copy_from_slice(&tmp);
        }
        let input = gpu.upload(
            &row.iter()
                .map(|x| f16::from_f32(*x).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let mut projected: CudaSlice<f32> = gpu.zeros(self.kv_output)?;
        gpu.gemm(
            &input,
            &self.kv,
            &mut projected,
            (1, self.kv_input, self.kv_output),
            true,
            true,
        )?;
        let x = gpu.upload(
            &hidden_state
                .iter()
                .map(|v| f16::from_f32(*v).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let mut gate_out: CudaSlice<f32> = gpu.zeros(3)?;
        gpu.gemm(
            &x,
            &self.gate,
            &mut gate_out,
            (1, self.hidden, 3),
            true,
            true,
        )?;
        let projected = gpu.download(&projected)?;
        let gates = gpu.download(&gate_out)?;
        let mut out = vec![0.0; self.hidden * 3];
        for s in 0..3 {
            let g = 1.0 / (1.0 + (-gates[s]).exp());
            let scale = alpha * stream_mask[s] * (g - tau).max(0.0);
            for d in 0..self.hidden {
                out[s * self.hidden + d] = projected[s * self.hidden + d] * scale;
            }
        }
        Ok(out)
    }
}

impl Sidecar {
    pub fn open(
        meta_path: impl AsRef<Path>,
        token_map_path: impl AsRef<Path>,
        sidecar_path: impl AsRef<Path>,
        mode: Mode,
        seed: u64,
    ) -> Result<Self> {
        let meta: Meta = serde_json::from_slice(&std::fs::read(meta_path)?)?;
        ensure!(
            meta.engram_row_bytes == ROW_BYTES as u64,
            "unsupported NemoSand row geometry"
        );
        ensure!(meta.token_map_size > 0, "empty NemoSand token map");
        let mut map_bytes = std::fs::read(token_map_path)?;
        ensure!(
            map_bytes.len() == meta.token_map_size * 4,
            "NemoSand token-map size mismatch"
        );
        let token_map = map_bytes
            .chunks_exact_mut(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let file = File::open(sidecar_path.as_ref())?;
        let size = file.metadata()?.len();
        ensure!(
            size >= meta.engram_data_offset + meta.engram_ne1 * ROW_BYTES as u64,
            "NemoSand sidecar is truncated"
        );
        let mut primes = [0u32; COLS];
        ensure!(
            meta.head_offsets.len() == COLS && meta.head_vocab_sizes.len() == COLS,
            "NemoSand metadata column count mismatch"
        );
        for (i, (&off, &end)) in meta
            .head_offsets
            .iter()
            .zip(meta.head_vocab_sizes.iter())
            .enumerate()
        {
            ensure!(end > off, "invalid NemoSand bucket");
            primes[i] = end - off;
        }
        Ok(Self {
            file,
            path: sidecar_path.as_ref().to_owned(),
            rows: meta.engram_ne1,
            data_offset: meta.engram_data_offset,
            row_bytes: ROW_BYTES,
            token_map,
            multipliers: meta.layer_multipliers_u64[..4].try_into().unwrap(),
            offsets: meta.head_offsets.try_into().unwrap(),
            primes,
            pad: meta.engram_pad_mapped_id,
            mode,
            seed,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn row_count(&self) -> u64 {
        self.rows
    }

    pub fn row_ids(&self, token_ids: &[u32], slot: usize) -> Result<[u64; COLS]> {
        ensure!(slot < 2, "NemoSand supports two adapter slots");
        let mut toks = [self.pad as u64; NGRAM_SIZE];
        let mut blocked = token_ids.is_empty();
        for (shift, dst) in toks.iter_mut().enumerate() {
            let Some(&id) = token_ids.iter().rev().nth(shift) else {
                break;
            };
            let mapped = self.token_map.get(id as usize).copied();
            if let Some(mapped) = mapped {
                if !blocked {
                    *dst = mapped as u64;
                }
            } else {
                blocked = true;
            }
        }
        let mut out = [0u64; COLS];
        let mut rolling = toks[0].wrapping_mul(self.multipliers[0]);
        for order in 1..NGRAM_SIZE {
            rolling ^= toks[order].wrapping_mul(self.multipliers[order]);
            for h in 0..HEADS_PER_NGRAM {
                let col = (order - 1) * HEADS_PER_NGRAM + h;
                let mut row = self.offsets[col] as u64 + rolling % self.primes[col] as u64;
                if self.mode == Mode::ShuffledHash {
                    let mut x = (row - self.offsets[col] as u64).wrapping_add(
                        0x9e3779b97f4a7c15u64.wrapping_mul(
                            self.seed
                                .wrapping_mul(64)
                                .wrapping_add((slot * COLS + col + 1) as u64),
                        ),
                    );
                    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                    row = self.offsets[col] as u64 + (x ^ (x >> 31)) % self.primes[col] as u64;
                }
                out[col] = row;
            }
        }
        Ok(out)
    }

    pub fn read_row(&mut self, row: u64, out: &mut [f32; 256]) -> Result<()> {
        ensure!(row < self.rows, "NemoSand row out of range");
        let mut bytes = [0u8; ROW_BYTES];
        self.file.seek(SeekFrom::Start(
            self.data_offset + row * self.row_bytes as u64,
        ))?;
        self.file.read_exact(&mut bytes)?;
        for block in 0..8 {
            let scale = half_to_f32(u16::from_le_bytes(
                bytes[block * 34..block * 34 + 2].try_into().unwrap(),
            ));
            for i in 0..32 {
                out[block * 32 + i] = scale * bytes[block * 34 + 2 + i] as i8 as f32;
            }
        }
        Ok(())
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let value = if exp == 0 {
        (frac as f32) * 2f32.powi(-24)
    } else if exp == 31 {
        f32::NAN
    } else {
        (1.0 + frac as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
    };
    if sign != 0 { -value } else { value }
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_decoder_handles_q8_scale() {
        assert!((super::half_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((super::half_to_f32(0xbc00) + 1.0).abs() < 1e-6);
    }
}
