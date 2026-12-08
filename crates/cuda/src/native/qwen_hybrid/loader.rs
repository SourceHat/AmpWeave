use super::{CudaSlice, Gpu, Plane, read_floats, read_half};
use crate::native::{
    exl3::PackedLinear,
    inkling::loader::{HalfWords, Stager},
};
use ampweave_core::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
    qwen_hybrid::{MtpLayout, TextPack},
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
};

pub(super) const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

#[derive(Default)]
struct Staged {
    packed: BTreeMap<String, Plane>,
    floats: BTreeMap<String, Vec<u8>>,
}

pub(super) struct Weights<'a> {
    gpu: &'a Gpu,
    archive: &'a WeightArchive,
    staged: Option<Staged>,
}

fn decode_floats(bytes: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::Bf16 | Dtype::F16 => {
            ensure!(bytes.len().is_multiple_of(2));
            bytes
                .chunks_exact(2)
                .map(|byte| {
                    let word = u16::from_le_bytes(byte.try_into().unwrap());
                    if dtype == Dtype::Bf16 {
                        bf16::from_bits(word).to_f32()
                    } else {
                        f16::from_bits(word).to_f32()
                    }
                })
                .collect()
        }
        Dtype::F32 => {
            ensure!(bytes.len().is_multiple_of(4));
            bytes
                .chunks_exact(4)
                .map(|byte| f32::from_le_bytes(byte.try_into().unwrap()))
                .collect()
        }
        _ => anyhow::bail!("invalid Qwen floating payload"),
    })
}

fn decode_half(bytes: &[u8], dtype: Dtype, offset: f32) -> Result<Vec<u16>> {
    if dtype == Dtype::F16 && offset == 0.0 {
        ensure!(bytes.len().is_multiple_of(2));
        return Ok(bytes
            .chunks_exact(2)
            .map(|word| u16::from_le_bytes(word.try_into().unwrap()))
            .collect());
    }
    Ok(decode_floats(bytes, dtype)?
        .into_iter()
        .map(|v| f16::from_f32(v + offset).to_bits())
        .collect())
}

impl<'a> Weights<'a> {
    pub(super) fn read(
        gpu: &'a Gpu,
        pack: &'a TextPack,
        draft: Option<&MtpLayout>,
    ) -> Result<Self> {
        let staged = if pack.is_streaming() {
            ensure!(
                cfg!(target_endian = "little"),
                "streamed Qwen weights require little endian"
            );
            let mut packed: BTreeSet<_> = pack
                .projections
                .keys()
                .chain(draft.into_iter().flat_map(|d| d.projections.keys()))
                .flat_map(|base| ["trellis", "suh", "svh"].map(|suffix| format!("{base}.{suffix}")))
                .collect();
            let mut floats: BTreeSet<_> = pack
                .float_members
                .iter()
                .chain(draft.into_iter().flat_map(|d| d.float_members.iter()))
                .cloned()
                .collect();
            ensure!(floats.remove(EMBEDDING), "missing Qwen embedding");
            let mut out = Staged::default();
            let scope = gpu.staging_scope();
            {
                let mut transfer = Stager::new(gpu)?;
                pack.stream_weights(|name, tensor, input| {
                    let bytes: usize = tensor.byte_len().try_into()?;
                    if name == EMBEDDING {
                        let len = if tensor.dtype == Dtype::F32 {
                            bytes / 2
                        } else {
                            bytes
                        };
                        // The verified reader hashes the raw block before conversion.
                        let mut half = HalfWords::new(input, tensor.dtype, true);
                        let buffer = transfer.upload(&mut half, len, |_| Ok(()))?;
                        out.packed.insert(name.to_owned(), buffer);
                    } else if packed.remove(name) {
                        let buffer = transfer.upload(input, bytes, |_| Ok(()))?;
                        out.packed.insert(name.to_owned(), buffer);
                    } else if floats.remove(name) {
                        let mut buffer = vec![0; bytes];
                        input.read_exact(&mut buffer)?;
                        out.floats.insert(name.to_owned(), buffer);
                    } else {
                        io::copy(input, &mut io::sink())?;
                    }
                    Ok(())
                })?;
            }
            scope.finish()?;
            ensure!(
                packed.is_empty() && floats.is_empty() && out.packed.contains_key(EMBEDDING),
                "incomplete streamed Qwen weights"
            );
            Some(out)
        } else {
            None
        };
        Ok(Self {
            gpu,
            archive: &pack.weights,
            staged,
        })
    }

    pub(super) fn packed(&mut self, name: &str, spec: LinearSpec) -> Result<PackedLinear> {
        let Some(staged) = &mut self.staged else {
            return PackedLinear::load(self.gpu, self.archive, name, spec.input, spec.output);
        };
        let mut take = |suffix| {
            staged
                .packed
                .remove(&format!("{name}.{suffix}"))
                .context("missing verified packed Qwen weight")
        };
        PackedLinear::from_device(spec, take("trellis")?, take("suh")?, take("svh")?)
    }

    pub(super) fn floats(&mut self, name: &str) -> Result<Vec<f32>> {
        let Some(staged) = &mut self.staged else {
            return read_floats(self.archive, name);
        };
        let bytes = staged
            .floats
            .remove(name)
            .context("missing verified Qwen float weight")?;
        decode_floats(&bytes, self.archive.tensor(name)?.dtype)
    }

    pub(super) fn fp32(&mut self, name: &str) -> Result<CudaSlice<f32>> {
        let values = self.floats(name)?;
        self.gpu.upload(&values)
    }

    pub(super) fn half(&mut self, name: &str, offset: f32) -> Result<Plane> {
        let Some(staged) = &mut self.staged else {
            return self.gpu.upload(&read_half(self.archive, name, offset)?);
        };
        if name == EMBEDDING {
            ensure!(offset == 0.0);
            return staged
                .packed
                .remove(name)
                .context("missing verified Qwen embedding");
        }
        let bytes = staged
            .floats
            .remove(name)
            .context("missing verified Qwen half weight")?;
        self.gpu.upload(&decode_half(
            &bytes,
            self.archive.tensor(name)?.dtype,
            offset,
        )?)
    }

    pub(super) fn finish(self) -> Result<()> {
        ensure!(
            self.staged
                .is_none_or(|staged| staged.packed.is_empty() && staged.floats.is_empty()),
            "unused verified Qwen weights"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn streamed_fp16_projections_keep_the_original_words() -> Result<()> {
        let values = [0_u16, 0x8000, 0x7e31, 0xf321, 0x0001];
        let bytes = values
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(decode_half(&bytes, Dtype::F16, 0.0)?, values);
        Ok(())
    }

    #[test]
    fn streamed_embedding_matches_the_eager_fp16_conversion() -> Result<()> {
        for dtype in [Dtype::F16, Dtype::Bf16, Dtype::F32] {
            let values = [0.0, -0.0, 1.0, -1.5, 1.0e-6, 0.333333, 8191.9];
            let mut source = Vec::new();
            for value in values {
                match dtype {
                    Dtype::F16 => source.extend(f16::from_f32(value).to_bits().to_le_bytes()),
                    Dtype::Bf16 => source.extend(bf16::from_f32(value).to_bits().to_le_bytes()),
                    Dtype::F32 => source.extend(value.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let expected = if dtype == Dtype::F16 {
                source.clone()
            } else {
                decode_floats(&source, dtype)?
                    .into_iter()
                    .flat_map(|v| f16::from_f32(v + 0.0).to_bits().to_le_bytes())
                    .collect()
            };
            let mut input = source.as_slice();
            let mut reader = HalfWords::new(&mut input, dtype, true);
            let mut out = vec![0; expected.len()];
            for block in out.chunks_mut(4) {
                reader.read_exact(block)?;
            }
            assert_eq!(out, expected);
            assert!(input.is_empty());
        }
        Ok(())
    }
}
