use crate::model::{Dtype, WeightArchive};
use anyhow::{Result, ensure};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[repr(i32)]
#[serde(rename_all = "snake_case")]
pub enum Codebook {
    Default = 0,
    Mcg = 1,
    Mul1 = 2,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct LinearSpec {
    pub input: usize,
    pub output: usize,
    pub tile_words: usize,
    pub codebook: Codebook,
}

impl LinearSpec {
    pub fn new(input: usize, output: usize, tile_words: usize, codebook: Codebook) -> Result<Self> {
        ensure!(
            input > 0 && output > 0 && input.is_multiple_of(128) && output.is_multiple_of(128),
            "invalid EXL3 linear geometry"
        );
        ensure!(
            (16..=128).contains(&tile_words)
                && (tile_words.is_multiple_of(16)
                    || (codebook == Codebook::Mul1 && matches!(tile_words, 24 | 40 | 56))),
            "unsupported EXL3 tile size"
        );
        let spec = Self {
            input,
            output,
            tile_words,
            codebook,
        };
        ensure!(spec.words().is_some(), "EXL3 tensor size overflow");
        Ok(spec)
    }

    pub fn words(&self) -> Option<usize> {
        (self.input / 16)
            .checked_mul(self.output / 16)?
            .checked_mul(self.tile_words)
    }

    pub fn inspect(
        weights: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        let key = |suffix: &str| format!("{name}.{suffix}");
        let mul1 = weights.tensors.contains_key(&key("mul1"));
        let mcg = weights.tensors.contains_key(&key("mcg"));
        let codebook = match (mul1, mcg) {
            (true, false) => {
                weights.require(&key("mul1"), Dtype::I32, &[])?;
                Codebook::Mul1
            }
            (false, true) => {
                weights.require(&key("mcg"), Dtype::I32, &[])?;
                Codebook::Mcg
            }
            (false, false) => Codebook::Default,
            (true, true) => anyhow::bail!("conflicting EXL3 codebooks: {name}"),
        };
        let trellis = weights.tensor(&key("trellis"))?;
        ensure!(
            trellis.shape.len() == 3,
            "invalid EXL3 trellis rank: {name}"
        );
        let spec = Self::new(input, output, trellis.shape[2], codebook)?;
        weights.require(
            &key("trellis"),
            Dtype::I16,
            &[input / 16, output / 16, spec.tile_words],
        )?;
        weights.require(&key("suh"), Dtype::F16, &[input])?;
        weights.require(&key("svh"), Dtype::F16, &[output])?;
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_trellis_size_and_codebook() -> Result<()> {
        assert_eq!(
            LinearSpec::new(128, 256, 128, Codebook::Mul1)?.words(),
            Some(16384)
        );
        assert_eq!(
            LinearSpec::new(128, 256, 56, Codebook::Mul1)?.words(),
            Some(7168)
        );
        assert!(LinearSpec::new(128, 256, 56, Codebook::Default).is_err());
        assert!(LinearSpec::new(128, 256, 72, Codebook::Mul1).is_err());
        assert!(LinearSpec::new(128, 257, 128, Codebook::Mul1).is_err());
        Ok(())
    }
}
