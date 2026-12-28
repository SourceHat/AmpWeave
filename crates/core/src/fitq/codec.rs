//! FITQ v2 circular trellis and planar fine bits (Morrowmake, FORMAT.md sections 2-4).
use anyhow::{Result, bail, ensure};
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
pub enum Code {
    Fq0p5 = 4,
    Fq0p75 = 6,
    Fq1 = 8,
    Fq1p25 = 10,
    Fq1p5 = 12,
    Fq1p75 = 14,
    Fq2 = 16,
    Fq2p5 = 20,
    Fq3 = 24,
    Fq3p5 = 28,
    Fq4 = 32,
    Fq4p5 = 36,
    Fq5 = 40,
    Fq5p5 = 44,
    Fq6 = 48,
}

impl Code {
    pub fn words(self) -> usize {
        self as usize
    }
    // lanes, state bits, stride, fine bits, scale, delta, centre
    fn spec(self) -> (usize, usize, usize, usize, u32, u32, f32) {
        use Code::*;
        match self {
            Fq0p5 => (16, 32, 8, 0, 1, 0, 1.5),
            Fq0p75 => (16, 32, 12, 0, 1, 0, 1.),
            Fq1 => (8, 32, 8, 0, 1, 0, 7.5),
            Fq1p25 => (8, 32, 10, 0, 1, 0, 15.),
            Fq1p5 => (8, 32, 12, 0, 1, 0, 15.),
            Fq1p75 => (4, 32, 7, 0, 1, 0, 15.),
            Fq2 => (4, 32, 8, 0, 1, 0, 22.5),
            Fq2p5 => (4, 32, 10, 0, 1, 0, 22.5),
            Fq3 => (4, 32, 8, 1, 1, 8, 19.),
            Fq3p5 => (4, 24, 6, 2, 1, 4, 21.),
            Fq4 => (4, 32, 8, 2, 1, 4, 28.5),
            Fq4p5 => (4, 32, 10, 2, 1, 4, 28.5),
            Fq5 => (4, 32, 8, 3, 4, 7, 114.5),
            Fq5p5 => (4, 24, 6, 4, 3, 4, 97.5),
            Fq6 => (4, 32, 8, 4, 3, 4, 120.),
        }
    }
    pub fn centre(self) -> f32 {
        self.spec().6
    }
    pub fn row_words(self, width: usize) -> Result<usize> {
        let (v, l, k, f, ..) = self.spec();
        let tail = width % 256;
        let n = tail / v;
        ensure!(
            width > 0
                && width.is_multiple_of(32)
                && tail.is_multiple_of(4 * v)
                && (n == 0 || n * k >= l),
            "invalid FITQ row width {width}"
        );
        Ok(width / 256 * self.words() + (n * k).div_ceil(32) + (n * f).div_ceil(8))
    }

    pub fn decode(self, words: &[u32], out: &mut [u8]) -> Result<()> {
        ensure!(
            words.len() == self.row_words(out.len())?,
            "FITQ ring size mismatch"
        );
        for (piece, dst) in words.chunks(self.words()).zip(out.chunks_mut(256)) {
            self.ring(piece, dst)?;
        }
        Ok(())
    }
    fn ring(self, words: &[u32], out: &mut [u8]) -> Result<()> {
        use Code::*;
        const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
        const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];
        let (v, l, k, f, sc, delta, _) = self.spec();
        let len = out.len() / v * k;
        let (ring, fine) = words.split_at(len.div_ceil(32));
        if !len.is_multiple_of(32) && ring[ring.len() - 1] << (len % 32) != 0 {
            bail!("nonzero FITQ tail padding");
        }
        let fold = |x: u32| x.wrapping_sub(15 * ((x >> 4) & 0x0f0f0f0f));
        for (t, step) in out.chunks_exact_mut(v).enumerate() {
            let pos = ((t + 1) * k + len - l) % len;
            let state = if len.is_multiple_of(32) {
                let j = pos / 32;
                let pair = ((ring[j] as u64) << 32) | ring[(j + 1) % ring.len()] as u64;
                ((pair << (pos % 32)) >> (64 - l)) as u32
            } else {
                (0..l).fold(0u32, |x, i| {
                    let b = (pos + i) % len;
                    (x << 1) | ((ring[b / 32] >> (31 - b % 32)) & 1)
                })
            };
            let a = state.wrapping_mul(K0[t % 4]);
            let b = state.wrapping_mul(K1[t % 4]);
            let detail = match f {
                0 => 0,
                1 | 2 | 4 => (fine[t * f / 8] >> (t * f % 8)) & (((1u32 << f) - 1) * 0x01010101),
                3 => {
                    let s = &fine[t / 8 * 3..];
                    match t % 8 {
                        6 => ((s[0] >> 6) & 0x03030303) | ((s[1] >> 4) & 0x04040404),
                        7 => ((s[1] >> 7) & 0x01010101) | ((s[2] >> 5) & 0x06060606),
                        j => (s[j / 2] >> (3 * (j % 2))) & 0x07070707,
                    }
                }
                _ => unreachable!(),
            };
            for (q, dst) in step.chunks_exact_mut(4).enumerate() {
                let coarse = match self {
                    Fq0p5 => (a >> (2 * q)) & 0x03030303,
                    Fq0p75 => (a.wrapping_sub((a >> 1) & 0x55555555) >> (2 * q)) & 0x03030303,
                    Fq1 => (a >> (4 * q)) & 0x0f0f0f0f,
                    Fq1p25 | Fq1p5 | Fq1p75 | Fq3 | Fq3p5 => fold(if q == 0 { a } else { b }),
                    Fq6 => fold(a) + fold(b),
                    _ => fold(a) + (b & 0x0f0f0f0f),
                };
                dst.copy_from_slice(&(coarse * sc + detail * delta).to_le_bytes());
            }
        }
        Ok(())
    }
}

pub fn hadamard(x: &mut [f32], block: usize) {
    for tile in x.chunks_exact_mut(block) {
        let mut span = 1;
        while span < block {
            for pair in tile.chunks_exact_mut(2 * span) {
                let (left, right) = pair.split_at_mut(span);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
            span *= 2;
        }
        let norm = (block as f32).sqrt().recip();
        tile.iter_mut().for_each(|v| *v *= norm);
    }
}
