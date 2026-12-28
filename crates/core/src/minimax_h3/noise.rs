//! CPU generation noise in the saved H3 recipe's MT19937 draw order.
use anyhow::{Result, ensure};

pub struct CpuNormal {
    state: [u32; 624],
    index: usize,
}

impl CpuNormal {
    pub fn new(seed: u64) -> Self {
        let mut state = [0; 624];
        state[0] = seed as u32;
        for i in 1..state.len() {
            let cur = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(cur ^ (cur >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn word(&mut self) -> u32 {
        if self.index == self.state.len() {
            for i in 0..self.state.len() {
                let next = self.state[(i + 1) % 624];
                let bits = (self.state[i] & 0x8000_0000) | (next & 0x7fff_ffff);
                let parity = if bits & 1 == 0 { 0 } else { 0x9908_b0df };
                self.state[i] = self.state[(i + 397) % 624] ^ (bits >> 1) ^ parity;
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c_5680;
        x ^= (x << 15) & 0xefc6_0000;
        x ^ (x >> 18)
    }

    fn uniformly(&mut self, out: &mut [f32]) {
        for x in out {
            *x = (self.word() & 0x00ff_ffff) as f32 * (1. / 16_777_216.);
        }
    }

    /// Keep the tensor packing and draw consumption of the reference, including
    /// the overwritten last 16 values for a partial block. Transcendental
    /// rounding can differ from the reference's CPU SIMD kernels.
    pub fn fill(&mut self, out: &mut [f32]) -> Result<()> {
        ensure!(
            out.len() >= 16,
            "H3 CPU noise tensor must have at least 16 values"
        );
        self.uniformly(out);
        for group in out.chunks_exact_mut(16) {
            normal_16(group);
        }
        let len = out.len();
        if !len.is_multiple_of(16) {
            let tail = &mut out[len - 16..];
            self.uniformly(tail);
            normal_16(tail);
        }
        Ok(())
    }
}

fn normal_16(out: &mut [f32]) {
    for i in 0..8 {
        let r = (-2. * (1. - out[i]).ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * out[i + 8]).sin_cos();
        out[i] = r * c;
        out[i + 8] = r * s;
    }
}
