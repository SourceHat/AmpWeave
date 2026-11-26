use anyhow::{Result, ensure};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Default)]
struct RankedToken {
    key: u32,
    id: u32,
}

#[derive(Default)]
pub(crate) struct Sampler {
    order: Vec<RankedToken>,
    scratch: Vec<RankedToken>,
    weights: Vec<f64>,
}

impl Sampler {
    fn rank(&mut self, values: &[f32]) -> Result<()> {
        let ids = 0..u32::try_from(values.len())?;
        self.order.clear();
        self.order.reserve(values.len());
        let mut counts = [[0; 256]; 4];
        for (id, &value) in ids.zip(values) {
            let bits = value.to_bits();
            // Ascending keys give descending f32::total_cmp, even for signed zero.
            let key = if value.is_sign_negative() {
                bits
            } else {
                bits ^ 0x7fff_ffff
            };
            for (bins, digit) in counts.iter_mut().zip(key.to_le_bytes()) {
                bins[usize::from(digit)] += 1;
            }
            self.order.push(RankedToken { key, id });
        }
        self.scratch.resize(values.len(), RankedToken::default());
        // Stable byte passes preserve ascending token IDs for equal logits.
        for (byte, bins) in counts.into_iter().enumerate() {
            if bins.contains(&values.len()) {
                continue;
            }
            let shift = byte * 8;
            let mut offset = 0;
            let mut next = bins.map(|n| {
                let start = offset;
                offset += n;
                start
            });
            for &entry in &self.order {
                let index = &mut next[((entry.key >> shift) & 255) as usize];
                self.scratch[*index] = entry;
                *index += 1;
            }
            std::mem::swap(&mut self.order, &mut self.scratch);
        }
        Ok(())
    }

    pub(crate) fn sample(
        &mut self,
        values: &[f32],
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        ensure!(
            !values.is_empty() && values.iter().all(|v| v.is_finite()),
            "invalid logits"
        );
        let best = values
            .iter()
            .enumerate()
            .reduce(|a, b| if a.1 >= b.1 { a } else { b })
            .unwrap();
        if temperature == 0. {
            return Ok(best.0.try_into()?);
        }

        self.rank(values)?;
        self.weights.clear();
        self.weights.extend(
            self.order
                .iter()
                .map(|token| ((values[token.id as usize] - *best.1) as f64 / temperature).exp()),
        );
        let target = self.weights.iter().sum::<f64>() * top_p;
        let mut keep = 0.;
        let mut span = 0;
        for &w in &self.weights {
            keep += w;
            span += 1;
            if keep >= target {
                break;
            }
        }
        let mut point = rng.random::<f64>() * keep;
        for (token, &w) in self.order[..span].iter().zip(&self.weights) {
            point -= w;
            if point < 0. {
                return Ok(token.id);
            }
        }
        Ok(self.order[span - 1].id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn rank_preserves_total_order_and_ties_across_reuse() -> Result<()> {
        let mut rng = ChaCha8Rng::seed_from_u64(425);
        let mut values = (0..4096)
            .map(|_| f32::from_bits(rng.random::<u32>()))
            .filter(|v| v.is_finite())
            .collect::<Vec<_>>();
        values.extend([f32::MIN, f32::MAX, 0., -0., 1., -1., -1., -0., 0.]);
        let mut sampler = Sampler::default();
        for values in [&values[..], &[1., 1., 1.], &[0., -0., 0.], &values[..]] {
            let mut expected = (0..values.len() as u32).collect::<Vec<_>>();
            expected.sort_unstable_by(|&a, &b| {
                values[b as usize]
                    .total_cmp(&values[a as usize])
                    .then(a.cmp(&b))
            });
            sampler.rank(values)?;
            assert!(sampler.order.iter().map(|token| token.id).eq(expected));
        }
        Ok(())
    }
}
