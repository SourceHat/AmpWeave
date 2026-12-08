use super::{LayerKind, TextConfig};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct LoopSettings {
    pub start: usize,
    pub end: usize,
    pub eval_count: usize,
    pub counts: Vec<usize>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Mhc {
    pub start: usize,
    pub end: usize,
    pub streams: usize,
    pub iterations: usize,
    pub fixed_identity: bool,
    #[serde(default = "one")]
    pub pre_scale: f32,
}

fn one() -> f32 {
    1.0
}

impl Mhc {
    pub fn contains(&self, physical: usize) -> bool {
        (self.start..self.end).contains(&physical)
    }

    pub fn coefficients(&self) -> usize {
        2 * self.streams
            + if self.fixed_identity {
                0
            } else {
                self.streams.pow(2)
            }
    }
}

/// A visit indexes the request state; its value indexes the shared weights.
pub struct Execution {
    order: Vec<usize>,
    attention: usize,
    recurrent: usize,
    mhc: Option<Mhc>,
}

impl Execution {
    pub fn linear(layers: &[LayerKind]) -> Self {
        Self::new(layers, (0..layers.len()).collect(), None)
    }

    pub fn looped(layers: &[LayerKind], looped: &LoopSettings, mhc: Option<Mhc>) -> Result<Self> {
        let &LoopSettings {
            start,
            end,
            eval_count,
            ref counts,
        } = looped;
        let n = layers.len();
        ensure!(
            start < end && end <= n && eval_count > 0 && counts == &[eval_count],
            "expected a fixed execution loop within the physical layers"
        );
        let n_visits = (end - start)
            .checked_mul(eval_count - 1)
            .and_then(|extra| n.checked_add(extra))
            .context("loop execution count overflow")?;
        ensure!(n_visits <= 256, "too many layer visits");
        if let Some(m) = mhc {
            ensure!(
                matches!(m.streams, 2 | 4)
                    && (1..=64).contains(&m.iterations)
                    && m.pre_scale.is_finite()
                    && m.pre_scale > 0.0
                    && [(0, start), (start, end), (end, n)]
                        .iter()
                        .any(|&(lo, hi)| lo <= m.start && m.start < m.end && m.end <= hi),
                "residual streams must start and finish in one loop phase"
            );
        }
        let mut order = Vec::with_capacity(n_visits);
        order.extend(0..start);
        for _ in 0..eval_count {
            order.extend(start..end);
        }
        order.extend(end..n);
        Ok(Self::new(layers, order, mhc))
    }

    fn new(layers: &[LayerKind], order: Vec<usize>, mhc: Option<Mhc>) -> Self {
        let attention = order
            .iter()
            .filter(|&&physical| layers[physical] == LayerKind::FullAttention)
            .count();
        Self {
            recurrent: order.len() - attention,
            order,
            attention,
            mhc,
        }
    }

    pub fn visits(&self) -> &[usize] {
        &self.order
    }

    pub fn mhc(&self) -> Option<&Mhc> {
        self.mhc.as_ref()
    }

    pub fn attention_visits(&self) -> usize {
        self.attention
    }

    pub fn recurrent_visits(&self) -> usize {
        self.recurrent
    }

    pub fn q8_bytes_per_token(&self, config: &TextConfig) -> usize {
        self.attention * config.q8_bytes_per_attention_visit()
    }

    pub fn recurrent_bytes_per_slot(&self, config: &TextConfig) -> usize {
        self.recurrent * config.recurrent_bytes_per_visit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use LayerKind::{FullAttention as A, LinearAttention as R};

    #[test]
    fn repeated_weights_have_independent_attention_and_recurrent_visits() -> Result<()> {
        let layers = [A, R, A, R, R, A];
        let settings = LoopSettings {
            start: 1,
            end: 4,
            eval_count: 3,
            counts: vec![3],
        };
        let mhc = Mhc {
            start: 1,
            end: 4,
            streams: 2,
            fixed_identity: false,
            iterations: 20,
            pre_scale: 1.0,
        };
        let plan = Execution::looped(&layers, &settings, Some(mhc))?;
        assert_eq!(plan.visits(), &[0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5]);
        assert_eq!((plan.attention_visits(), plan.recurrent_visits()), (5, 7));
        assert_eq!(plan.mhc().unwrap().coefficients(), 8);
        assert!(Execution::looped(&layers, &settings, Some(Mhc { end: 5, ..mhc })).is_err());
        let variable = LoopSettings {
            counts: vec![1, 3],
            ..settings
        };
        assert!(Execution::looped(&layers, &variable, None).is_err());
        Ok(())
    }
}
