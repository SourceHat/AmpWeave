use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Model {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    num_hidden_layers: usize,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f32,
    rms_norm_eps: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualLayout {
    hidden: usize,
    streams: usize,
    layers: usize,
    iterations: usize,
    gate_epsilon: f32,
    norm_epsilon: f32,
}

impl ResidualLayout {
    pub fn open(dir: &Path) -> Result<Self> {
        let m: Model = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let c = m.text_config;
        ensure!(
            m.model_type == "deepseek_v41"
                && (128..=16384).contains(&c.hidden_size)
                && (1..=256).contains(&c.num_hidden_layers)
                && (1..=8).contains(&c.hc_mult)
                && (1..=64).contains(&c.hc_sinkhorn_iters)
                && c.hc_eps.is_finite()
                && c.hc_eps > 0.0
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0,
            "invalid DeepSeek V4.1 residual layout"
        );
        Ok(Self {
            hidden: c.hidden_size,
            streams: c.hc_mult,
            layers: c.num_hidden_layers,
            iterations: c.hc_sinkhorn_iters,
            gate_epsilon: c.hc_eps,
            norm_epsilon: c.rms_norm_eps,
        })
    }

    pub fn hidden(self) -> usize {
        self.hidden
    }
    pub fn streams(self) -> usize {
        self.streams
    }
    pub fn layers(self) -> usize {
        self.layers
    }
    pub fn iterations(self) -> usize {
        self.iterations
    }
    pub fn gate_epsilon(self) -> f32 {
        self.gate_epsilon
    }
    pub fn norm_epsilon(self) -> f32 {
        self.norm_epsilon
    }
    pub fn stream_width(self) -> usize {
        self.hidden * self.streams
    }
    pub fn gates(self) -> usize {
        self.streams * (2 + self.streams)
    }
}
