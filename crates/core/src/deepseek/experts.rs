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
    moe_intermediate_size: usize,
    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    n_group: Option<usize>,
    topk_group: Option<usize>,
    routed_scaling_factor: f32,
    hidden_act: String,
    swiglu_limit: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertLayout {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub shared: usize,
    pub top: usize,
    pub scaling: f32,
    pub limit: f32,
}

impl ExpertLayout {
    pub fn open(model_dir: &Path) -> Result<Self> {
        let model: Model = serde_json::from_reader(File::open(model_dir.join("config.json"))?)?;
        let c = model.text_config;
        ensure!(
            model.model_type == "deepseek_v41"
                && c.scoring_func == "sqrtsoftplus"
                && c.topk_method == "noaux_tc"
                && c.norm_topk_prob
                && c.n_group.unwrap_or(1) == 1
                && c.topk_group.unwrap_or(1) == 1
                && c.hidden_act == "silu"
                && c.routed_scaling_factor.is_finite()
                && c.routed_scaling_factor > 0.
                && c.swiglu_limit.is_finite()
                && c.swiglu_limit > 0.
                && c.num_hidden_layers > 0
                && (1..=8).contains(&c.n_shared_experts),
            "unsupported DeepSeek V4.1 expert configuration"
        );
        Ok(Self {
            layers: c.num_hidden_layers,
            hidden: c.hidden_size,
            intermediate: c.moe_intermediate_size,
            experts: c.n_routed_experts,
            shared: c.n_shared_experts,
            top: c.num_experts_per_tok,
            scaling: c.routed_scaling_factor,
            limit: c.swiglu_limit,
        })
    }
}
