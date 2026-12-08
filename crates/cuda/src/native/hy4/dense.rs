//! BF16 feed-forward projections for HY4's dense layer and shared expert.
use crate::native::{Gpu, inkling::loader::Stager};
use ampweave_core::{
    hy4::{Mlp, Text},
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Plane = CudaSlice<u16>;

pub struct DenseMlp {
    hidden: usize,
    intermediate: usize,
    gate: Plane,
    up: Plane,
    down: Plane,
    norm: Option<(Plane, f32)>,
}

pub struct DenseWorkspace {
    rows: usize,
    gate: Plane,
    up: Plane,
    combined: Plane,
    normalized: Option<Plane>,
}

impl DenseMlp {
    pub fn load(g: &Gpu, weights: &WeightArchive, text: &Text, layer: usize) -> Result<Self> {
        ensure!(
            text.mlp_layer_types.get(layer) == Some(&Mlp::Dense),
            "HY4 dense MLP requires a dense layer"
        );
        Self::load_weights(
            g,
            weights,
            &format!("model.layers.{layer}.mlp"),
            text.hidden_size,
            text.intermediate_size,
            Some(text.rms_norm_eps),
        )
    }

    pub(super) fn load_weights(
        g: &Gpu,
        weights: &WeightArchive,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
        norm: Option<f32>,
    ) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little")
                && [hidden, intermediate]
                    .into_iter()
                    .all(|x| (1..=32768).contains(&x))
                && norm.is_none_or(|eps| eps.is_finite() && eps > 0.),
            "invalid HY4 dense MLP geometry"
        );
        let mut stager = Stager::new(g)?;
        let mut get = |suffix, shape: &[usize]| {
            let name = format!("{prefix}.{suffix}.weight");
            weights.require(&name, Dtype::Bf16, shape)?;
            stager.upload(
                &mut weights.open_tensor(&name)?,
                weights.tensor(&name)?.byte_len().try_into()?,
                |_| Ok(()),
            )
        };
        let shape = [intermediate, hidden];
        Ok(Self {
            hidden,
            intermediate,
            gate: get("gate_proj", &shape)?,
            up: get("up_proj", &shape)?,
            down: get("down_proj", &[hidden, intermediate])?,
            norm: norm
                .map(|eps| Ok::<_, anyhow::Error>((get("post_fc2_norm", &[hidden])?, eps)))
                .transpose()?,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize) -> Result<DenseWorkspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid HY4 dense MLP workspace"
        );
        Ok(DenseWorkspace {
            rows,
            gate: unsafe { g.overwritten(rows * self.intermediate)? },
            up: unsafe { g.overwritten(rows * self.intermediate)? },
            combined: unsafe { g.overwritten(rows * self.hidden)? },
            normalized: self
                .norm
                .as_ref()
                .map(|_| unsafe { g.overwritten(rows * self.hidden) })
                .transpose()?,
        })
    }

    pub fn forward<'a>(
        &self,
        g: &Gpu,
        w: &'a mut DenseWorkspace,
        x: &Plane,
        rows: usize,
    ) -> Result<&'a Plane> {
        self.forward_lanes(g, w, x, rows, &[])
    }

    pub(super) fn forward_lanes<'a>(
        &self,
        g: &Gpu,
        w: &'a mut DenseWorkspace,
        x: &Plane,
        rows: usize,
        lanes: &[usize],
    ) -> Result<&'a Plane> {
        let (h, m) = (self.hidden, self.intermediate);
        ensure!(
            (1..=w.rows).contains(&rows) && rows <= x.len() / h,
            "invalid HY4 dense MLP batch"
        );
        g.gemm_bf16_lanes(x, &self.gate, &mut w.gate, (rows, h, m), lanes)?;
        g.gemm_bf16_lanes(x, &self.up, &mut w.up, (rows, h, m), lanes)?;
        g.elementwise(&mut w.gate, &w.up, rows * m, true, false)?;
        g.gemm_bf16_lanes(&w.gate, &self.down, &mut w.combined, (rows, m, h), lanes)?;
        match (&self.norm, &mut w.normalized) {
            (Some((norm, eps)), Some(out)) => {
                g.norm(&w.combined, norm, out, rows, *eps, false)?;
                Ok(out)
            }
            (None, None) => Ok(&w.combined),
            _ => anyhow::bail!("HY4 dense MLP workspace has different norm"),
        }
    }
}
