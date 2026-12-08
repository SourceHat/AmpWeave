//! HY4's original BF16 vocabulary weights and final iHC stream collapse.
use super::{Mixer, Site};
use crate::native::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    hy4::Checkpoint,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;

type Words = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_hy4_draft_float(stream: Ptr, src: Const, out: Ptr, n: usize) -> i32;
}

pub struct Embedding {
    vocab: usize,
    hidden: usize,
    streams: usize,
    weight: Words,
}

pub struct Head {
    vocab: usize,
    hidden: usize,
    streams: usize,
    eps: f32,
    collapse: Mixer,
    norm: Words,
    projection: Words,
}

fn vocab_weight(
    g: &Gpu,
    archive: &WeightArchive,
    name: &str,
    vocab: usize,
    hidden: usize,
) -> Result<Words> {
    archive.require(name, Dtype::Bf16, &[vocab, hidden])?;
    Stager::new(g)?.upload(
        &mut archive.open_tensor(name)?,
        archive.tensor(name)?.byte_len().try_into()?,
        |_| Ok(()),
    )
}

impl Embedding {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let t = &checkpoint.text;
        Ok(Self {
            vocab: t.vocab_size,
            hidden: t.hidden_size,
            streams: t.hc_mult,
            weight: vocab_weight(
                g,
                &checkpoint.weights,
                "model.embed_tokens.weight",
                t.vocab_size,
                t.hidden_size,
            )?,
        })
    }

    pub fn forward(&self, g: &Gpu, ids: &[u32]) -> Result<Words> {
        ensure!(
            (1..=4096).contains(&ids.len()) && ids.iter().all(|&id| (id as usize) < self.vocab),
            "invalid HY4 embedding rows"
        );
        let repeated = ids
            .iter()
            .flat_map(|&id| std::iter::repeat_n(id as i32, self.streams))
            .collect::<Vec<_>>();
        let mut streams = unsafe { g.overwritten(repeated.len() * self.hidden)? };
        g.gather(&repeated, &self.weight, &mut streams, self.hidden)?;
        Ok(streams)
    }

    pub(super) fn words(&self, g: &Gpu, ids: &[u32]) -> Result<Words> {
        ensure!(
            (1..=4096).contains(&ids.len()) && ids.iter().all(|&id| (id as usize) < self.vocab),
            "invalid HY4 draft embedding rows"
        );
        let ids = ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
        let mut output = unsafe { g.overwritten(ids.len() * self.hidden)? };
        g.gather(&ids, &self.weight, &mut output, self.hidden)?;
        Ok(output)
    }
}

impl Head {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let t = &checkpoint.text;
        let archive = &checkpoint.weights;
        archive.require("model.norm.weight", Dtype::Bf16, &[t.hidden_size])?;
        Ok(Self {
            vocab: t.vocab_size,
            hidden: t.hidden_size,
            streams: t.hc_mult,
            eps: t.rms_norm_eps,
            collapse: Mixer::load(g, archive, t, Site::Head)?,
            norm: g.upload(&archive.read_u16("model.norm.weight")?)?,
            projection: vocab_weight(g, archive, "lm_head.weight", t.vocab_size, t.hidden_size)?,
        })
    }

    /// Compute a hidden row only when the caller needs to score or draft it.
    pub fn collapse(
        &self,
        g: &Gpu,
        streams: &Words,
        actual_rows: usize,
        selected: &[i32],
    ) -> Result<Words> {
        let width = self.hidden * self.streams;
        ensure!(
            (1..=4096).contains(&selected.len())
                && actual_rows <= streams.len() / width
                && selected
                    .iter()
                    .all(|&row| row >= 0 && (row as usize) < actual_rows),
            "invalid HY4 head rows"
        );
        let n = selected.len();
        let mut input = unsafe { g.overwritten(n * width)? };
        g.gather(selected, streams, &mut input, width)?;
        let mut work = self.collapse.workspace(g, n)?;
        let mut output = unsafe { g.overwritten(n * self.hidden)? };
        g.norm(
            self.collapse.mix(g, &mut work, &input, n)?,
            &self.norm,
            &mut output,
            n,
            self.eps,
            false,
        )?;
        Ok(output)
    }

    pub fn logits(&self, g: &Gpu, hidden: &Words) -> Result<Words> {
        let rows = hidden.len() / self.hidden;
        ensure!(
            (1..=128).contains(&rows) && hidden.len() == rows * self.hidden,
            "invalid HY4 vocabulary projection rows"
        );
        let mut logits = unsafe { g.overwritten(rows * self.vocab)? };
        g.gemm(
            hidden,
            &self.projection,
            &mut logits,
            (rows, self.hidden, self.vocab),
            false,
            true,
        )?;
        Ok(logits)
    }

    pub fn score(&self, g: &Gpu, hidden: &Words) -> Result<Vec<Vec<f32>>> {
        Ok(g.download(&self.logits(g, hidden)?)?
            .chunks_exact(self.vocab)
            .map(|row| {
                row.iter()
                    .map(|&value| bf16::from_bits(value).to_f32())
                    .collect()
            })
            .collect())
    }

    pub(super) fn draft_greedy(&self, g: &Gpu, hidden: &Words) -> Result<Vec<Option<u32>>> {
        self.argmax(g, hidden, false)
    }

    pub(super) fn greedy(&self, g: &Gpu, hidden: &Words) -> Result<Vec<Option<u32>>> {
        self.argmax(g, hidden, true)
    }

    fn argmax(&self, g: &Gpu, hidden: &Words, target: bool) -> Result<Vec<Option<u32>>> {
        let rows = hidden.len() / self.hidden;
        ensure!(
            (1..=32).contains(&rows) && hidden.len() == rows * self.hidden,
            "invalid HY4 greedy vocabulary rows"
        );
        let mut logits = unsafe { g.overwritten::<f32>(rows * self.vocab)? };
        if target {
            let bf = self.logits(g, hidden)?;
            status(
                unsafe {
                    ampweave_hy4_draft_float(g.raw(), g.read(&bf), g.write(&mut logits), bf.len())
                },
                "HY4 target greedy logits",
            )?;
        } else {
            g.gemm(
                hidden,
                &self.projection,
                &mut logits,
                (rows, self.hidden, self.vocab),
                false,
                true,
            )?;
        }
        g.argmax(
            &logits,
            &mut unsafe { g.overwritten(rows * 32)? },
            &mut unsafe { g.overwritten(rows * 32)? },
            &mut unsafe { g.overwritten(rows)? },
            (rows, self.vocab),
        )
    }
}
