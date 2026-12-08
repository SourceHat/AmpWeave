//! Flash Next's token-conditioned embedding and incremental convolution.
use super::{NgramExpand, UploadedRows, pipeline::Segment};
use crate::native::{Const, Gpu, Ptr, glm5::linear::half_words, status};
use ampweave_core::{
    flash_next::{NgramTable, PleReadAhead},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut};
use std::ops::Range;

type Plane = CudaSlice<u16>;

#[repr(C)]
struct Call {
    key: Const,
    value: Const,
    kernel: Const,
    norm_key: Const,
    norm_query: Const,
    norm_conv: Const,
    state: Ptr,
    gate: Ptr,
    current: Ptr,
    history: Ptr,
    rows: i32,
    streams: i32,
    hidden: i32,
    taps: i32,
    dilation: i32,
    position: i32,
    ring: i32,
    eps: f32,
}

unsafe extern "C" {
    fn ampweave_flash_next_ple(stream: Ptr, call: *const Call) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    streams: usize,
    taps: usize,
    dilation: usize,
    embed: usize,
}

impl Shape {
    fn width(self) -> usize {
        self.hidden * self.streams
    }

    fn window(self) -> usize {
        (self.taps - 1) * self.dilation
    }
}

pub struct Ple {
    shape: Shape,
    eps: f32,
    reader: PleReadAhead,
    expand: NgramExpand,
    key: Plane,
    value: Plane,
    kernel: Plane,
    norm_key: Plane,
    norm_query: Plane,
    norm_conv: Plane,
}

pub struct Workspace {
    shape: Shape,
    rows: usize,
    key: Plane,
    value: Plane,
    current: Plane,
    gate: CudaSlice<f32>,
}

pub struct History {
    shape: Shape,
    processed: usize,
    rewind: usize,
    ring: Plane,
}

impl History {
    pub fn reset(&mut self) {
        // The causal kernel never reads positions before the new sequence.
        self.processed = 0;
    }

    pub fn copy_from(&mut self, gpu: &Gpu, source: &Self) -> Result<()> {
        ensure!(
            self.shape == source.shape && self.rewind == source.rewind,
            "incompatible Flash Next PLE state"
        );
        gpu.stream.memcpy_dtod(&source.ring, &mut self.ring)?;
        self.processed = source.processed;
        Ok(())
    }
}

impl Ple {
    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        table: NgramTable,
        (hidden, streams, taps, eps): (usize, usize, usize, f32),
    ) -> Result<Self> {
        let layout = &table.layout;
        let shape = Shape {
            hidden,
            streams,
            taps,
            dilation: layout.ngram_size,
            embed: layout.heads * layout.channels_per_head,
        };
        ensure!(
            (1..=16384).contains(&hidden)
                && (1..=8).contains(&streams)
                && (2..=16).contains(&taps)
                && (1..=16384).contains(&shape.embed)
                && eps > 0.
                && eps.is_finite(),
            "invalid Flash Next PLE geometry"
        );
        let prefix = format!("model.language_model.layers.{}.ple", layout.layer);
        let width = shape.width();
        let read = |part, dtype, dims: &[usize]| -> Result<Plane> {
            let name = format!("{prefix}.{part}.weight");
            archive.require(&name, dtype, dims)?;
            gpu.upload(&archive.read_u16(&name)?)
        };
        let half = |part, dims: &[usize]| -> Result<Plane> {
            let name = format!("{prefix}.{part}.weight");
            gpu.upload(&half_words(archive, &name, dims)?)
        };
        let expand = NgramExpand::new(gpu, layout, &table.bias)?;
        Ok(Self {
            shape,
            eps,
            reader: PleReadAhead::new(table),
            expand,
            key: half("key_proj", &[width, shape.embed])?,
            value: half("value_proj", &[hidden, shape.embed])?,
            kernel: half("conv1d", &[width, 1, taps])?,
            norm_key: read("norm_key", Dtype::Bf16, &[width])?,
            norm_query: read("norm_query", Dtype::Bf16, &[width])?,
            norm_conv: read("norm_conv", Dtype::Bf16, &[width])?,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid Flash Next PLE workspace rows"
        );
        let shape = self.shape;
        Ok(Workspace {
            shape,
            rows,
            key: gpu.zeros(rows * shape.width())?,
            value: gpu.zeros(rows * shape.hidden)?,
            current: gpu.zeros(rows * shape.width())?,
            gate: gpu.zeros(rows * shape.streams)?,
        })
    }

    pub fn history(&self, gpu: &Gpu) -> Result<History> {
        self.history_with_rewind(gpu, 0)
    }

    pub fn history_with_rewind(&self, gpu: &Gpu, rewind: usize) -> Result<History> {
        let shape = self.shape;
        ensure!(rewind <= 32, "unsupported Flash Next PLE rewind");
        Ok(History {
            shape,
            processed: 0,
            rewind,
            ring: gpu.zeros(shape.width() * (shape.window() + rewind))?,
        })
    }

    /// The token history contains the literal image placeholders and EOS markers.
    pub fn embeddings(&self, gpu: &Gpu, tokens: &[u32], count: usize) -> Result<Plane> {
        ensure!(
            (1..=4096).contains(&count),
            "invalid Flash Next PLE row count"
        );
        let table = self.reader.table();
        let rows = table.indices(tokens, count)?;
        self.expand.expand(gpu, &table.fetch(&rows)?)
    }

    pub(super) fn lookbehind(&self) -> usize {
        self.reader.table().layout.ngram_size - 1
    }

    pub(super) fn prepare_prefill(&mut self, hint: Option<(&[u32], usize)>) {
        self.reader.prepare_prefill(hint);
    }

    fn preceding<'a>(&self, job: &Segment<'a>) -> Result<&'a [u32]> {
        let before = self.lookbehind().min(job.position);
        let start = job
            .preceding
            .len()
            .checked_sub(before)
            .context("missing Flash Next n-gram prefix tokens")?;
        Ok(&job.preceding[start..])
    }

    fn batch_indices(&self, jobs: &[Segment<'_>]) -> Result<Vec<u64>> {
        let mut history = Vec::new();
        let mut indices = Vec::new();
        for job in jobs {
            history.clear();
            history.extend_from_slice(self.preceding(job)?);
            history.extend_from_slice(job.tokens);
            self.reader
                .table()
                .append_indices(&history, job.tokens.len(), &mut indices)?;
        }
        Ok(indices)
    }

    #[cfg(test)]
    fn gather_batch(&self, gpu: &Gpu, jobs: &[Segment<'_>]) -> Result<UploadedRows> {
        let indices = self.batch_indices(jobs)?;
        self.expand
            .upload(gpu, &self.reader.table().fetch(&indices)?)
    }

    pub(super) fn expand_batch_span(
        &self,
        gpu: &Gpu,
        packed: &UploadedRows,
        tokens: Range<usize>,
    ) -> Result<Plane> {
        self.expand.expand_tokens(gpu, packed, tokens)
    }

    fn project(&self, gpu: &Gpu, work: &mut Workspace, embed: &Plane, rows: usize) -> Result<()> {
        let s = self.shape;
        ensure!(
            work.shape == s && rows > 0 && rows <= work.rows && rows <= embed.len() / s.embed,
            "invalid Flash Next PLE projection spans"
        );
        gpu.gemm(
            embed,
            &self.key,
            &mut work.key,
            (rows, s.embed, s.width()),
            true,
            true,
        )?;
        gpu.gemm(
            embed,
            &self.value,
            &mut work.value,
            (rows, s.embed, s.hidden),
            true,
            true,
        )
    }

    fn apply(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        history: &mut History,
        (position, projected): (usize, Range<usize>),
        state: &mut impl DevicePtrMut<f32>,
    ) -> Result<()> {
        let s = self.shape;
        let width = s.width();
        let rows = projected.len();
        ensure!(
            work.shape == s
                && history.shape == s
                && position <= history.processed
                && history.processed - position <= history.rewind
                && rows > 0
                && projected.end <= work.rows
                && rows <= state.len() / width,
            "invalid Flash Next PLE spans or noncontiguous history"
        );
        let end = position
            .checked_add(rows)
            .context("PLE position overflow")?;
        let _: i32 = end.try_into()?;
        let call = Call {
            key: gpu.read_view(
                &work
                    .key
                    .slice(projected.start * width..projected.end * width),
            ),
            value: gpu.read_view(
                &work
                    .value
                    .slice(projected.start * s.hidden..projected.end * s.hidden),
            ),
            kernel: gpu.read(&self.kernel),
            norm_key: gpu.read(&self.norm_key),
            norm_query: gpu.read(&self.norm_query),
            norm_conv: gpu.read(&self.norm_conv),
            state: gpu.write(state),
            gate: gpu.write(&mut work.gate),
            current: gpu.write(&mut work.current),
            history: gpu.write(&mut history.ring),
            rows: rows as i32,
            streams: s.streams as i32,
            hidden: s.hidden as i32,
            taps: s.taps as i32,
            dilation: s.dilation as i32,
            position: position as i32,
            ring: (s.window() + history.rewind) as i32,
            eps: self.eps,
        };
        status(
            unsafe { ampweave_flash_next_ple(gpu.raw(), &call) },
            "Flash Next gated PLE",
        )?;
        history.processed = end;
        Ok(())
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        history: &mut History,
        (position, rows): (usize, usize),
        embed: &Plane,
        state: &mut impl DevicePtrMut<f32>,
    ) -> Result<()> {
        self.project(gpu, work, embed, rows)?;
        self.apply(gpu, work, history, (position, 0..rows), state)
    }

    pub(super) fn forward_batch(
        &mut self,
        gpu: &Gpu,
        work: &mut Workspace,
        histories: &mut [History],
        jobs: &[Segment<'_>],
        state: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let width = self.shape.width();
        let total = jobs.iter().map(|job| job.tokens.len()).sum::<usize>();
        ensure!(
            total > 0 && total <= work.rows && total <= state.len() / width,
            "invalid Flash Next PLE batch spans"
        );
        let ahead = if let [job] = jobs {
            let preceding = self.preceding(job)?;
            self.reader.take_prefill(preceding, job.tokens)
        } else {
            None
        };
        let gathered = match ahead {
            Some(rows) => rows,
            None => self.reader.table().fetch(&self.batch_indices(jobs)?)?,
        };
        self.reader.start_prepared();
        let packed = self.expand.upload(gpu, &gathered)?;
        // Fixed accumulation produces the same projection for each row
        // regardless of the other requests in the launch.
        let shared_projection =
            jobs.len() > 1 && gpu.stable_fp16_matmul && self.shape.embed.is_multiple_of(16);
        if shared_projection {
            let embed = self.expand_batch_span(gpu, &packed, 0..total)?;
            self.project(gpu, work, &embed, total)?;
        }
        let mut start = 0;
        for job in jobs {
            let rows = job.tokens.len();
            let end = start + rows;
            let history = histories
                .get_mut(job.slot)
                .context("missing Flash Next PLE slot")?;
            if job.position == 0 {
                history.reset();
            }
            let mut residual = state.slice_mut(start * width..end * width);
            if shared_projection {
                self.apply(
                    gpu,
                    work,
                    history,
                    (job.position, start..end),
                    &mut residual,
                )?;
            } else {
                let embed = self.expand_batch_span(gpu, &packed, start..end)?;
                self.forward(
                    gpu,
                    work,
                    history,
                    (job.position, rows),
                    &embed,
                    &mut residual,
                )?;
            }
            start = end;
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires one Meshify-admitted GPU and the installed Flash Next PLE weights"]
fn packed_ple_keeps_embeddings_and_restored_history_exact() -> Result<()> {
    use ampweave_core::flash_next::DecoderLayout;
    use std::{fs::OpenOptions, io::Write, path::PathBuf};

    let run = || -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let root = PathBuf::from(std::env::var_os("AMPWEAVE_PLE_BATCH_MODEL").context("model")?);
        let layout = DecoderLayout::read(&root)?;
        let weights = WeightArchive::open(&root)?;
        let table = NgramTable::open(&root)?;
        let eos = layout.text.eos_token_id;
        let mut gpu = Gpu::open_ampweave(&uuid)?;
        gpu.full_precision_reduction(true)?;
        gpu.set_stable_fp16_matmul(true);
        let mut ple = Ple::load(
            &gpu,
            &weights,
            table,
            (
                layout.text.hidden_size,
                layout.streams,
                layout.ple_taps,
                layout.text.rms_norm_eps,
            ),
        )?;
        let tokens = (0..4)
            .map(|s| {
                (0..96)
                    .map(|i| {
                        if i == 3 + s || i == 9 + s {
                            eos
                        } else {
                            (23 + (i * 91 + s * 172) % 1517) as u32
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let segments = |ranges: &[(usize, usize, usize)]| {
            ranges
                .iter()
                .map(|&(slot, position, rows)| Segment {
                    preceding: &tokens[slot][..position],
                    tokens: &tokens[slot][position..position + rows],
                    position,
                    slot,
                    pages: Default::default(),
                    reset: false,
                    score: false,
                })
                .collect::<Vec<_>>()
        };
        let mut workspace = ple.workspace(&gpu, 128)?;
        let width = ple.shape.width();
        let input = |rows, seed| {
            (0..rows * width + 17)
                .map(|i| ((i * 73 + seed) % 101) as f32 / 101. - 0.5)
                .collect::<Vec<_>>()
        };
        let serial = |ple: &Ple,
                      gpu: &Gpu,
                      work: &mut Workspace,
                      histories: &mut [History],
                      jobs: &[Segment<'_>],
                      state: &mut CudaSlice<f32>|
         -> Result<usize> {
            let mut offset = 0;
            let mut words = 0;
            let packed = ple.gather_batch(gpu, jobs)?;
            for job in jobs {
                let rows = job.tokens.len();
                let embed = ple.embeddings(gpu, &tokens[job.slot][..job.position + rows], rows)?;
                let staged = ple.expand_batch_span(gpu, &packed, offset..offset + rows)?;
                ensure!(gpu.download(&staged)? == gpu.download(&embed)?);
                words += staged.len();
                let range = offset * width..(offset + rows) * width;
                let mut temporary = gpu.zeros(range.len())?;
                gpu.stream
                    .memcpy_dtod(&state.slice(range.clone()), &mut temporary)?;
                ple.forward(
                    gpu,
                    work,
                    &mut histories[job.slot],
                    (job.position, rows),
                    &embed,
                    &mut temporary,
                )?;
                gpu.stream
                    .memcpy_dtod(&temporary, &mut state.slice_mut(range))?;
                offset += rows;
            }
            Ok(words)
        };
        let histories = || {
            (0..4)
                .map(|_| ple.history_with_rewind(&gpu, 2))
                .collect::<Result<Vec<_>>>()
        };
        let (mut prior, mut restored) = (histories()?, histories()?);
        let prefix = segments(&[(0, 0, 8), (1, 0, 8), (2, 0, 8), (3, 0, 8)]);
        serial(
            &ple,
            &gpu,
            &mut workspace,
            &mut prior,
            &prefix,
            &mut gpu.upload(&input(32, 1))?,
        )?;
        for (source, destination) in prior.iter().zip(&mut restored) {
            destination.copy_from(&gpu, source)?;
        }

        let mut checked_rows = 0;
        let mut emb_words = 0;
        let mut residual_words = 0;
        let mut history_words = 0;
        for (fixed, ranges) in [
            (true, &[(0, 8, 1), (1, 8, 6), (2, 8, 17), (3, 8, 35)][..]),
            (true, &[(3, 42, 3), (0, 8, 2), (2, 25, 1)][..]),
            (false, &[(2, 26, 1), (1, 14, 33), (0, 10, 3)][..]),
        ] {
            gpu.set_stable_fp16_matmul(fixed);
            let jobs = segments(ranges);
            let rows = jobs.iter().map(|job| job.tokens.len()).sum();
            let initial = input(rows, checked_rows + 3);
            let mut target = gpu.upload(&initial)?;
            let mut candidate = gpu.upload(&initial)?;
            emb_words += serial(&ple, &gpu, &mut workspace, &mut prior, &jobs, &mut target)?;
            ple.forward_batch(&gpu, &mut workspace, &mut restored, &jobs, &mut candidate)?;
            let expected = gpu.download(&target)?;
            let actual = gpu.download(&candidate)?;
            ensure!(
                actual[rows * width..] == initial[rows * width..]
                    && actual[..rows * width] != initial[..rows * width]
            );
            ensure!(
                expected
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            residual_words += actual.len();
            checked_rows += rows;
            for (reference, candidate) in prior.iter().zip(&restored) {
                ensure!(reference.processed == candidate.processed);
                ensure!(gpu.download(&reference.ring)? == gpu.download(&candidate.ring)?);
                history_words += reference.ring.len();
            }
        }
        Ok(serde_json::json!({
            "passed":true,"requests":tokens.len(),"rows":checked_rows,
            "embedding_words":emb_words,"residual_words":residual_words,"history_words":history_words,
        }))
    };
    let result = run().unwrap_or_else(|error| {
        let driver = error
            .downcast_ref::<cudarc::driver::DriverError>()
            .map(|e| e.0 as u32);
        serde_json::json!({"passed":false,"failure_site":"ple_batch","driver_status":driver})
    });
    let report = std::env::var_os("AMPWEAVE_PLE_BATCH_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Flash Next mixed PLE parity failed"
    );
    Ok(())
}
