//! FITQ v2 device banks. Offsets, not host pointers, select each mixed-width expert.
use super::{
    Const, Gpu, Ptr,
    inkling::loader::{BLOCK, Stager},
    status,
};
use ampweave_core::{fitq::Kind, model::WeightArchive};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use std::collections::BTreeMap;

#[repr(C)]
struct View {
    weights: Const,
    entries: Const,
    k: i32,
    n: i32,
    first: i32,
    stride: i32,
}
unsafe extern "C" {
    fn ampweave_fitq_groups(
        s: Ptr,
        bank: &View,
        x: Const,
        y: Ptr,
        rows: i32,
        groups: i32,
        scratch: Ptr,
        bytes: usize,
    ) -> i32;
    fn ampweave_fitq_linear(
        s: Ptr,
        bank: &View,
        x: Const,
        y: Ptr,
        rows: i32,
        half_out: i32,
        scratch: Ptr,
        bytes: usize,
    ) -> i32;
    fn ampweave_fitq_experts(
        s: Ptr,
        banks: *const View,
        x: Const,
        ids: Const,
        weights: Const,
        y: Ptr,
        rows: i32,
        top: i32,
        limit: f32,
        scratch: Ptr,
        bytes: usize,
    ) -> i32;
}
pub(super) struct Bank {
    data: CudaSlice<u32>,
    entries: CudaSlice<u32>,
    input: usize,
    output: usize,
}
impl Bank {
    fn view(&self, g: &Gpu, first: usize, n: usize) -> View {
        View {
            weights: g.read(&self.data),
            entries: g.read(&self.entries),
            k: self.input as i32,
            n: n as i32,
            first: first as i32,
            stride: self.output as i32,
        }
    }
    fn reserve<'a>(
        g: &Gpu,
        a: &'a WeightArchive,
        keys: &[String],
        k: usize,
        n: usize,
        bank: usize,
        spans: &mut BTreeMap<&'a str, (usize, usize, usize)>,
    ) -> Result<Self> {
        let m = a.fitq().context("missing FITQ archive")?;
        ensure!(
            m.meta.a8_block_size == Some(128)
                && k > 0
                && n > 0
                && k.is_multiple_of(128)
                && n.is_multiple_of(128)
                && k <= 65536
                && n <= 262144
                && !keys.is_empty(),
            "unsupported FITQ A8 geometry"
        );
        let mut offsets = BTreeMap::<&str, (usize, usize)>::new();
        let mut total = 0usize;
        let mut add = |key: &str| -> Result<u32> {
            let (physical, t) = a.tensors.get_key_value(key).context("missing FITQ part")?;
            if let Some(&(off, _)) = offsets.get(physical.as_str()) {
                return Ok(off.try_into()?);
            }
            let words = usize::try_from(t.byte_len())? / 4;
            ensure!(words > 0 && t.byte_len() % 4 == 0, "misaligned FITQ weight");
            let start = total;
            total = total.checked_add(words).context("FITQ bank too large")?;
            ensure!(total < u32::MAX as usize, "FITQ offset exceeds 32 bits");
            offsets.insert(physical, (start, total));
            Ok(start.try_into()?)
        };
        let mut entries = Vec::with_capacity(7 * keys.len());
        for key in keys {
            let r = m.get(key)?;
            ensure!(
                matches!(r.kind, Kind::Packed | Kind::Plain8)
                    && r.shape == [n, k]
                    && r.rot_in == Some(128)
                    && matches!(r.rot_out, Some(128 | 1)),
                "unsupported FITQ matrix: {key}"
            );
            let signs = m.get(r.sign_in.as_deref().context("missing input rotation")?)?;
            let data = add(&r.parts[if r.code.is_some() { "streams" } else { "u8" }])?;
            let scale = add(&r.parts["s_row"])?;
            let input = add(&signs.parts["bits"])?;
            let output = if let Some(s) = r.parts.get("out_signs") {
                add(s)?
            } else {
                u32::MAX
            };
            entries.extend([
                data,
                scale,
                input,
                output,
                r.code.map_or(0, |c| c as u32),
                r.unit.unwrap_or(1.).to_bits(),
                r.code.map_or(128., |c| c.centre()).to_bits(),
            ]);
        }
        for (name, (start, end)) in offsets {
            ensure!(
                spans.insert(name, (bank, start, end)).is_none(),
                "FITQ part shared across banks: {name}"
            );
        }
        Ok(Self {
            data: unsafe { g.overwritten::<u32>(total)? },
            entries: g.upload(&entries)?,
            input: k,
            output: n,
        })
    }
    // Gate/up and down alternate on disk. Read both in physical order
    // and scatter directly from the existing bounded upload buffers.
    fn load<const N: usize>(
        g: &Gpu,
        a: &WeightArchive,
        specs: [(&[String], usize, usize); N],
    ) -> Result<[Self; N]> {
        let mut spans = BTreeMap::new();
        let mut banks = Vec::with_capacity(N);
        for (index, (keys, k, n)) in specs.into_iter().enumerate() {
            banks.push(Self::reserve(g, a, keys, k, n, index, &mut spans)?);
        }
        let check = |name: &str, b: &[u8]| -> Result<()> {
            if name.ends_with(".s_row") {
                ensure!(
                    b.chunks_exact(4)
                        .all(|s| f32::from_le_bytes(s.try_into().unwrap()).is_normal()),
                    "invalid FITQ scale in {name}"
                );
            }
            Ok(())
        };
        let mut stage = Stager::new(g)?;
        a.visit_tensor_runs(spans.keys().copied(), BLOCK, 64, |run, bytes, source| {
            if bytes > BLOCK {
                let name = run[0].name;
                let (id, start, end) = spans[name];
                return stage.fill(&mut banks[id].data.slice_mut(start..end), source, |b| {
                    check(name, b)
                });
            }
            stage.read_block(source, bytes, |block| {
                for span in run {
                    let (id, start, end) = spans[span.name];
                    ensure!((end - start) * 4 == span.bytes, "invalid FITQ upload span");
                    check(
                        span.name,
                        &block.input()[span.offset..span.offset + span.bytes],
                    )?;
                    block.copy(span.offset, &mut banks[id].data.slice_mut(start..end))?;
                }
                Ok(())
            })
        })?;
        banks
            .try_into()
            .map_err(|_| anyhow::anyhow!("wrong FITQ bank count"))
    }
    fn bytes(&self) -> usize {
        4 * (self.data.len() + self.entries.len())
    }
}
pub(super) struct Linear {
    bank: std::sync::Arc<Bank>,
    first: usize,
    n: usize,
}
impl Linear {
    pub(super) fn load(g: &Gpu, a: &WeightArchive, name: &str, k: usize, n: usize) -> Result<Self> {
        let [bank] = Bank::load(g, a, [(&[name.to_owned()], k, n)])?;
        let bank = std::sync::Arc::new(bank);
        Ok(Self { bank, first: 0, n })
    }
    pub(super) fn groups(self, groups: usize) -> Result<Vec<Self>> {
        ensure!(
            groups > 0 && self.n.is_multiple_of(groups) && (self.n / groups).is_multiple_of(128),
            "FITQ group cuts output rotation"
        );
        let n = self.n / groups;
        Ok((0..groups)
            .map(|i| Self {
                bank: self.bank.clone(),
                first: i * n,
                n,
            })
            .collect())
    }
    pub(super) fn workspace(&self, rows: usize) -> usize {
        rows * (self.bank.input / 128 * 34 + self.n)
    }
    pub(super) fn group_index(&self, first: &Self, index: usize) -> bool {
        std::sync::Arc::ptr_eq(&self.bank, &first.bank)
            && self.n == first.n
            && self.first == self.n * index
    }
    pub(super) fn grouped_bf16(
        &self,
        g: &Gpu,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        rows: usize,
        groups: usize,
        tmp: &mut CudaSlice<f32>,
    ) -> Result<bool> {
        ensure!(
            self.first == 0
                && groups * self.n == self.bank.output
                && rows * groups <= 65535
                && x.len() >= rows * groups * self.bank.input
                && y.len() >= rows * self.bank.output,
            "invalid FITQ output groups"
        );
        if tmp.len() < self.workspace(rows) * groups {
            return Ok(false);
        }
        let view = self.bank.view(g, 0, self.bank.output);
        let bytes = tmp.len() * 4;
        status(
            unsafe {
                ampweave_fitq_groups(
                    g.raw(),
                    &view,
                    g.read(x),
                    g.write(y),
                    rows as i32,
                    groups as i32,
                    g.write(tmp),
                    bytes,
                )
            },
            "FITQ grouped BF16 projection",
        )?;
        Ok(true)
    }
    pub(super) fn apply<T: DeviceRepr>(
        &self,
        g: &Gpu,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<T>,
        rows: usize,
        tmp: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            (1..=4096).contains(&rows)
                && x.len() >= rows * self.bank.input
                && y.len() >= rows * self.n
                && matches!(size_of::<T>(), 2 | 4)
                && tmp.len() >= self.workspace(rows),
            "invalid FITQ projection span"
        );
        let view = self.bank.view(g, self.first, self.n);
        let bytes = tmp.len() * 4;
        status(
            unsafe {
                ampweave_fitq_linear(
                    g.raw(),
                    &view,
                    g.read(x),
                    g.write(y),
                    rows as i32,
                    i32::from(size_of::<T>() == 2),
                    g.write(tmp),
                    bytes,
                )
            },
            "FITQ A8 projection",
        )
    }
}
pub(super) struct Experts {
    gu: Bank,
    down: Bank,
}
impl Experts {
    pub(super) fn load(
        g: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        e: usize,
        h: usize,
        i: usize,
    ) -> Result<Self> {
        let keys = |suffix: &str| {
            (0..e)
                .map(|id| format!("{prefix}.experts.{id}.{suffix}"))
                .collect::<Vec<_>>()
        };
        ensure!(
            (1..=1024).contains(&e),
            "FITQ route table supports up to 1024 experts"
        );
        let [gu, down] = Bank::load(g, a, [(&keys("gate_up"), h, 2 * i), (&keys("down"), i, h)])?;
        Ok(Self { gu, down })
    }
    pub(super) fn bytes(&self) -> usize {
        self.gu.bytes() + self.down.bytes()
    }
    pub(super) fn workspace(&self, rows: usize, top: usize) -> usize {
        let h = self.gu.input;
        let i = self.down.input;
        // At most one group per token/expert pair, plus the device group count.
        rows * top * (h.max(i) / 128 * 136 + 8 * h.max(2 * i) + 40) + 4
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        g: &Gpu,
        x: &CudaSlice<u16>,
        ids: &CudaSlice<i32>,
        gains: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        top: usize,
        limit: f32,
        tmp: &mut CudaSlice<u8>,
    ) -> Result<()> {
        ensure!(
            rows * top <= 65535
                && rows * top <= ids.len().min(gains.len())
                && x.len().min(out.len()) >= rows * self.gu.input
                && tmp.len() >= self.workspace(rows, top)
                && limit > 0.,
            "invalid FITQ MoE spans"
        );
        let views = [
            self.gu.view(g, 0, self.gu.output),
            self.down.view(g, 0, self.down.output),
        ];
        let len = tmp.len();
        status(
            unsafe {
                ampweave_fitq_experts(
                    g.raw(),
                    views.as_ptr(),
                    g.read(x),
                    g.read(ids),
                    g.read(gains),
                    g.write(out),
                    rows.try_into()?,
                    top.try_into()?,
                    limit,
                    g.write(tmp),
                    len,
                )
            },
            "FITQ routed experts",
        )
    }
}
