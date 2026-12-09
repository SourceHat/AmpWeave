use ampweave_core::scheduler::CompactScoreRow;
use anyhow::{Result, anyhow};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct RankedToken {
    key: u32,
    id: u32,
}

type SparseToken = (u64, f64);

fn sparse_rank(value: f32, id: usize) -> u64 {
    (u64::from(rank_key(value)) << 32) | u64::from(id as u32)
}

// With a -20 temperature-scaled cutoff, each omitted weight is below this.
const TAIL_WEIGHT_CAP: f64 = 1.0 / (1_u64 << 28) as f64;
const FULL_BUCKET_SHIFT: u32 = 19;
const FULL_BUCKETS: usize = 1 << (32 - FULL_BUCKET_SHIFT);
const FULL_BUCKET_MIN: usize = 16_384;

fn rank_key(value: f32) -> u32 {
    let bits = value.to_bits();
    // Ascending keys give descending f32::total_cmp, even for signed zero.
    if value.is_sign_negative() {
        bits
    } else {
        bits ^ 0x7fff_ffff
    }
}

fn weight(value: f32, best: f32, temperature: f64) -> f64 {
    (f64::from(value - best) / temperature).exp()
}

pub(crate) fn compact_cutoff(temperature: f64) -> f32 {
    let exact = -20.0 * temperature;
    if !exact.is_finite() || exact >= 0. {
        return f32::NAN;
    }
    let nearest = exact as f32;
    if f64::from(nearest) > exact {
        nearest.next_down()
    } else {
        nearest
    }
}

fn best_logit(values: &[f32]) -> Result<(usize, f32)> {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 256 && std::is_x86_feature_detected!("avx2") {
        // The processor and OS support these vector instructions.
        return unsafe { best_logit_avx2(values) }.ok_or_else(|| anyhow!("invalid logits"));
    }
    best_logit_scalar(values).ok_or_else(|| anyhow!("invalid logits"))
}

fn best_logit_scalar(values: &[f32]) -> Option<(usize, f32)> {
    if !values.iter().all(|v| v.is_finite()) {
        return None;
    }
    values
        .iter()
        .copied()
        .enumerate()
        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn best_logit_avx2(values: &[f32]) -> Option<(usize, f32)> {
    use std::arch::x86_64::*;

    let mut maxima = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
    let mut invalid = _mm256_setzero_si256();
    let magnitude = _mm256_set1_epi32(i32::MAX);
    let finite = _mm256_set1_epi32(f32::MAX.to_bits() as i32);
    let blocks = values.chunks_exact(32);
    let tail = blocks.remainder();
    for block in blocks {
        for (best, lane) in maxima.iter_mut().zip(block.chunks_exact(8)) {
            // Each lane slice contains eight contiguous values.
            let v = unsafe { _mm256_loadu_ps(lane.as_ptr()) };
            let bits = _mm256_and_si256(_mm256_castps_si256(v), magnitude);
            invalid = _mm256_or_si256(invalid, _mm256_cmpgt_epi32(bits, finite));
            *best = _mm256_max_ps(*best, v);
        }
    }
    if _mm256_movemask_ps(_mm256_castsi256_ps(invalid)) != 0 || tail.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let [a, b, c, d] = maxima;
    let mut lanes = [0.0; 8];
    unsafe {
        _mm256_storeu_ps(
            lanes.as_mut_ptr(),
            _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)),
        );
    }
    let best = lanes
        .into_iter()
        .chain(tail.iter().copied())
        .fold(f32::NEG_INFINITY, f32::max);
    let wanted = _mm256_set1_ps(best);
    let packed = values.chunks_exact(8);
    let tail = packed.remainder();
    // Find the first tie and return its original bits, including signed zero.
    for (i, lane) in packed.enumerate() {
        let v = unsafe { _mm256_loadu_ps(lane.as_ptr()) };
        let matches = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v, wanted)) as u32;
        if matches != 0 {
            let id = i * 8 + matches.trailing_zeros() as usize;
            return Some((id, values[id]));
        }
    }
    let j = tail.iter().position(|&v| v == best)?;
    Some((values.len() - tail.len() + j, tail[j]))
}

fn likely_narrow_prefix(values: &[f32], best: f32, temperature: f64, top_p: f64) -> bool {
    if top_p <= 0.25 {
        return true;
    }
    // If all weights are at least w, the heaviest quarter holds at most
    // 1 / (1 + 3w) of the mass. Sample scores to cheaply skip likely dense rows.
    let gap = temperature * (3.0 * top_p / (1.0 - top_p)).ln();
    values
        .iter()
        .step_by(values.len().div_ceil(64))
        .any(|&v| f64::from(best - v) > gap)
}

fn likely_sparse_tail(values: &[f32], best: f32, cutoff: f64) -> bool {
    let step = values.len().div_ceil(64);
    values
        .iter()
        .step_by(step)
        .filter(|&&v| f64::from(v - best) <= cutoff)
        .count()
        * 8
        >= 7 * values.len().div_ceil(step)
}

fn sparse_deltas(values: &[f32], best: f32, cutoff: f64, out: &mut Vec<SparseToken>) -> bool {
    let limit = values.len() / 8;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { sparse_deltas_avx2(values, best, cutoff, out, limit) };
    }
    sparse_deltas_scalar(values, 0, best, cutoff, out, limit)
}

fn sparse_deltas_scalar(
    values: &[f32],
    offset: usize,
    best: f32,
    cutoff: f64,
    out: &mut Vec<SparseToken>,
    limit: usize,
) -> bool {
    for (i, &value) in values.iter().enumerate() {
        let delta = f64::from(value - best);
        if delta > cutoff {
            if out.len() == limit {
                return false;
            }
            out.push((sparse_rank(value, offset + i), delta));
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sparse_deltas_avx2(
    values: &[f32],
    best: f32,
    cutoff: f64,
    out: &mut Vec<SparseToken>,
    limit: usize,
) -> bool {
    use std::arch::x86_64::*;
    // Compare against the greatest f32 no larger than the f64 cutoff.
    let rounded = cutoff as f32;
    let floor = if f64::from(rounded) > cutoff {
        rounded.next_down()
    } else {
        rounded
    };
    let threshold = _mm256_set1_ps(floor);
    let max = _mm256_set1_ps(best);
    let chunks = values.chunks_exact(8);
    let tail = chunks.remainder();
    for (block, chunk) in chunks.enumerate() {
        let scores = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
        let deltas = _mm256_sub_ps(scores, max);
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(deltas, threshold)) as u32;
        if mask == 0 {
            continue;
        }
        if out.len() + mask.count_ones() as usize > limit {
            return false;
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let score = chunk[lane];
            out.push((
                sparse_rank(score, block * 8 + lane),
                f64::from(score - best),
            ));
        }
    }
    sparse_deltas_scalar(tail, values.len() - tail.len(), best, cutoff, out, limit)
}

fn likely_small_full_bucket(values: &[f32]) -> bool {
    let mut sample = [0; 32];
    let mut n = 0;
    for &value in values.iter().step_by(values.len().div_ceil(sample.len())) {
        sample[n] = rank_key(value) >> FULL_BUCKET_SHIFT;
        n += 1;
    }
    sample[..n].sort_unstable();
    sample[..n]
        .chunk_by(|a, b| a == b)
        .all(|group| group.len() <= n / 3)
}

#[derive(Default)]
pub(crate) struct Sampler {
    order: Vec<RankedToken>,
    scratch: Vec<RankedToken>,
    weights: Vec<f64>,
    head: Vec<RankedToken>,
    by_id: Vec<f64>,
    full_bins: Vec<(f64, usize)>,
    sparse: Vec<SparseToken>,
}

impl Sampler {
    #[cfg(test)]
    pub(crate) fn sample_compact(
        &mut self,
        row: CompactScoreRow<'_>,
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Option<u32> {
        self.sample_compact_with_top_k(row, temperature, top_p, None, rng)
    }

    /// Certify the same sample from a compact score row or leave the RNG untouched.
    pub(crate) fn sample_compact_with_top_k(
        &mut self,
        row: CompactScoreRow<'_>,
        temperature: f64,
        top_p: f64,
        top_k: Option<usize>,
        rng: &mut ChaCha8Rng,
    ) -> Option<u32> {
        let n = row.entries.len() / 2;
        if !temperature.is_finite()
            || temperature <= 0.
            || !(0. < top_p && top_p <= 1.)
            || !row.best.is_finite()
            || !row.cutoff.is_finite()
            || f64::from(row.cutoff) > -20.0 * temperature
            || n == 0
            || n > row.vocabulary
            || !row.entries.len().is_multiple_of(2)
        {
            return None;
        }
        self.sparse.clear();
        for pair in row.entries.chunks_exact(2) {
            let (id, value) = (pair[0] as usize, f32::from_bits(pair[1]));
            if id >= row.vocabulary
                || !value.is_finite()
                || value > row.best
                || value - row.best <= row.cutoff
            {
                return None;
            }
            self.sparse
                .push((sparse_rank(value, id), weight(value, row.best, temperature)));
        }
        self.sort_sparse_weights();
        if let Some(k) = top_k.filter(|&k| k > 0 && k < row.vocabulary) {
            // Omitted scores cannot beat those retained by the compact cutoff.
            if n < k {
                return None;
            }
            self.sparse.truncate(k);
            return Some(self.sample_truncated(top_p, rng));
        }
        if top_p == 1.0 {
            let mut tentative = rng.clone();
            let token = self.certified_full_draw(row.vocabulary, tentative.random::<f64>())?;
            *rng = tentative;
            return Some(token);
        }
        // The omitted weights can change the mass but cannot outrank a retained token.
        let mass = self.sparse.iter().map(|(_, w)| w).sum::<f64>();
        let tail = (row.vocabulary - n) as f64 * TAIL_WEIGHT_CAP;
        let slack = 8.0 * f64::EPSILON * (row.vocabulary as f64 + 2.0);
        let (lower, upper) = (
            mass * top_p * (1.0 - slack),
            (mass + tail) * top_p * (1.0 + slack),
        );
        if !lower.is_normal() || mass < upper {
            return None;
        }
        let mut keep = 0.;
        for (i, &(_, w)) in self.sparse.iter().enumerate() {
            keep += w;
            if keep >= lower {
                return (keep >= upper).then(|| {
                    Self::select(
                        self.sparse[..=i].iter().map(|&(key, w)| (key as u32, w)),
                        keep,
                        rng,
                    )
                });
            }
        }
        None
    }

    fn rank(&mut self, values: &[f32]) -> Result<()> {
        let ids = 0..u32::try_from(values.len())?;
        self.order.clear();
        self.order.reserve(values.len());
        let mut counts = [[0; 256]; 4];
        for (id, &value) in ids.zip(values) {
            let key = rank_key(value);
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

    fn select(weighted: impl Iterator<Item = (u32, f64)>, keep: f64, rng: &mut ChaCha8Rng) -> u32 {
        let mut point = rng.random::<f64>() * keep;
        let mut last = None;
        for (id, w) in weighted {
            point -= w;
            if point < 0. {
                return id;
            }
            last = Some(id);
        }
        last.expect("nonempty sampling prefix")
    }

    fn collect_sparse_weights(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        cutoff: f64,
    ) -> Result<Option<f64>> {
        self.sparse.clear();
        u32::try_from(values.len())?;
        if !sparse_deltas(values, best, cutoff, &mut self.sparse) {
            return Ok(None);
        }
        // Check the size before evaluating weights, so a dense row can fall back cheaply.
        let mut head_mass = 0.0;
        for (_, weight) in &mut self.sparse {
            *weight = (*weight / temperature).exp();
            head_mass += *weight;
        }
        Ok(Some(head_mass))
    }

    fn sort_sparse_weights(&mut self) {
        self.sparse.sort_unstable_by_key(|(rank, _)| *rank);
    }

    fn sparse_prefix(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        top_p: f64,
        cutoff: f64,
    ) -> Result<Option<(usize, f64)>> {
        let Some(head_mass) = self.collect_sparse_weights(values, best, temperature, cutoff)?
        else {
            return Ok(None);
        };
        let slack = 8.0 * f64::EPSILON * (values.len() as f64 + 2.);
        let tail_bound = (values.len() - self.sparse.len()) as f64 * TAIL_WEIGHT_CAP;
        let mut lower = head_mass * top_p * (1.0 - slack);
        let upper = (head_mass + tail_bound) * top_p * (1.0 + slack);
        if !lower.is_normal() || head_mass < upper {
            return Ok(None);
        }
        self.sort_sparse_weights();
        let mut keep = 0.0;
        let mut sampled_tail = None;
        for (i, &(_, w)) in self.sparse.iter().enumerate() {
            keep += w;
            if sampled_tail.is_none() && keep >= lower && keep < upper {
                // Exact mass from a small subset of the tail tightens only the lower bound.
                let known_tail = values
                    .iter()
                    .step_by(values.len().div_ceil(64))
                    .map(|&v| f64::from(v - best))
                    .filter(|&delta| delta <= cutoff)
                    .map(|delta| (delta / temperature).exp())
                    .sum::<f64>();
                lower = (head_mass + known_tail) * top_p * (1.0 - slack);
                sampled_tail = Some(known_tail);
            }
            if keep >= lower {
                // The same sorted prefix must reach every possible target mass.
                if keep >= upper {
                    return Ok(Some((i + 1, keep)));
                }
                if sampled_tail == Some(0.0) {
                    // A weight this far below the maximum rounds to zero in FP64.
                    let zero = -768.0 * temperature;
                    if values.iter().all(|&v| {
                        let delta = f64::from(v - best);
                        delta > cutoff || delta <= zero
                    }) {
                        let target = self.sparse.iter().map(|(_, w)| w).sum::<f64>() * top_p;
                        let mut keep = 0.0;
                        return Ok(self.sparse.iter().enumerate().find_map(|(i, &(_, w))| {
                            keep += w;
                            (keep >= target).then_some((i + 1, keep))
                        }));
                    }
                }
                return Ok(None);
            }
        }
        Ok(None)
    }

    fn certified_full_draw(&self, vocab: usize, draw: f64) -> Option<u32> {
        // The sorted head is a prefix of the reference order. Its sum is
        // the smallest possible reference total; the tail and rounding
        // slack bound the largest.
        let head = self.sparse.iter().map(|(_, w)| w).sum::<f64>();
        let tail = (vocab - self.sparse.len()) as f64 * TAIL_WEIGHT_CAP;
        let upper = (head + tail) * (1.0 + 8.0 * f64::EPSILON * (vocab as f64 + 2.0));
        let (mut low_point, mut high_point) = (draw * head, draw * upper);
        let mut prefix = 0.0;
        for (token, w) in &self.sparse {
            // The reference can stop at the rounded total before the end.
            if prefix >= head {
                return None;
            }
            low_point -= w;
            high_point -= w;
            if low_point < 0.0 {
                return (high_point < 0.0).then_some(*token as u32);
            }
            prefix += w;
        }
        None
    }

    fn sparse_full_sample(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        cutoff: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<Option<u32>> {
        if self
            .collect_sparse_weights(values, best, temperature, cutoff)?
            .is_none()
        {
            return Ok(None);
        }
        self.sort_sparse_weights();
        let mut tentative = rng.clone();
        let draw = tentative.random::<f64>();
        if let Some(id) = self.certified_full_draw(values.len(), draw) {
            *rng = tentative;
            return Ok(Some(id));
        }
        Ok(None)
    }

    fn prepare_full_bins(&mut self, values: &[f32], best: f32, temperature: f64) {
        self.by_id.clear();
        self.by_id.reserve(values.len());
        self.full_bins.clear();
        self.full_bins.resize(FULL_BUCKETS, (0., 0));
        for &value in values {
            let w = weight(value, best, temperature);
            self.by_id.push(w);
            let bin = &mut self.full_bins[(rank_key(value) >> FULL_BUCKET_SHIFT) as usize];
            bin.0 += w;
            bin.1 += 1;
        }
    }

    fn mass_bucket(&self, point: f64) -> Option<(u32, usize, f64)> {
        let mut prior = 0.0;
        self.full_bins
            .iter()
            .enumerate()
            .find_map(|(i, &(mass, count))| {
                let after = prior + mass;
                if point < after {
                    Some((i as u32, count, prior))
                } else {
                    prior = after;
                    None
                }
            })
    }

    fn sort_full_bucket(&mut self, values: &[f32], bucket: u32, count: usize) {
        self.head.clear();
        self.head.reserve(count);
        for (id, &value) in values.iter().enumerate() {
            let key = rank_key(value);
            if key >> FULL_BUCKET_SHIFT == bucket {
                self.head.push(RankedToken { key, id: id as u32 });
            }
        }
        self.head.sort_unstable();
    }

    fn certified_full_bucket(&mut self, values: &[f32], draw: f64) -> Option<u32> {
        let total: f64 = self.full_bins.iter().map(|&(mass, _)| mass).sum();
        let point = draw * total;
        let (bucket, count, mut prior) = self.mass_bucket(point)?;
        if count > values.len() / 4 {
            return None;
        }
        // Bound the error from both summation orders, the draw, and skipped subtractions.
        let error = total * (16.0 * f64::EPSILON * (values.len() as f64 + 2.0));
        let mut low = point - prior - error;
        let mut high = point - prior + error;
        if low < 0.0 {
            return None;
        }
        self.sort_full_bucket(values, bucket, count);
        let lower_total = total - error;
        for token in &self.head {
            // A prefix that may have reached the total could be truncated by the reference.
            if prior + error >= lower_total {
                return None;
            }
            let w = self.by_id[token.id as usize];
            low -= w;
            high -= w;
            if low < 0.0 {
                return (high < 0.0).then_some(token.id);
            }
            prior += w;
        }
        None
    }

    fn certified_nucleus_bucket(&mut self, values: &[f32], top_p: f64, draw: f64) -> Option<u32> {
        let total: f64 = self.full_bins.iter().map(|&(mass, _)| mass).sum();
        let target = total * top_p;
        // For at most u32::MAX nonnegative weights, this covers the difference
        // between the reference and grouped sums, including rounding at the
        // prefix, multiplication, and subtractions before the draw's bucket.
        let error = total * (32.0 * f64::EPSILON * (values.len() as f64 + 2.0));
        let (lower, upper) = (target - error, target + error);
        if !lower.is_normal() || lower <= 0.0 {
            return None;
        }
        let (end_bucket, count, mut keep) = self.mass_bucket(lower)?;
        if keep >= lower || count > values.len() / 4 {
            return None;
        }
        self.sort_full_bucket(values, end_bucket, count);
        let last = self
            .head
            .iter()
            .copied()
            .find(|token| {
                keep += self.by_id[token.id as usize];
                keep >= lower
            })
            .filter(|_| keep >= upper);

        // If the precise cutoff is ambiguous, the last weight can add at
        // most the heaviest weight in this bucket. Only draw from an
        // earlier bucket whose tokens are all in the reference prefix.
        let (mass_min, mass_max) = if last.is_some() {
            (keep, keep)
        } else {
            let heaviest = self.by_id[self.head.first()?.id as usize];
            (target, target + heaviest)
        };
        let point = draw * mass_min;
        let (bucket, count, prior) = self.mass_bucket(point)?;
        let mut low = point - prior - error;
        let mut high = draw * mass_max - prior + error;
        if low < 0.0
            || bucket > end_bucket
            || (bucket == end_bucket && last.is_none())
            || count > values.len() / 4
        {
            return None;
        }
        if bucket != end_bucket {
            self.sort_full_bucket(values, bucket, count);
        }
        for &token in &self.head {
            if last.is_some_and(|last| token > last) {
                return None;
            }
            let w = self.by_id[token.id as usize];
            low -= w;
            high -= w;
            if low < 0.0 {
                return (high < 0.0).then_some(token.id);
            }
        }
        None
    }

    #[inline(never)]
    fn bucketed_nucleus_sample(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        self.prepare_full_bins(values, best, temperature);
        let mut tentative = rng.clone();
        if let Some(id) = self.certified_nucleus_bucket(values, top_p, tentative.random::<f64>()) {
            *rng = tentative;
            return Ok(id);
        }
        self.sample_full(values, best, temperature, top_p, rng, true)
    }

    fn bucketed_full_sample(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        self.prepare_full_bins(values, best, temperature);
        let mut tentative = rng.clone();
        if let Some(id) = self.certified_full_bucket(values, tentative.random::<f64>()) {
            *rng = tentative;
            return Ok(id);
        }
        self.sample_full(values, best, temperature, 1., rng, true)
    }

    fn bounded_prefix(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        top_p: f64,
    ) -> Result<Option<(usize, f64)>> {
        const SHIFT: u32 = 21;
        let mut bins = [(0., 0usize); 1 << (32 - SHIFT)];
        let mut total = 0.0;
        self.by_id.clear();
        self.by_id.reserve(values.len());
        for &value in values {
            let w = weight(value, best, temperature);
            self.by_id.push(w);
            total += w;
            let bin = &mut bins[(rank_key(value) >> SHIFT) as usize];
            bin.0 += w;
            bin.1 += 1;
        }
        let target = total * top_p;
        if !target.is_normal() {
            return Ok(None);
        }
        // All weights are nonnegative. With at most u32::MAX terms this
        // bounds rounding from both summation orders and the multiplication.
        let slack = 8.0 * f64::EPSILON * (values.len() as f64 + 2.);
        let lower = target * (1.0 - slack);
        let upper = target * (1.0 + slack);
        let mut size = 0;
        let mut mass = 0.;
        let mut cutoff = None;
        for (bin, (w, count)) in bins.into_iter().enumerate() {
            size += count;
            if size > values.len() / 4 {
                return Ok(None);
            }
            mass += w;
            if mass >= upper {
                cutoff = Some(bin as u32);
                break;
            }
        }
        let Some(cutoff) = cutoff else {
            return Ok(None);
        };

        self.head.clear();
        self.head.reserve(size);
        let ids = 0..u32::try_from(values.len())?;
        for (id, &value) in ids.zip(values) {
            let key = rank_key(value);
            if key >> SHIFT <= cutoff {
                self.head.push(RankedToken { id, key });
            }
        }
        self.head
            .sort_unstable_by_key(|token| (token.key, token.id));
        let mut keep = 0.;
        for (i, token) in self.head.iter().enumerate() {
            keep += self.by_id[token.id as usize];
            if keep >= lower {
                // The first crossing must be the same for every possible sorted total.
                return Ok((keep >= upper).then_some((i + 1, keep)));
            }
        }
        Ok(None)
    }

    fn sample_full(
        &mut self,
        values: &[f32],
        best: f32,
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
        cached: bool,
    ) -> Result<u32> {
        self.rank(values)?;
        self.weights.clear();
        if cached {
            self.weights
                .extend(self.order.iter().map(|token| self.by_id[token.id as usize]));
        } else {
            self.weights.extend(
                self.order
                    .iter()
                    .map(|token| weight(values[token.id as usize], best, temperature)),
            );
        }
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
        Ok(Self::select(
            self.order[..span]
                .iter()
                .zip(&self.weights)
                .map(|(t, &w)| (t.id, w)),
            keep,
            rng,
        ))
    }

    pub(crate) fn sample(
        &mut self,
        values: &[f32],
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        self.sample_after_scan(values, best_logit(values)?, temperature, top_p, rng)
    }

    pub(crate) fn sample_with_top_k(
        &mut self,
        values: &[f32],
        temperature: f64,
        top_p: f64,
        top_k: Option<usize>,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        let Some(k) = top_k.filter(|&k| temperature > 0. && k > 0 && k < values.len()) else {
            return self.sample(values, temperature, top_p, rng);
        };
        let (_, best) = best_logit(values)?;
        let count = u32::try_from(values.len())?;
        self.order.clear();
        self.order
            .extend((0..count).zip(values).map(|(id, &value)| RankedToken {
                key: rank_key(value),
                id,
            }));
        let rank = |v: &RankedToken| (v.key, v.id);
        let (chosen, _, _) = self
            .order
            .select_nth_unstable_by(k, |a, b| rank(a).cmp(&rank(b)));
        chosen.sort_unstable_by_key(rank);
        self.sparse.clear();
        self.sparse.extend(chosen.iter().map(|token| {
            let id = token.id as usize;
            let value = values[id];
            (sparse_rank(value, id), weight(value, best, temperature))
        }));
        Ok(self.sample_truncated(top_p, rng))
    }

    fn sample_truncated(&self, top_p: f64, rng: &mut ChaCha8Rng) -> u32 {
        let cutoff = self.sparse.iter().map(|&(_, w)| w).sum::<f64>() * top_p;
        let mut mass = 0.;
        let mut span = 0;
        for &(_, w) in &self.sparse {
            mass += w;
            span += 1;
            if mass >= cutoff {
                break;
            }
        }
        Self::select(
            self.sparse[..span].iter().map(|&(key, w)| (key as u32, w)),
            mass,
            rng,
        )
    }

    fn sample_after_scan(
        &mut self,
        values: &[f32],
        (id, best): (usize, f32),
        temperature: f64,
        top_p: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<u32> {
        if temperature == 0. {
            return Ok(id.try_into()?);
        }
        let large_row = values.len() >= 4096
            && u32::try_from(values.len()).is_ok()
            && temperature.is_finite()
            && temperature > 0.;
        let cutoff = -20.0 * temperature;
        if large_row && top_p == 1. {
            if likely_sparse_tail(values, best, cutoff)
                && let Some(id) = self.sparse_full_sample(values, best, temperature, cutoff, rng)?
            {
                return Ok(id);
            }
            return if values.len() >= FULL_BUCKET_MIN && likely_small_full_bucket(values) {
                self.bucketed_full_sample(values, best, temperature, rng)
            } else {
                self.sample_full(values, best, temperature, top_p, rng, false)
            };
        }
        let use_head = large_row
            && 0.0 < top_p
            && top_p < 1.0
            && likely_narrow_prefix(values, best, temperature, top_p);
        if use_head
            && top_p <= 0.99
            && likely_sparse_tail(values, best, cutoff)
            && let Some((span, keep)) =
                self.sparse_prefix(values, best, temperature, top_p, cutoff)?
        {
            return Ok(Self::select(
                self.sparse[..span]
                    .iter()
                    .map(|(rank, w)| (*rank as u32, *w)),
                keep,
                rng,
            ));
        }
        if large_row
            && 0.0 < top_p
            && top_p < 1.0
            && values.len() >= FULL_BUCKET_MIN
            && likely_small_full_bucket(values)
        {
            return self.bucketed_nucleus_sample(values, best, temperature, top_p, rng);
        }
        if use_head
            && let Some((span, keep)) = self.bounded_prefix(values, best, temperature, top_p)?
        {
            let prefix = &self.head[..span];
            return Ok(Self::select(
                prefix
                    .iter()
                    .map(|token| (token.id, self.by_id[token.id as usize])),
                keep,
                rng,
            ));
        }
        self.sample_full(values, best, temperature, top_p, rng, use_head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::{hint::black_box, time::Instant};

    #[test]
    fn top_k_normalizes_nucleus_over_selected_scores_and_matches_compact() -> Result<()> {
        let values = [0.0_f32, 1., 0.5, -25., 0.5];
        let entries = [
            4,
            values[4].to_bits(),
            0,
            values[0].to_bits(),
            2,
            values[2].to_bits(),
            1,
            values[1].to_bits(),
        ];
        let row = CompactScoreRow {
            vocabulary: values.len(),
            best: 1.,
            cutoff: compact_cutoff(1.),
            entries: &entries,
        };
        let mut sampler = Sampler::default();
        for seed in 0..32 {
            let mut full = ChaCha8Rng::seed_from_u64(seed);
            let mut fast = full.clone();
            // Among the best two scores the first alone exceeds 60% mass.
            assert_eq!(
                sampler.sample_with_top_k(&values, 1., 0.6, Some(2), &mut full)?,
                1
            );
            assert_eq!(
                sampler.sample_compact_with_top_k(row, 1., 0.6, Some(2), &mut fast),
                Some(1)
            );
            assert_eq!(fast.get_word_pos(), full.get_word_pos());
            let tied = sampler.sample_with_top_k(&values, 1., 1., Some(2), &mut full)?;
            assert!(tied == 1 || tied == 2);
            assert_eq!(
                sampler.sample_compact_with_top_k(row, 1., 1., Some(2), &mut fast),
                Some(tied)
            );
            assert_eq!(fast.get_word_pos(), full.get_word_pos());
        }
        let entries = [1, 1_f32.to_bits(), 2, 0.5_f32.to_bits()];
        let too_few = CompactScoreRow {
            entries: &entries,
            ..row
        };
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        assert!(
            sampler
                .sample_compact_with_top_k(too_few, 1., 0.95, Some(3), &mut rng)
                .is_none()
        );
        assert_eq!(rng.get_word_pos(), 0);
        Ok(())
    }

    #[test]
    fn compact_draw_matches_full_scores_and_leaves_ambiguous_rng_untouched() -> Result<()> {
        let mut values = vec![-34.; 8192];
        values[..6].copy_from_slice(&[0., -0., -0.73, -1.31, -2.12, -3.46]);
        let retained = |scores: &[f32], cutoff: f32| {
            scores
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, x)| **x > cutoff)
                .flat_map(|(i, x)| [i as u32, x.to_bits()])
                .collect::<Vec<_>>()
        };
        let mut sampler = Sampler::default();
        for (temperature, p) in [(0.6, 0.9), (1.0, 1.0)] {
            let cutoff = compact_cutoff(temperature);
            let entries = retained(&values, cutoff);
            let row = CompactScoreRow {
                vocabulary: values.len(),
                best: 0.,
                cutoff,
                entries: &entries,
            };
            for seed in 0..16 {
                let mut control = ChaCha8Rng::seed_from_u64(seed);
                let mut fast = control.clone();
                let expected =
                    sampler.sample_full(&values, 0., temperature, p, &mut control, false)?;
                assert_eq!(
                    sampler.sample_compact(row, temperature, p, &mut fast),
                    Some(expected)
                );
                assert_eq!(fast.get_word_pos(), control.get_word_pos());
            }
        }
        values[2..].fill(-21.);
        let cutoff = compact_cutoff(1.);
        let entries = retained(&values, cutoff);
        let row = CompactScoreRow {
            vocabulary: values.len(),
            best: 0.,
            cutoff,
            entries: &entries,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let before = rng.get_word_pos();
        assert!(sampler.sample_compact(row, 1., 0.5, &mut rng).is_none());
        assert_eq!(rng.get_word_pos(), before);
        Ok(())
    }

    #[test]
    fn vector_logit_scan_matches_scalar_ties_and_validation() -> Result<()> {
        let mut rng = ChaCha8Rng::seed_from_u64(190);
        let bits = |row: Option<(usize, f32)>| row.map(|(i, v)| (i, v.to_bits()));
        for len in [0, 1, 127, 255, 256, 257, 510, 513, 8192, 200_058] {
            let mut storage: Vec<_> = (0..=len)
                .map(|_| {
                    let v = f32::from_bits(rng.random());
                    if v.is_finite() { v } else { -3.0 }
                })
                .collect();
            let row = &mut storage[1..];
            assert_eq!(bits(best_logit(row).ok()), bits(best_logit_scalar(row)));
            if len > 32 {
                row.fill(-1.0);
                for (first, second) in [(7, 8), (31, 32), (len - 2, len - 1)] {
                    row[first] = -0.0;
                    row[second] = 0.0;
                    assert_eq!(
                        bits(best_logit(row).ok()),
                        Some((first, (-0.0_f32).to_bits()))
                    );
                    row[first] = -1.0;
                    row[second] = -1.0;
                }
            }
            if len > 0 {
                for value in [
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    f32::from_bits(0x7f80_0001),
                ] {
                    for i in [0, len / 2, len - 1] {
                        let saved = row[i];
                        row[i] = value;
                        assert!(best_logit(row).is_err());
                        row[i] = saved;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vector_sparse_scan_matches_scalar_cutoff_and_order() {
        for (best, cutoff) in [
            (0., -20.),
            (0., (-20.0_f64).next_up()),
            (0., (-20.0_f64).next_down()),
            (0., -f64::MIN_POSITIVE),
            (8., -20.),
            (f32::MAX, f64::NEG_INFINITY),
        ] {
            let mut storage = [f32::MIN; 266];
            let row = &mut storage[1..];
            let edge = best + cutoff as f32;
            row[2] = best;
            row[7] = edge.next_up();
            row[8] = edge;
            row[9] = edge.next_down().max(f32::MIN);
            row[33] = best;
            row[264] = best;
            if !row[8].is_finite() {
                row[8] = f32::MIN;
            }
            let mut reference = Vec::new();
            let mut fast = Vec::new();
            let words = |pairs: &[SparseToken]| {
                pairs
                    .iter()
                    .map(|(token, delta)| (*token, delta.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert!(sparse_deltas_scalar(
                row,
                0,
                best,
                cutoff,
                &mut reference,
                row.len() / 8
            ));
            assert!(sparse_deltas(row, best, cutoff, &mut fast));
            assert_eq!(words(&fast), words(&reference));
            row.fill(best);
            fast.clear();
            assert!(!sparse_deltas(row, best, cutoff, &mut fast));
        }
    }

    #[test]
    #[ignore = "CPU timing, so run explicitly on a quiet host"]
    fn vector_logit_scan_benchmark() -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut rng = ChaCha8Rng::seed_from_u64(290);
        for vocab in [128, 256, 4096, 120_832, 200_058, 262_144] {
            let mut values: Vec<f32> = (0..vocab).map(|_| rng.random()).collect();
            let samples = (8_388_608 / vocab).min(4096);
            for (location, index) in [("early", vocab / 8), ("late", vocab - 1)] {
                values[index] = 2.0;
                let run = |accelerated| -> Result<f64> {
                    let start = Instant::now();
                    for _ in 0..samples {
                        let row = black_box(&values);
                        let best = if accelerated {
                            best_logit(row)?
                        } else {
                            best_logit_scalar(row).unwrap()
                        };
                        black_box(best);
                    }
                    Ok(start.elapsed().as_secs_f64() * 1e6 / samples as f64)
                };
                let controls = best_logit_scalar(&values).unwrap();
                assert_eq!(best_logit(&values)?, controls);
                run(false)?;
                run(true)?;
                let timings = (0..6)
                    .map(|_| Ok([run(false)?, run(true)?, run(false)?]))
                    .collect::<Result<Vec<_>>>()?;
                println!(
                    "{}",
                    serde_json::json!({"vocab":vocab,"best_position":location,"samples_us":timings})
                );
                values[index] = 0.0;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU timing, so run explicitly on a quiet host"]
    fn vector_sampler_benchmark() -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let vocab = 200_058;
        for (shape, width, peaked, temperature, top_p) in [
            ("greedy", 4., true, 0., 1.),
            ("sparse", 4., true, 0.8, 0.95),
            ("flat", 1., false, 0.8, 0.95),
            ("full", 4., true, 0.8, 1.),
        ] {
            let values = synthetic_scores(vocab, width, peaked);
            let count = if temperature == 0. { 64 } else { 16 };
            let mut control = Sampler::default();
            let mut candidate = Sampler::default();
            let mut before = ChaCha8Rng::seed_from_u64(329);
            let mut after = before.clone();
            for _ in 0..count {
                assert_eq!(
                    control.sample_after_scan(
                        &values,
                        best_logit_scalar(&values).unwrap(),
                        temperature,
                        top_p,
                        &mut before,
                    )?,
                    candidate.sample(&values, temperature, top_p, &mut after)?,
                );
            }
            assert_eq!(before.random::<u64>(), after.random::<u64>());

            let mut run = |fast| -> Result<f64> {
                let mut rng = ChaCha8Rng::seed_from_u64(329);
                let start = Instant::now();
                for _ in 0..count {
                    let row = black_box(values.as_slice());
                    let id = if fast {
                        candidate.sample(row, temperature, top_p, &mut rng)?
                    } else {
                        control.sample_after_scan(
                            row,
                            best_logit_scalar(row).unwrap(),
                            temperature,
                            top_p,
                            &mut rng,
                        )?
                    };
                    black_box(id);
                }
                Ok(start.elapsed().as_secs_f64() * 1e6 / count as f64)
            };
            let timings = (0..6)
                .map(|_| Ok([run(false)?, run(true)?, run(false)?]))
                .collect::<Result<Vec<_>>>()?;
            println!(
                "{}",
                serde_json::json!({"shape":shape,"vocab":vocab,"samples_us":timings})
            );
        }
        Ok(())
    }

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

    fn synthetic_scores(len: usize, width: f32, sparse: bool) -> Vec<f32> {
        let mut rng = ChaCha8Rng::seed_from_u64(969);
        (0..len)
            .map(|i| {
                let score = width * (rng.random::<f32>() * 2.0 - 1.0);
                if sparse && i % 193 == 0 {
                    score + 18.0
                } else {
                    score
                }
            })
            .collect()
    }

    #[test]
    fn bounded_nucleus_matches_sorted_boundary_and_seeded_choices() -> Result<()> {
        let peaked = synthetic_scores(8192, 4.0, true);
        let flat = synthetic_scores(8192, 1.0, false);
        let mut boundary = vec![f32::MIN; 8192];
        boundary[..4].copy_from_slice(&[0., -0., 0., -0.]);
        let mut fast = Sampler::default();
        let mut reference = Sampler::default();
        let (_, best) = best_logit(&peaked)?;
        assert!(likely_narrow_prefix(&peaked, best, 0.8, 0.95));
        assert!(!likely_narrow_prefix(
            &flat,
            best_logit(&flat)?.1,
            1.0,
            0.95,
        ));
        let (span, mass) = fast.bounded_prefix(&peaked, best, 0.8, 0.95)?.unwrap();
        reference.rank(&peaked)?;
        let weights: Vec<_> = reference
            .order
            .iter()
            .map(|t| weight(peaked[t.id as usize], best, 0.8))
            .collect();
        let target = weights.iter().sum::<f64>() * 0.95;
        assert!(weights[..span - 1].iter().sum::<f64>() < target);
        assert!(mass >= target);
        assert_eq!(
            mass.to_bits(),
            weights[..span].iter().sum::<f64>().to_bits()
        );
        assert!(fast.bounded_prefix(&boundary, 0., 1., 0.5)?.is_none());

        let mut oracle_rng = ChaCha8Rng::seed_from_u64(8871);
        let mut actual_rng = oracle_rng.clone();
        for (values, temperature, p) in [
            (&peaked, 0.8, 0.95),
            (&flat, 1.0, 0.95),
            (&boundary, 1.0, 0.5),
            (&peaked, 2.0, 1.0),
            (&peaked, 0.1, f64::from_bits(1)),
        ] {
            let (_, best) = best_logit_scalar(values).unwrap();
            for _ in 0..12 {
                let expected =
                    reference.sample_full(values, best, temperature, p, &mut oracle_rng, false)?;
                assert_eq!(
                    fast.sample(values, temperature, p, &mut actual_rng)?,
                    expected
                );
            }
        }
        assert_eq!(actual_rng.random::<u64>(), oracle_rng.random::<u64>());
        Ok(())
    }

    #[test]
    fn sparse_tail_certifies_the_same_prefix_or_falls_back() -> Result<()> {
        let peaked = synthetic_scores(8192, 4.0, true);
        let broad = synthetic_scores(8192, 11.0, false);
        let mut tie = vec![-21.; 8192];
        tie[..2].copy_from_slice(&[-0., 0.]);
        let mut zero_tail = vec![f32::MIN; 8192];
        zero_tail[..2].copy_from_slice(&[-0., 0.]);
        let mut extreme = vec![f32::MIN; 8192];
        extreme[23] = f32::MAX;
        let mut fast = Sampler::default();
        let mut oracle = Sampler::default();

        let (_, best) = best_logit(&peaked)?;
        assert!(likely_sparse_tail(&peaked, best, -16.));
        let (span, keep) = fast.sparse_prefix(&peaked, best, 0.8, 0.95, -16.)?.unwrap();
        oracle.rank(&peaked)?;
        assert!(
            fast.sparse[..span]
                .iter()
                .zip(&oracle.order)
                .all(|((a, _), b)| *a as u32 == b.id)
        );
        let weights = oracle
            .order
            .iter()
            .map(|t| weight(peaked[t.id as usize], best, 0.8));
        let target = weights.clone().sum::<f64>() * 0.95;
        assert!(weights.clone().take(span - 1).sum::<f64>() < target && keep >= target);
        assert_eq!(weights.take(span).sum::<f64>().to_bits(), keep.to_bits());
        // Known tail mass can prove that a tied head needs both tokens.
        assert_eq!(fast.sparse_prefix(&tie, 0., 1., 0.5, -20.)?, Some((2, 2.)));
        assert_eq!(
            fast.sparse_prefix(&zero_tail, 0., 1., 0.5, -20.)?,
            Some((1, 1.))
        );
        let mut hidden_tail = zero_tail.clone();
        hidden_tail[17] = -21.;
        assert!(
            fast.sparse_prefix(&hidden_tail, 0., 1., 0.5, -20.)?
                .is_none()
        );

        let mut oracle_rng = ChaCha8Rng::seed_from_u64(1981);
        let mut fast_rng = oracle_rng.clone();
        for (values, temperature, top_p) in [
            (&peaked, 0.8, 0.95),
            (&peaked, 0.4, 0.99),
            (&peaked, 0.8, 0.999),
            (&broad, 0.8, 0.95),
            (&tie, 1., 0.5),
            (&zero_tail, 1., 0.5),
            (&tie, 1., f64::from_bits(1)),
            (&extreme, 1., 0.95),
        ] {
            let (_, best) = best_logit_scalar(values).unwrap();
            for _ in 0..12 {
                let expected =
                    oracle.sample_full(values, best, temperature, top_p, &mut oracle_rng, false)?;
                let actual = fast.sample(values, temperature, top_p, &mut fast_rng)?;
                assert!(expected == actual, "seeded sample differs");
            }
        }
        assert_eq!(oracle_rng.random::<u64>(), fast_rng.random::<u64>());
        Ok(())
    }

    #[test]
    fn full_distribution_preserves_seed_and_keeps_ambiguous_tail_draws() -> Result<()> {
        let mut tie = vec![-21.; 8193];
        tie[5] = -0.;
        tie[11] = 0.;
        let mut fast = Sampler::default();
        let mut oracle = Sampler::default();
        let (_, best) = best_logit(&tie)?;
        assert_eq!(fast.collect_sparse_weights(&tie, best, 1., -20.)?, Some(2.));
        fast.sort_sparse_weights();
        assert_eq!(fast.certified_full_draw(tie.len(), 0.25), Some(11));
        assert_eq!(fast.certified_full_draw(tie.len(), 0.75), Some(5));
        assert_eq!(fast.certified_full_draw(tie.len(), 0.5 - 1e-7), None);
        assert_eq!(fast.certified_full_draw(tie.len(), 1. - 1e-7), None);

        let dense = vec![0.; tie.len()];
        let mut before = ChaCha8Rng::seed_from_u64(4096);
        let mut after = before.clone();
        assert_eq!(
            fast.sparse_full_sample(&dense, 0., 1., -20., &mut after)?,
            None,
        );
        assert_eq!(before.random::<u64>(), after.random::<u64>());

        let mut extreme = vec![f32::MIN; tie.len()];
        extreme[513] = f32::MAX;
        let peaked = synthetic_scores(tie.len(), 4., true);
        let broad = synthetic_scores(tie.len(), 11., false);
        for (values, temperature) in [
            (&tie, 1.),
            (&peaked, 0.8),
            (&broad, 0.8),
            (&dense, 1.),
            (&extreme, f64::MAX),
            (&peaked, f64::from_bits(1)),
        ] {
            let (_, best) = best_logit_scalar(values).unwrap();
            for _ in 0..24 {
                assert_eq!(
                    fast.sample(values, temperature, 1., &mut after)?,
                    oracle.sample_full(values, best, temperature, 1., &mut before, false)?,
                );
            }
            assert_eq!(before.random::<u64>(), after.random::<u64>());
        }
        Ok(())
    }

    #[test]
    fn dense_buckets_preserve_order_choices_and_rng() -> Result<()> {
        let vocab = 8193;
        let flat = synthetic_scores(vocab, 1., false);
        let broad = synthetic_scores(vocab, 11., false);
        let quantized: Vec<_> = broad.iter().map(|&v| (v * 8.).round() / 8.).collect();
        let uniform = vec![0.; vocab];
        let mut edge = vec![-100.; vocab];
        edge[0] = 0.;
        edge[1] = -1.;
        let mut fast = Sampler::default();
        let mut oracle = Sampler::default();
        let mut checked = Sampler::default();
        let mut from = ChaCha8Rng::seed_from_u64(2906);
        let mut to = from.clone();
        let mut certified = 0;
        for (row, temperature) in [
            (&flat, 0.8),
            (&broad, 1.8),
            (&quantized, 1.),
            (&uniform, 0.8),
            (&edge, 1.),
            (&broad, f64::from_bits(1)),
        ] {
            let best = best_logit(row)?.1;
            checked.prepare_full_bins(row, best, temperature);
            for _ in 0..24 {
                let mut probe = to.clone();
                let expected = oracle.sample_full(row, best, temperature, 1., &mut from, false)?;
                if let Some(id) = checked.certified_full_bucket(row, probe.random::<f64>()) {
                    certified += 1;
                    assert_eq!(id, expected);
                }
                assert_eq!(
                    fast.bucketed_full_sample(row, best, temperature, &mut to)?,
                    expected
                );
            }
            assert_eq!(from.random::<u64>(), to.random::<u64>());
        }
        assert!(certified >= 48);
        checked.prepare_full_bins(&edge, 0., 1.);
        let at_bucket_boundary = 1. / (1. + (-1.0_f64).exp());
        assert_eq!(
            checked.certified_full_bucket(&edge, at_bucket_boundary),
            None
        );
        Ok(())
    }

    #[test]
    fn dense_nucleus_buckets_match_sorted_prefix_draws() -> Result<()> {
        let vocab = 16_385;
        let broad = synthetic_scores(vocab, 9.0, false);
        let flat = synthetic_scores(vocab, 0.4, false);
        let quantized: Vec<_> = broad.iter().map(|&v| (v * 4.).round() * 0.25).collect();
        let mut edge = vec![f32::MIN; vocab];
        edge[7] = -0.;
        edge[15] = 0.;
        let mut fast = Sampler::default();
        let mut checked = Sampler::default();
        let mut oracle = Sampler::default();
        let mut from = ChaCha8Rng::seed_from_u64(63_551);
        let mut to = from.clone();
        let mut certified = 0;
        for (row, temperature, top_p) in [
            (&broad, 0.8, 0.9),
            (&flat, 1., 0.95),
            (&quantized, 1.1, 0.9999),
            (&edge, 1., 0.5),
            (&broad, 1., f64::from_bits(1)),
        ] {
            let best = best_logit(row)?.1;
            checked.prepare_full_bins(row, best, temperature);
            for _ in 0..24 {
                let mut probe = to.clone();
                let expected =
                    oracle.sample_full(row, best, temperature, top_p, &mut from, false)?;
                if let Some(id) = checked.certified_nucleus_bucket(row, top_p, probe.random()) {
                    assert_eq!(id, expected);
                    certified += 1;
                }
                assert_eq!(
                    fast.bucketed_nucleus_sample(row, best, temperature, top_p, &mut to)?,
                    expected,
                );
            }
            assert_eq!(from.random::<u64>(), to.random::<u64>());
        }
        assert!(certified >= 48);
        checked.prepare_full_bins(&edge, 0., 1.);
        assert_eq!(checked.certified_nucleus_bucket(&edge, 0.5, 0.25), None);

        let mut ambiguous = vec![f32::MIN; vocab];
        ambiguous[7] = 0.;
        ambiguous[19] = -2.;
        ambiguous[27] = -4.;
        let through_second = 1. + (-2.0_f64).exp();
        let p = through_second / (through_second + (-4.0_f64).exp());
        checked.prepare_full_bins(&ambiguous, 0., 1.);
        // The crossing can include the third token, but this draw is
        // safely within the first bucket under either possible prefix.
        assert_eq!(
            checked.certified_nucleus_bucket(&ambiguous, p, 0.01),
            Some(7)
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU timing, so run explicitly on a quiet host"]
    fn dense_bucket_cpu_benchmark() -> Result<()> {
        let vocab: usize = 200_058;
        let mut misleading = vec![0.; vocab];
        for v in misleading.iter_mut().step_by(vocab.div_ceil(64)) {
            *v = -30.;
        }
        let broad = synthetic_scores(vocab, 11., false);
        let quantized = broad.iter().map(|&v| (v * 8.).round() / 8.).collect();
        for (shape, row, temp) in [
            ("small_broad", synthetic_scores(8192, 11., false), 0.8),
            (
                "entry_broad",
                synthetic_scores(FULL_BUCKET_MIN, 11., false),
                0.8,
            ),
            ("mid_flat", synthetic_scores(65_536, 1., false), 0.8),
            ("broad", broad, 0.8),
            ("flat", synthetic_scores(vocab, 1., false), 0.8),
            ("quantized", quantized, 0.8),
            ("uniform", vec![0.; vocab], 1.),
            ("misleading", misleading, 1.),
            ("peaked", synthetic_scores(vocab, 4., true), 0.8),
        ] {
            let vocab = row.len();
            let mut control = Sampler::default();
            let mut fast = Sampler::default();
            let mut probe = Sampler::default();
            let mut before = ChaCha8Rng::seed_from_u64(741);
            let mut after = before.clone();
            let (_, best) = best_logit(&row)?;
            let old_sample = |sampler: &mut Sampler, row: &[f32], rng: &mut ChaCha8Rng| {
                let best = best_logit(row)?.1;
                let cutoff = -20. * temp;
                if likely_sparse_tail(row, best, cutoff)
                    && let Some(token) = sampler.sparse_full_sample(row, best, temp, cutoff, rng)?
                {
                    Ok(token)
                } else {
                    sampler.sample_full(row, best, temp, 1., rng, false)
                }
            };
            let bucket_hint = vocab >= FULL_BUCKET_MIN && likely_small_full_bucket(&row);
            if bucket_hint {
                probe.prepare_full_bins(&row, best, temp);
            }
            let mut certified = 0;
            for _ in 0..24 {
                let expected = old_sample(&mut control, &row, &mut before)?;
                let mut trial = after.clone();
                if bucket_hint
                    && let Some(id) = probe.certified_full_bucket(&row, trial.random::<f64>())
                {
                    certified += 1;
                    assert_eq!(id, expected);
                }
                assert_eq!(fast.sample(&row, temp, 1., &mut after)?, expected);
            }
            assert_eq!(before.random::<u64>(), after.random::<u64>());
            let mut run = |candidate| -> Result<f64> {
                let mut rng = ChaCha8Rng::seed_from_u64(741);
                let start = Instant::now();
                for _ in 0..24 {
                    let row = black_box(row.as_slice());
                    let id = if candidate {
                        fast.sample(row, temp, 1., &mut rng)?
                    } else {
                        old_sample(&mut control, row, &mut rng)?
                    };
                    black_box(id);
                }
                Ok(start.elapsed().as_secs_f64() * 1e6 / 24.)
            };
            run(false)?;
            run(true)?;
            let timings = (0..6)
                .map(|_| Ok([run(false)?, run(true)?, run(false)?]))
                .collect::<Result<Vec<_>>>()?;
            println!(
                "{}",
                serde_json::json!({"shape":shape,"vocab":vocab,"bucket_hint":bucket_hint,"certified_buckets":certified,
                    "checked":24,"samples_us":timings})
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU timing, so run explicitly on a quiet host"]
    fn full_distribution_cpu_benchmark() -> Result<()> {
        let vocab: usize = 200_058;
        let mut tie = vec![-21.; vocab];
        tie[..2].copy_from_slice(&[-0., 0.]);
        let mut false_positive = vec![0.; vocab];
        for v in false_positive.iter_mut().step_by(vocab.div_ceil(64)) {
            *v = -30.;
        }
        for (shape, row, temp) in [
            ("sparse", synthetic_scores(vocab, 4., true), 0.8),
            ("tied", tie, 1.),
            ("broad", synthetic_scores(vocab, 11., false), 0.8),
            ("flat", synthetic_scores(vocab, 1., false), 0.8),
            ("misleading", false_positive, 1.),
        ] {
            let mut control = Sampler::default();
            let mut fast = Sampler::default();
            let mut before = ChaCha8Rng::seed_from_u64(241);
            let mut after = before.clone();
            let (_, best) = best_logit(&row)?;
            let sparse_hint = likely_sparse_tail(&row, best, -20. * temp);
            let mut confirmed = 0;
            for _ in 0..16 {
                let expected = control.sample_full(&row, best, temp, 1., &mut before, false)?;
                if let Some(id) = sparse_hint
                    .then(|| fast.sparse_full_sample(&row, best, temp, -20. * temp, &mut after))
                    .transpose()?
                    .flatten()
                {
                    confirmed += 1;
                    assert_eq!(id, expected);
                } else {
                    assert_eq!(
                        control.sample_full(&row, best, temp, 1., &mut after, false)?,
                        expected
                    );
                }
            }
            assert_eq!(before.random::<u64>(), after.random::<u64>());
            let mut run = |candidate| -> Result<f64> {
                let mut rng = ChaCha8Rng::seed_from_u64(241);
                let start = Instant::now();
                for _ in 0..16 {
                    let row = black_box(row.as_slice());
                    let id = if candidate {
                        fast.sample(row, temp, 1., &mut rng)?
                    } else {
                        control.sample_full(row, best_logit(row)?.1, temp, 1., &mut rng, false)?
                    };
                    black_box(id);
                }
                Ok(start.elapsed().as_secs_f64() * 1e6 / 16.)
            };
            run(false)?;
            run(true)?;
            let timings = (0..6)
                .map(|_| Ok([run(false)?, run(true)?, run(false)?]))
                .collect::<Result<Vec<_>>>()?;
            println!(
                "{}",
                serde_json::json!({"shape":shape,"vocab":vocab,"sparse_hint":sparse_hint,
                    "confirmed":confirmed,"checked":16,"samples_us":timings})
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU timing, so run explicitly on a quiet host"]
    fn sampler_cpu_benchmark() -> Result<()> {
        let len = 200_058;
        let mut control = Sampler::default();
        let mut candidate = Sampler::default();
        for (label, width, sparse, p) in [
            ("peaked", 4.0, true, 0.95),
            ("broad", 11.0, false, 0.95),
            ("flat", 1.0, false, 0.95),
            ("full", 4.0, true, 1.0),
        ] {
            let values = synthetic_scores(len, width, sparse);
            let mut sample = |accelerated| -> Result<f64> {
                let mut rng = ChaCha8Rng::seed_from_u64(17);
                let start = Instant::now();
                for _ in 0..8 {
                    if accelerated {
                        black_box(candidate.sample(black_box(&values), 0.8, p, &mut rng)?);
                    } else {
                        let (_, best) = best_logit(black_box(&values))?;
                        black_box(control.sample_full(&values, best, 0.8, p, &mut rng, false)?);
                    }
                }
                Ok(start.elapsed().as_secs_f64() * 1e6 / 8.)
            };
            sample(false)?;
            sample(true)?;
            let mut timings = Vec::new();
            for _ in 0..6 {
                timings.push([sample(false)?, sample(true)?, sample(false)?]);
            }
            println!(
                "{}",
                serde_json::json!({"shape": label, "vocab": len, "top_p": p, "samples_us": timings})
            );
        }
        Ok(())
    }
}
