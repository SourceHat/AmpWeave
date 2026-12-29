//! Projected images live on the host, indexed by the scheduler's physical slot.
//! Only upload the rows that intersect the current prefill slice.
use super::*;
use ampweave_core::ampweave::vision::ImageInput;

#[derive(Default)]
pub(super) struct Images(BTreeMap<usize, Vec<ImageInput>>);

impl Images {
    pub(super) fn clear(&mut self, slot: usize) {
        self.0.remove(&slot);
    }

    pub(super) fn history(&self, slot: usize, at: usize, tokens: &[u32]) -> Vec<Option<u32>> {
        let mut ids: Vec<_> = tokens.iter().copied().map(Some).collect();
        if let Some(images) = self.0.get(&slot) {
            for image in images {
                let lo = image.first_token.max(at);
                let hi = (image.first_token + image.tokens).min(at + tokens.len());
                if lo < hi {
                    ids[lo - at..hi - at].fill(None);
                }
            }
        }
        ids
    }

    pub(super) fn stage(
        &self,
        gpu: &Gpu,
        data: &mut ResidualBatch,
        pieces: &[WindowSequence],
    ) -> Result<()> {
        let layout = data.layout();
        let hidden = layout.hidden();
        let width = layout.stream_width();
        let mut base = 0;
        for s in pieces {
            if let Some(images) = self.0.get(&s.slot) {
                for image in images {
                    let lo = image.first_token.max(s.start);
                    let hi = (image.first_token + image.tokens).min(s.start + s.rows);
                    if lo >= hi {
                        continue;
                    }
                    let projected = image
                        .embeddings
                        .as_ref()
                        .context("missing image projection")?;
                    let begin = (lo - image.first_token) * hidden;
                    let n = hi - lo;
                    let mut expanded = Vec::with_capacity(n * width);
                    for row in projected[begin..begin + n * hidden].chunks_exact(hidden) {
                        for _ in 0..layout.streams() {
                            expanded.extend_from_slice(row);
                        }
                    }
                    let offset = (base + lo - s.start) * width;
                    gpu.upload_view(
                        &expanded,
                        &mut data
                            .stream_values_mut()
                            .slice_mut(offset..offset + n * width),
                    )?;
                }
            }
            base += s.rows;
        }
        Ok(())
    }
}

impl Pipeline {
    pub(in crate::native::deepseek) fn set_images(
        &mut self,
        slot: usize,
        restored: usize,
        images: Vec<ImageInput>,
    ) -> Result<()> {
        let mut end = 0;
        for im in &images {
            ensure!(
                im.tokens > 0 && im.first_token >= end,
                "invalid DeepSeek image span"
            );
            end = im
                .first_token
                .checked_add(im.tokens)
                .context("image span overflow")?;
            ensure!(
                end <= self.shape.context()
                    && (end <= restored
                        || im
                            .embeddings
                            .as_ref()
                            .is_some_and(|x| x.len() == self.residual.hidden() * im.tokens)),
                "invalid DeepSeek image projection"
            );
        }
        self.images.0.insert(slot, images);
        Ok(())
    }
}

/// Skip mask allocations entirely for ordinary text and later decode turns.
pub(super) fn masks<'a>(
    history: impl Iterator<Item = &'a Option<u32>> + Clone,
) -> (Vec<u8>, Vec<u8>) {
    if !history.clone().any(Option::is_none) {
        return (vec![], vec![]);
    }
    history
        .map(|id| (u8::from(id.is_none()), u8::from(id.is_some())))
        .unzip()
}

#[cfg(test)]
#[test]
fn mask_splits_images_at_chunk_edges_and_isolates_slots() {
    let mut images = Images::default();
    images.0.insert(
        1,
        vec![ImageInput {
            first_token: 126,
            tokens: 6,
            patch_rows: 0,
            patch_cols: 0,
            digest: [0; 32],
            patches: vec![],
            embeddings: None,
        }],
    );
    assert_eq!(images.history(1, 125, &[1, 2, 3]), [Some(1), None, None]);
    let rows = images.history(1, 130, &[4, 5, 6]);
    assert_eq!(masks(rows.iter()), (vec![1, 1, 0], vec![0, 0, 1]));
    assert_eq!(
        images.history(2, 130, &[4, 5, 6]),
        [Some(4), Some(5), Some(6)]
    );
    images.clear(1);
    assert!(
        masks(images.history(1, 130, &[4, 5, 6]).iter())
            .0
            .is_empty()
    );
}
