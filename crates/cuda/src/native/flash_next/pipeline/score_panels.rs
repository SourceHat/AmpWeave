pub(super) struct ScorePanels {
    pub(super) vocabulary: usize,
    pub(super) panels: Vec<Vec<f32>>,
}

impl ScorePanels {
    pub(super) fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.panels
            .iter()
            .flat_map(|panel| panel.chunks_exact(self.vocabulary))
    }

    /// Move singleton panels; copy only rows that outlive verification.
    pub(super) fn into_peers(self, indices: Vec<usize>) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(indices.len());
        let mut indices = indices.into_iter().peekable();
        let mut first = 0;
        for values in self.panels {
            if indices.peek().is_none() {
                break;
            }
            let rows = values.len() / self.vocabulary;
            let end = first + rows;
            if rows == 1 && indices.next_if_eq(&first).is_some() {
                out.push(values);
            } else {
                while let Some(index) = indices.next_if(|&i| i < end) {
                    let start = (index - first) * self.vocabulary;
                    out.push(values[start..start + self.vocabulary].to_vec());
                }
            }
            first = end;
        }
        debug_assert!(indices.next().is_none());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_peers_keep_their_rows_across_partial_panels() {
        let scores = ScorePanels {
            vocabulary: 2,
            panels: vec![
                vec![2., -2., 3., -3., 4., -4.],
                vec![5., -5.],
                vec![6., -6., 7., -7.],
            ],
        };
        let single = scores.panels[1].as_ptr();
        let peers = scores.into_peers(vec![1, 3, 4]);
        assert_eq!(peers, [vec![3., -3.], vec![5., -5.], vec![6., -6.]]);
        assert_eq!(peers[1].as_ptr(), single);
    }
}
