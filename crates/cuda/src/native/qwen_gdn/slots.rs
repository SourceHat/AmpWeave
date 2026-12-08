pub(super) struct Slots(Vec<usize>);

impl Slots {
    pub(super) fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn get(&self, slot: usize) -> Option<usize> {
        self.0.get(slot).copied()
    }

    pub(super) fn swap(&mut self, a: usize, b: usize) -> bool {
        if a >= self.len() || b >= self.len() {
            return false;
        }
        self.0.swap(a, b);
        true
    }

    pub(super) fn contiguous(&self, first: usize, count: usize) -> Option<usize> {
        let span = self.0.get(first..first.checked_add(count)?)?;
        let physical = *span.first()?;
        span.iter()
            .copied()
            .eq(physical..physical + count)
            .then_some(physical)
    }
}

#[cfg(test)]
mod tests {
    use super::Slots;

    #[test]
    fn checkpoint_reuse_keeps_live_and_snapshot_slots_distinct() {
        let mut order = Slots::new(6);
        let mut planes = [0; 6];
        let mut control = [0; 6];
        for round in 1..1025 {
            for lane in 0..2 {
                let live = order.get(lane).unwrap();
                let save = order.contiguous(lane + 4, 1).unwrap();
                let v = control[lane] + 19 + round;
                control[lane] = v + 2;
                planes[live] = v + 2;
                planes[save] = v;
                if (round + lane) % 3 != 0 {
                    let retained = (round + lane) % 2;
                    control[lane] = v + retained;
                    assert!(order.swap(lane, lane + 4));
                    planes[order.get(lane).unwrap()] += retained;
                }
                let copy = |from, to, order: &Slots, plane: &mut [usize; 6]| {
                    plane[order.get(to).unwrap()] = plane[order.get(from).unwrap()];
                };
                if round % 7 == 0 {
                    control[lane + 2] = control[lane];
                    copy(lane, lane + 2, &order, &mut planes);
                } else if round % 7 == 1 {
                    control[lane] = control[lane + 2];
                    copy(lane + 2, lane, &order, &mut planes);
                }
            }
            for (slot, want) in control[..4].iter().enumerate() {
                assert_eq!(planes[order.get(slot).unwrap()], *want);
            }
        }
        assert!(!order.swap(0, 6));
    }

    #[test]
    fn mapped_checkpoint_runs_require_contiguous_storage() {
        let mut order = Slots::new(6);
        assert_eq!(order.contiguous(3, 3), Some(3));
        assert!(order.swap(0, 5));
        assert_eq!(order.contiguous(5, 1), Some(0));
        assert_eq!(order.contiguous(3, 3), None);
        assert_eq!(order.contiguous(0, 0), None);
        assert_eq!(order.contiguous(usize::MAX, 2), None);
    }
}
