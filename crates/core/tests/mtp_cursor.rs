use ampweave_core::scheduler::{Pending, Scheduler};
use anyhow::Result;
use std::time::Instant;

#[test]
fn committed_proposals_advance_decode_without_replaying_their_inputs() -> Result<()> {
    let now = Instant::now();
    let mut scheduler = Scheduler::new_qwen_hybrid(2048, 1, 1024, 1024)?;
    scheduler
        .submit(Pending {
            id: 1,
            prompt: (0..510).collect(),
            max_output: 7,
            scope: [0; 32],
            received: now,
        })
        .unwrap();
    loop {
        let batch = scheduler.next_turn()?.batch.unwrap();
        let done = batch.items[0].logits;
        assert_eq!(scheduler.decode_lookahead(&batch.items[0], 3), 0);
        scheduler.completed(batch)?;
        if done {
            break;
        }
    }

    scheduler.next_token(1, 900)?;
    let mut batch = scheduler.next_turn()?.batch.unwrap();
    assert_eq!(batch.items[0].start_pos, 510);
    assert_eq!(batch.items[0].pages.len(), 2);
    assert_eq!(scheduler.decode_lookahead(&batch.items[0], 3), 1);
    batch.items[0].tokens.push(901);
    scheduler.completed(batch)?;
    assert!(scheduler.next_token(1, 902).is_err());
    scheduler.next_token_after(1, 902, 2)?;

    let mut batch = scheduler.next_turn()?.batch.unwrap();
    assert_eq!(batch.items[0].start_pos, 512);
    assert_eq!(batch.items[0].pages.len(), 3);
    assert_eq!(batch.items[0].tokens, [902]);
    assert_eq!(scheduler.decode_lookahead(&batch.items[0], 3), 3);
    batch.items[0].tokens.extend([903, 904]);
    scheduler.completed(batch)?;
    scheduler.next_token_after(1, 905, 3)?;

    let batch = scheduler.next_turn()?.batch.unwrap();
    assert_eq!(batch.items[0].start_pos, 515);
    assert_eq!(batch.items[0].tokens, [905]);
    assert_eq!(scheduler.decode_lookahead(&batch.items[0], 3), 0);
    scheduler.completed(batch)?;
    scheduler.finish(1);
    assert_eq!(scheduler.count().1, 0);
    Ok(())
}
