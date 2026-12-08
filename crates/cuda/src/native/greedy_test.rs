use super::*;
use std::{fs::OpenOptions, io::Write};

#[test]
#[ignore = "requires one Meshify-admitted CUDA GPU"]
fn mixed_greedy_rows_preserve_picks_and_ties() -> Result<()> {
    const ROWS: usize = 8;
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut scores = gpu.zeros(ROWS * 32)?;
    let mut indices = gpu.zeros(ROWS * 32)?;
    let mut winners = gpu.zeros(ROWS)?;
    let mut words = 0;
    let mut invalid = 0;
    let mut valid = 0;
    for vocab in [9, 8193, 200_058] {
        let mut input = vec![f32::MIN; ROWS * vocab];
        let fixtures = [
            (0, vocab - 1, 7.0, Some((1, 7.0)), Some(1)),
            (1, vocab - 1, f32::NAN, Some((0, 7.0)), None),
            (2, vocab / 2, f32::INFINITY, None, None),
            (3, 0, f32::NEG_INFINITY, None, None),
            (4, vocab - 1, 1.0, None, Some(vocab as u32 - 1)),
            (5, 0, -0.0, Some((vocab - 1, 0.0)), Some(0)),
            (6, vocab - 2, f32::NAN, Some((1, 7.0)), None),
            (7, 0, f32::MIN, None, Some(0)),
        ];
        let mut expected = Vec::new();
        for (row, index, value, extra, pick) in fixtures {
            input[row * vocab + index] = value;
            if let Some((index, value)) = extra {
                input[row * vocab + index] = value;
            }
            expected.push(pick);
        }
        let extract = |input: &CudaSlice<f32>, scores: &mut _, indices: &mut _, winners: &mut _| {
            gpu.argmax(input, scores, indices, winners, (ROWS, vocab))
        };
        let mut matrix = gpu.upload(&input)?;
        assert_eq!(
            extract(&matrix, &mut scores, &mut indices, &mut winners)?,
            expected
        );
        words += input.len();
        invalid += expected.iter().filter(|p| p.is_none()).count();
        valid += expected.iter().filter(|p| p.is_some()).count();

        // The same rows and scratch can be reused immediately after a bad pick.
        input.fill(f32::MIN);
        gpu.stream.memcpy_htod(&input, &mut matrix)?;
        assert_eq!(
            extract(&matrix, &mut scores, &mut indices, &mut winners)?,
            vec![Some(0); ROWS]
        );
        words += input.len();
        valid += ROWS;
    }
    let path = std::env::var_os("AMPWEAVE_GREEDY_REPORT").context("report")?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(
        &mut out,
        &serde_json::json!({
            "passed": true, "vocabulary_widths": 3, "verified_logit_count": words,
            "valid_rows": valid, "invalid_rows": invalid,
        }),
    )?;
    writeln!(out)?;
    Ok(())
}
