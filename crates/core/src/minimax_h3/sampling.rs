use super::LatentVideo;
use super::layout::check_grid;
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub struct PikaGeometry {
    pub latent: LatentVideo,
    pub audio_frames: usize,
    pub padded_frames: usize,
    pub output_frames: usize,
}

impl PikaGeometry {
    pub const FPS: usize = 24;

    pub fn new([height, width]: [usize; 2], frames: usize) -> Result<Self> {
        ensure!(
            height >= 32
                && width >= 32
                && height.is_multiple_of(32)
                && width.is_multiple_of(32)
                && frames > 0,
            "invalid Pika dimensions or duration"
        );
        // 17k+5 decoded frames, five new visual latents per group and
        // 40 stereo latent frames per second.
        let groups = frames.saturating_sub(5).div_ceil(17);
        ensure!(
            groups <= (usize::MAX - 25) / 85,
            "Pika frame extent overflow"
        );
        let padded_frames = groups * 17 + 5;
        let audio_frames = (5 * padded_frames + 1) / 3;
        Ok(Self {
            latent: LatentVideo {
                frames: groups * 5 + 2,
                height: height / 16,
                width: width / 16,
            },
            audio_frames,
            padded_frames,
            output_frames: frames,
        })
    }
}

#[test]
fn pika_keeps_the_requested_duration_after_sampling_padding() {
    let shape = PikaGeometry::new([1920, 1088], 360).unwrap();
    assert_eq!(
        (shape.output_frames, shape.padded_frames, shape.audio_frames),
        (360, 362, 603)
    );
    assert_eq!(
        (shape.latent.frames, shape.latent.height, shape.latent.width),
        (107, 120, 68)
    );
}

/// Normal Euler ladder on the image checkpoint's distillation grid.
pub fn image_sigmas(grid: &[f64], steps: usize) -> Result<Vec<f32>> {
    check_grid(grid)?;
    ensure!(
        (1..=u16::MAX as usize).contains(&steps),
        "invalid MiniMax H3 step count"
    );
    let grid = grid.iter().rev().map(|&x| x as f32).collect::<Vec<_>>();
    let n = grid.len() - 1;
    let sigma = |t: f32| {
        let position = (t / 1000.).clamp(0., 1.) * n as f32;
        let i = (position as usize).min(n - 1);
        let w = position - i as f32;
        let (a, b) = (grid[i], grid[i + 1]);
        if w < 0.5 {
            w.mul_add(b - a, a)
        } else {
            (w - 1.).mul_add(b - a, b)
        }
    };
    let (start, end) = (1000. * sigma(1000.), 1000. * sigma(1.));
    let append_zero = sigma(end).abs() > 1e-5;
    let count = steps + usize::from(!append_zero);
    let stride = if count == 1 {
        0.
    } else {
        (end - start) / (count - 1) as f32
    };
    let mut result = (0..count)
        .map(|i| {
            let t = if i < count / 2 {
                stride.mul_add(i as f32, start)
            } else if count == 1 {
                start
            } else {
                (-stride).mul_add((count - 1 - i) as f32, end)
            };
            sigma(t)
        })
        .collect::<Vec<_>>();
    if append_zero {
        result.push(0.);
    }
    ensure!(
        result.windows(2).all(|p| p[0] > p[1]),
        "MiniMax H3 sigma ladder is not decreasing"
    );
    Ok(result)
}

/// The Pika six-step soundtrack/video ladder, before the audio carry transform.
pub fn pika_sigmas(video_shift: f32) -> Result<[f32; 7]> {
    ensure!(
        video_shift.is_finite() && video_shift > 0.,
        "invalid Pika video sigma shift"
    );
    let shift = f64::from(video_shift);
    let sigmas = [1000., 750., 500., 250., 100., 40., 0.].map(|knot| {
        let base = knot / 1000.;
        (shift * base / (1. + (shift - 1.) * base)) as f32
    });
    ensure!(
        sigmas.windows(2).all(|p| p[0] > p[1]),
        "Pika sigma ladder is not decreasing"
    );
    Ok(sigmas)
}

#[test]
fn original_sampler_ladders_match_reference() {
    let grid = [
        1.0,
        0.9675236940383911,
        0.8875485062599182,
        0.75,
        0.5327739119529724,
        0.23200887441635132,
        0.0,
    ];
    let f32_bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(f32_bits(image_sigmas(&grid, 1).unwrap()), [1065353216, 0]);
    assert_eq!(
        f32_bits(image_sigmas(&grid, 6).unwrap()),
        [
            1065353216, 1064542243, 1062551231, 1058990506, 1050058151, 989724207, 0
        ]
    );
    assert_eq!(
        f32_bits(image_sigmas(&grid, 30).unwrap()),
        [
            1065353216, 1065240643, 1065128070, 1065015497, 1064902923, 1064764019, 1064486799,
            1064209580, 1063932361, 1063655141, 1063314089, 1062837302, 1062360515, 1061883729,
            1061406943, 1060797645, 1060044670, 1059291696, 1058538721, 1057785748, 1056730450,
            1054645358, 1052560264, 1050475170, 1048204152, 1044796287, 1041579422, 1036537723,
            1028409203, 989724207, 0
        ]
    );
    assert_eq!(
        pika_sigmas(12.).unwrap().map(f32::to_bits),
        [
            1065353216, 1064899778, 1064062661, 1061997773, 1058162981, 1051372203, 0
        ]
    );
}
