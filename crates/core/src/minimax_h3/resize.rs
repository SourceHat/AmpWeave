use image::RgbImage;

const FRACTION_BITS: u32 = 22;
const UNIT: i64 = 1 << FRACTION_BITS;

struct Filter {
    first: usize,
    weights: Vec<i32>,
}

fn sinc(x: f64) -> f64 {
    if x == 0. {
        1.
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

fn axis(input: usize, output: usize) -> Vec<Filter> {
    let scale = input as f64 / output as f64;
    let window = scale.max(1.);
    let radius = 3. * window;
    let reciprocal = window.recip();
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            let first = (center - radius + 0.5).max(0.) as usize;
            let end = ((center + radius + 0.5) as usize).min(input);
            let mut weights = (first..end)
                .map(|i| {
                    let x = (i as f64 - center + 0.5) * reciprocal;
                    if (-3. ..3.).contains(&x) {
                        sinc(x) * sinc(x / 3.)
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>();
            let sum: f64 = weights.iter().sum();
            for w in &mut weights {
                *w /= sum;
            }
            Filter {
                first,
                weights: weights
                    .into_iter()
                    .map(|w| (w * UNIT as f64).round() as i32)
                    .collect(),
            }
        })
        .collect()
}

fn pixel(weights: &[i32], mut fetch: impl FnMut(usize) -> [u8; 3], output: &mut [u8]) {
    let mut rgb = [UNIT / 2; 3];
    for (i, &weight) in weights.iter().enumerate() {
        let color = fetch(i);
        for ch in 0..3 {
            rgb[ch] += i64::from(color[ch]) * i64::from(weight);
        }
    }
    for (out, value) in output.iter_mut().zip(rgb) {
        *out = (value >> FRACTION_BITS).clamp(0, 255) as u8;
    }
}

/// Separable Lanczos-3 with the reference's 8-bit rounding after each axis.
pub(super) fn resize(image: RgbImage, [width, height]: [u32; 2]) -> RgbImage {
    let (source_width, source_height) = image.dimensions();
    let image = if source_width != width {
        let filters = axis(source_width as usize, width as usize);
        let mut out = RgbImage::new(width, source_height);
        for (src, dst) in image
            .as_raw()
            .chunks_exact(source_width as usize * 3)
            .zip(out.as_mut().chunks_exact_mut(width as usize * 3))
        {
            for (filter, rgb) in filters.iter().zip(dst.chunks_exact_mut(3)) {
                pixel(
                    &filter.weights,
                    |i| {
                        let offset = 3 * (filter.first + i);
                        src[offset..offset + 3].try_into().unwrap()
                    },
                    rgb,
                );
            }
        }
        out
    } else {
        image
    };
    if source_height == height {
        return image;
    }
    let stride = width as usize * 3;
    let src = image.as_raw();
    let mut out = RgbImage::new(width, height);
    for (filter, dst) in axis(source_height as usize, height as usize)
        .iter()
        .zip(out.as_mut().chunks_exact_mut(stride))
    {
        for (column, rgb) in dst.chunks_exact_mut(3).enumerate() {
            pixel(
                &filter.weights,
                |i| {
                    let offset = (filter.first + i) * stride + 3 * column;
                    src[offset..offset + 3].try_into().unwrap()
                },
                rgb,
            );
        }
    }
    out
}

#[test]
fn matches_pillow_rgb_lanczos() {
    use sha2::{Digest, Sha256};
    for (width, height, size, digest) in [
        (
            7,
            11,
            [37, 19],
            "ba9cbe053921557d107a8c134fb90c01893d317dec51517064671ed0d3083907",
        ),
        (
            57,
            43,
            [17, 12],
            "cf042c0e937134d81668dc7abdee1e6f3ebb7cd3f684d30fb82192a0821d45a6",
        ),
        (
            41,
            19,
            [41, 7],
            "cd6da8290658601717c994599bbd9a942f1464f4606b457eb86b3d538d709433",
        ),
        (
            113,
            73,
            [1600, 1024],
            "a3869b5bf5b835c4c4ff26fae41e3a061257d6cfb7513ae4fb243810b9a08bd5",
        ),
    ] {
        let pixels = (0..width * height * 3)
            .map(|i| (i * 37 + (i / 11) * 13 + 19) as u8)
            .collect();
        let image = RgbImage::from_raw(width, height, pixels).unwrap();
        assert_eq!(
            hex::encode(Sha256::digest(resize(image, size).as_raw())),
            digest
        );
    }
}
