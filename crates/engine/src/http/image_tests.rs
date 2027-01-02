use super::*;
use ampweave_core::{ampweave::vision::Vision, chat::ReasoningVision};
use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, RgbImage};
use std::io::Cursor;

fn screenshot(w: u32, h: u32) -> Result<String> {
    let mut png = Cursor::new(Vec::new());
    RgbImage::new(w, h).write_to(&mut png, ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    ))
}

fn qwen() -> Result<ReasoningVision> {
    Ok(ReasoningVision::Qwen(
        serde_json::from_value(json!({
            "image_processor_type":"Qwen2VLImageProcessor","patch_size":16,
            "temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],
            "image_std":[0.5,0.5,0.5],"size":{"shortest_edge":65536,"longest_edge":16777216},
            "rescale_factor":1.0/255.0,"resample":3,"do_convert_rgb":true,
            "do_resize":true,"do_rescale":true,"do_normalize":true
        }))?,
        123,
    ))
}

#[test]
fn nine_full_hd_screenshots_preserve_every_turn_and_leave_room_for_output() -> Result<()> {
    let processor = qwen()?;
    let uri = screenshot(1920, 1080)?;
    let history = |context| {
        let parts = (0..9)
            .map(|_| processor.plan(&uri))
            .collect::<Result<_>>()?;
        let ids = (0..9)
            .flat_map(|i| [500 + i, processor.marker(), 700 + i])
            .collect();
        expand_images(ids, processor.marker(), parts, context, false)
    };
    let length = 9 * (2040 + 2);
    let (ids, images) = history(length + 1)?;
    assert_eq!(ids.len(), length);
    assert_eq!(images.len(), 9);
    for (i, image) in images.iter().enumerate() {
        let start = i * 2042 + 1;
        assert_eq!((image.input.first_token, image.input.tokens), (start, 2040));
        assert_eq!(ids[start - 1], 500 + i as u32);
        assert!(
            ids[start..start + 2040]
                .iter()
                .all(|&id| id == processor.marker())
        );
        assert_eq!(ids[start + 2040], 700 + i as u32);
        assert!(image.input.patches.is_empty());
    }
    assert!(
        history(length)
            .err()
            .unwrap()
            .to_string()
            .contains("context")
    );
    assert!(expand_images(vec![123], 123, vec![], length, false).is_err());
    assert!(processor.plan("data:image/png;base64,AAAA").is_err());
    Ok(())
}

fn glm() -> Result<ReasoningVision> {
    let glm = ReasoningVision::Glm5(
        serde_json::from_value(json!({
            "image_processor_type":"Glm5NextImageProcessor","patch_size":14,
            "temporal_patch_size":2,"merge_size":2,"do_rescale":true,"patch_expand_factor":1,
            "image_mean":[0.,0.,0.],"image_std":[1.,1.,1.],"min_image_tokens":16,"max_image_tokens":512
        }))?,
        99,
    );
    Ok(glm)
}

#[test]
fn every_hybrid_processor_uses_per_image_geometry() -> Result<()> {
    let glm = glm()?;
    let uri = screenshot(1024, 1024)?;
    for (processor, count, previous) in [
        (glm, 2, 512),
        (ReasoningVision::DeepSeek1214, 4, 2048),
        (ReasoningVision::Mistral5, 4, 4096),
    ] {
        let marker = processor.marker();
        let parts = (0..count)
            .map(|_| processor.plan(&uri))
            .collect::<Result<_>>()?;
        let breaks = matches!(processor, ReasoningVision::Mistral5);
        let (ids, plans) = expand_images(vec![marker; count], marker, parts, 32768, breaks)?;
        assert!(ids.len() > previous);
        assert_eq!(plans.len(), count);
        for (i, plan) in plans.iter().enumerate() {
            assert_eq!(plan.input.first_token, i * plan.input.tokens);
            if breaks {
                assert_eq!(
                    ids[plan.input.first_token + plan.input.tokens - 1],
                    ampweave_core::vision_cpu::mistral5::END
                );
            }
        }
        let small = processor.plan(&screenshot(112, 112)?)?.prepare()?;
        assert!(!small.patches.is_empty());
    }
    Ok(())
}

#[test]
fn inkling_full_size_images_can_coexist_and_oversized_images_fit_the_grid() -> Result<()> {
    let vision = inkling();
    let uri = screenshot(2048, 1024)?;
    let plans = vec![
        ImageInput::plan(&uri, &vision)?,
        ImageInput::plan(&uri, &vision)?,
    ];
    let (ids, plans) = expand_images(vec![22, 5, 22], 22, plans, 4098, false)?;
    assert_eq!(ids.len(), 4097);
    assert_eq!(plans[1].input.first_token, 2049);
    let fitted = ImageInput::plan(&screenshot(2049, 1024)?, &vision)?;
    assert_eq!(fitted.input.tokens, 2048);
    Ok(())
}

fn inkling() -> Vision {
    Vision {
        model_type: "inkling2_vision".into(),
        text_hidden_size: 2048,
        native_patch_size: 16,
        adapter_merge_size: 2,
        projection_hidden_dim: 2048,
        projector_bias: false,
        hidden_size: 1024,
        num_hidden_layers: 1,
        num_attention_heads: 16,
        mlp_ratio: 4.0,
        posemb_grid_size: 32,
        layer_norm_eps: 1e-6,
    }
}

#[test]
#[ignore = "allocates full 4K and 8K source images; run with --release"]
fn display_screenshots_decode_on_every_chat_processor() -> Result<()> {
    let qwen = qwen()?;
    let glm = glm()?;
    for (w, h) in [(3840, 2160), (7680, 4320), (8192, 4320)] {
        let uri = screenshot(w, h)?;
        let plans = [
            qwen.plan(&uri)?,
            glm.plan(&uri)?,
            ImageInput::plan(&uri, &inkling())?,
            ReasoningVision::Mistral5.plan(&uri)?,
            ReasoningVision::DeepSeek1214.plan(&uri)?,
        ];
        for (plan, max) in plans.into_iter().zip([16384, 512, 2048, 4096, 1024]) {
            let image = plan.prepare()?;
            assert!((1..=max).contains(&image.tokens));
            assert!(!image.patches.is_empty());
            eprintln!(
                "{w}x{h} grid {}x{}: {} tokens",
                image.patch_rows, image.patch_cols, image.tokens
            );
        }
    }
    Ok(())
}
