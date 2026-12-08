use ampweave_core::gguf::Archive;
use anyhow::{Context, Result};
use std::path::Path;

#[test]
#[ignore = "requires the local Inkling GGUF files"]
fn installed_inkling_gguf_metadata_matches_the_reference_geometry() -> Result<()> {
    let files = std::env::var_os("AMPWEAVE_TEST_INKLING_GGUF").context("test GGUF paths")?;
    for path in std::env::split_paths(&files) {
        let archive = Archive::open(Path::new(&path))?;
        let config = archive.inkling_config()?;
        let t = config.text_config;
        assert_eq!(config.eos_token_id, 200_006);
        assert!(config.vision_config.is_none());
        assert_eq!(
            (t.model_max_length, t.num_hidden_layers, t.visits().count()),
            (1_048_576, 24, 48)
        );
        assert_eq!((t.experts().count, t.experts().top_k), (128, 8));
        assert_eq!(t.global_kv_bytes_per_token(), 17_408);
        assert_eq!(t.heads(0), (24, 8, 128));
        assert_eq!(t.heads(5), (24, 8, 128));
        assert!(t.is_local(0) && !t.is_local(5));
        let banks = archive.inkling_expert_banks(&t)?;
        assert_eq!(banks.len(), 24);
        let packed_bytes: u64 = banks
            .iter()
            .flatten()
            .map(|bank| bank.expert_bytes * 128)
            .sum();
        let declared_bytes: u64 = archive
            .tensors()
            .iter()
            .filter(|(name, _)| name.ends_with("_exps.weight"))
            .map(|(_, tensor)| tensor.bytes)
            .sum();
        assert_eq!(packed_bytes, declared_bytes);
    }
    Ok(())
}
