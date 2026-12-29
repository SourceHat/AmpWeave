pub mod ampweave;
pub mod chat;
pub mod deepseek;
mod engram_io;
pub mod exl3;
pub mod fitq;
pub mod flash_next;
pub mod gguf;
pub mod glm5;
pub mod hy4;
pub mod ltx;
pub mod mimo;
pub mod minimax_h3;
pub mod model;
pub mod qwen3vl;
pub mod qwen_hybrid;
pub mod qwen_image;
pub mod scheduler;
pub mod transport;
pub mod vision_cpu;
pub mod w4a8;
pub mod wan;

use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

pub fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn sha_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut chunk = vec![0; 1024 * 1024];
    let mut hash = Sha256::new();
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hash.update(&chunk[..read]);
    }
    Ok(hex::encode(hash.finalize()))
}

pub fn hash_ids(ids: &[u32]) -> String {
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    hex::encode(hash.finalize())
}
