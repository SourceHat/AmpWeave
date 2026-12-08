use anyhow::Result;
use std::borrow::Cow;
use tokenizers::{Tokenizer, decoders::DecoderWrapper};

type ReferenceStream<'a> = tokenizers::tokenizer::DecodeStream<
    'a,
    tokenizers::models::ModelWrapper,
    tokenizers::normalizers::NormalizerWrapper,
    tokenizers::pre_tokenizers::PreTokenizerWrapper,
    tokenizers::processors::PostProcessorWrapper,
    DecoderWrapper,
>;

pub struct TextDecoder<'a>(Stream<'a>);

enum Stream<'a> {
    Bytes(&'a BytePieces, Utf8Tail),
    Reference(ReferenceStream<'a>),
}

impl<'a> TextDecoder<'a> {
    pub(super) fn new(tokenizer: &'a Tokenizer, pieces: Option<&'a BytePieces>) -> Self {
        Self(match pieces {
            Some(pieces) => Stream::Bytes(pieces, Utf8Tail::default()),
            None => Stream::Reference(tokenizer.decode_stream(false)),
        })
    }

    pub fn step(&mut self, id: u32) -> Result<Option<Cow<'a, str>>> {
        match &mut self.0 {
            Stream::Bytes(pieces, tail) => Ok(tail.push(pieces.get(id))),
            Stream::Reference(reference) => reference
                .step(id)
                .map(|piece| piece.map(Cow::Owned))
                .map_err(|_| anyhow::anyhow!("decode token failed")),
        }
    }

    pub fn finish(&mut self) -> Option<&'static str> {
        match &mut self.0 {
            Stream::Bytes(_, tail) => tail.finish(),
            Stream::Reference(_) => None,
        }
    }
}

pub(super) struct BytePieces {
    offsets: Vec<u32>,
    bytes: Vec<u8>,
}

impl BytePieces {
    pub(super) fn load(tokenizer: &Tokenizer) -> Option<Self> {
        if !matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let vocab = tokenizer.get_vocab(true);
        let len = (*vocab.values().max()? as usize).checked_add(1)?;
        if len > vocab.len().saturating_mul(2) {
            return None;
        }
        drop(vocab);
        let mut offsets = Vec::with_capacity(len.checked_add(1)?);
        let mut bytes = Vec::new();
        offsets.push(0);
        for id in 0..len {
            if let Some(token) = tokenizer.id_to_token(id as u32) {
                append_bytes(&mut bytes, &token);
            }
            offsets.push(u32::try_from(bytes.len()).ok()?);
        }
        Some(Self { offsets, bytes })
    }

    fn get(&self, id: u32) -> &[u8] {
        match self.offsets.get(id as usize..) {
            Some([start, end, ..]) => &self.bytes[*start as usize..*end as usize],
            _ => &[],
        }
    }
}

// The GPT-2 byte alphabet keeps printable glyphs and maps the remaining
// bytes to consecutive code points starting at U+0100.
const BYTE_ALPHABET: [u16; 324] = {
    let mut table = [u16::MAX; 324];
    let mut extra = 256;
    let mut byte = 0;
    while byte < 256 {
        let glyph = match byte {
            33..=126 | 161..=172 | 174..=255 => byte,
            _ => {
                let glyph = extra;
                extra += 1;
                glyph
            }
        };
        table[glyph] = byte as u16;
        byte += 1;
    }
    table
};

fn append_bytes(bytes: &mut Vec<u8>, token: &str) {
    let start = bytes.len();
    for glyph in token.chars() {
        match BYTE_ALPHABET.get(glyph as usize) {
            Some(&byte) if byte < 256 => bytes.push(byte as u8),
            _ => {
                // ByteLevel uses the entire original token if any glyph is unmapped.
                bytes.truncate(start);
                bytes.extend_from_slice(token.as_bytes());
                break;
            }
        }
    }
}

#[derive(Default)]
struct Utf8Tail {
    bytes: [u8; 3],
    len: usize,
}

impl Utf8Tail {
    fn push<'a>(&mut self, bytes: &'a [u8]) -> Option<Cow<'a, str>> {
        if bytes.is_empty() {
            return None;
        }
        if self.len == 0 {
            return self.complete(bytes);
        }
        let mut joined = Vec::with_capacity(self.len + bytes.len());
        joined.extend_from_slice(&self.bytes[..self.len]);
        joined.extend_from_slice(bytes);
        self.complete(&joined)
            .map(|text| Cow::Owned(text.into_owned()))
    }

    fn complete<'a>(&mut self, bytes: &'a [u8]) -> Option<Cow<'a, str>> {
        // Only the last three bytes can start a scalar that needs more input.
        // Lossy decoding can emit every byte before that, including literal U+FFFD.
        let look = bytes.len().saturating_sub(self.bytes.len());
        let end = bytes[look..]
            .iter()
            .rposition(|&byte| byte & 0xc0 != 0x80)
            .map(|i| look + i)
            .filter(|&i| {
                bytes[i] >= 0xc2
                    && std::str::from_utf8(&bytes[i..]).is_err_and(|err| err.error_len().is_none())
            })
            .unwrap_or(bytes.len());
        self.len = bytes.len() - end;
        self.bytes[..self.len].copy_from_slice(&bytes[end..]);
        (end != 0).then(|| String::from_utf8_lossy(&bytes[..end]))
    }

    fn finish(&mut self) -> Option<&'static str> {
        (std::mem::take(&mut self.len) != 0).then_some("\u{fffd}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, ensure};
    use serde_json::{Map, Value, json};
    use std::{hint::black_box, path::PathBuf, time::Instant};
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    #[test]
    fn streaming_matches_whole_bytelevel_decode() -> Result<()> {
        let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let vocab: Map<String, Value> = alphabet
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), json!(i)))
            .collect();
        let literal = vocab.len() as u32;
        let spec = json!({
            "decoder": ByteLevel::default(),
            "model": {"type":"WordLevel","vocab":vocab,"unk_token":"a"},
            "added_tokens": [{
                "id":literal,"content":"<|\u{0120}\u{fffd}|>","special":true,
                "normalized":false,"single_word":false,"lstrip":false,"rstrip":false
            }]
        });
        let tokenizer = Tokenizer::from_bytes(serde_json::to_vec(&spec)?)
            .map_err(|_| anyhow::anyhow!("load test tokenizer"))?;
        let pieces = BytePieces::load(&tokenizer).context("construct test byte vocabulary")?;
        let ids: Vec<u32> = (0..literal)
            .flat_map(|i| (0..literal).flat_map(move |j| [i, j]))
            .chain([literal, u32::MAX])
            .collect();
        let mut stream = TextDecoder::new(&tokenizer, Some(&pieces));
        let mut text = String::new();
        for &id in &ids {
            if let Some(piece) = stream.step(id)? {
                text.push_str(&piece);
            }
        }
        text.push_str(stream.finish().unwrap_or_default());
        let reference = tokenizer
            .decode(&ids, false)
            .map_err(|_| anyhow::anyhow!("decode test token sequence"))?;
        assert_eq!(text.len(), reference.len());
        assert!(text == reference);
        let mut stream = TextDecoder::new(&tokenizer, Some(&pieces));
        assert_eq!(
            stream.step(literal)?.as_deref(),
            Some("<|\u{0120}\u{fffd}|>")
        );
        Ok(())
    }

    #[test]
    fn emits_complete_utf8_before_a_partial_suffix() {
        let mut stream = Utf8Tail::default();
        assert_eq!(stream.push(b"hello \xf0\x9f").as_deref(), Some("hello "));
        assert!(stream.push(b"\x99").is_none());
        assert_eq!(
            stream.push(b"\x82\xef\xbf\xbd").as_deref(),
            Some("\u{1f642}\u{fffd}")
        );
        assert_eq!(stream.push(b"\xffx\xe2").as_deref(), Some("\u{fffd}x"));
        assert!(stream.push(b"").is_none());
        assert_eq!(stream.finish(), Some("\u{fffd}"));
        assert!(stream.finish().is_none());
    }

    #[test]
    #[ignore = "CPU benchmark against installed ByteLevel tokenizers"]
    fn byte_decoder_benchmark() -> Result<()> {
        let paths = std::env::var_os("AMPWEAVE_TEST_BYTE_TOKENIZERS").context(
            "set AMPWEAVE_TEST_BYTE_TOKENIZERS to a colon-separated list of directories",
        )?;
        let synthetic = (0..480)
            .map(|i| format!("Record {i}: value 42, Snow \u{96ea}, caf\u{00e9}, \u{1f642}. <tag>{{\"done\":true}}</tag>\n"))
            .collect::<String>();
        for dir in std::env::split_paths(&paths) {
            let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|_| anyhow::anyhow!("failed to load benchmark tokenizer"))?;
            let start = Instant::now();
            let pieces = BytePieces::load(&tokenizer).context("fixture does not use ByteLevel")?;
            let table_ms = start.elapsed().as_secs_f64() * 1e3;
            let encoded = tokenizer
                .encode_fast(synthetic.as_str(), false)
                .map_err(|_| anyhow::anyhow!("encode benchmark input"))?;
            let ids = encoded.get_ids();
            let expected = tokenizer
                .decode(ids, false)
                .map_err(|_| anyhow::anyhow!("decode benchmark input"))?;
            let sample = |candidate: bool| -> Result<f64> {
                let mut out = String::with_capacity(expected.len());
                let start = Instant::now();
                let mut decoder = TextDecoder::new(&tokenizer, candidate.then_some(&pieces));
                for &id in black_box(ids) {
                    if let Some(piece) = decoder.step(id)? {
                        out.push_str(&piece);
                    }
                }
                out.push_str(decoder.finish().unwrap_or_default());
                let ms = start.elapsed().as_secs_f64() * 1e3;
                ensure!(out == expected, "stream output differs from whole decode");
                Ok(ms)
            };
            sample(false)?;
            sample(true)?;
            let samples = (0..6)
                .map(|_| Ok([sample(false)?, sample(true)?, sample(false)?]))
                .collect::<Result<Vec<_>>>()?;
            println!(
                "{}",
                json!({
                    "model":dir.file_name().map(PathBuf::from),
                    "tokens":ids.len(), "bytes":expected.len(),
                    "vocabulary_table_bytes":pieces.bytes.capacity()
                        + pieces.offsets.capacity() * std::mem::size_of::<u32>(),
                    "vocabulary_build_ms":table_ms, "samples_ms":samples,
                })
            );
        }
        Ok(())
    }
}
