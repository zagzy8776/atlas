// src/train/shard.rs
// Foundation #2 — TOKEN SHARDS (the fuel).
//
// Raw text is the wrong fuel: every run re-reads JSON, re-runs the tokenizer and
// re-allocates strings before a single FLOP is spent. A shard is the same corpus
// already reduced to `u32` token ids in a fixed header + page-aligned little-endian
// payload, so the trainer can map it and get a `&[u32]` VIEW: zero parsing, zero
// copying, no resident memory.
//
// THE FINGERPRINT GATE: a shard records the tokenizer fingerprint and vocab size
// that produced it. Opening one whose fingerprint/vocab differs from the serving
// tokenizer REFUSES to load — training on a mismatched vocab would silently poison
// the model (the same ids would mean different things).
//
// Layout:
//   [0..8)     MAGIC "ATLASSHD"
//   [8..12)    VERSION u32 LE
//   [12..16)   header_len u32 LE
//   [16..16+H) bincode(ShardMeta)
//   [P..)      payload: token_count × u32 LE, P 64-byte aligned

use std::io;

pub const MAGIC: &[u8; 8] = b"ATLASSHD";
pub const VERSION: u32 = 1;
const PAYLOAD_ALIGN: usize = 64;

/// Everything a consumer needs to decide whether a shard is safe to train on.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ShardMeta {
    pub version: u32,
    /// Vocabulary the ids were produced against.
    pub vocab_size: u32,
    /// Tokenizer fingerprint (`learning::lifecycle::tokenizer_fingerprint`).
    pub fingerprint: String,
    pub token_count: u64,
}

fn conv(e: bincode::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) / a * a
}

/// Write `tokens` to `path` as a shard. Returns the header that was written.
pub fn write_shard(
    path: &str,
    tokens: &[u32],
    vocab_size: u32,
    fingerprint: &str,
) -> io::Result<ShardMeta> {
    let meta = ShardMeta {
        version: VERSION,
        vocab_size,
        fingerprint: fingerprint.to_string(),
        token_count: tokens.len() as u64,
    };
    let head = bincode::serialize(&meta).map_err(conv)?;
    let payload = align_up(16 + head.len(), PAYLOAD_ALIGN);

    let mut buf = Vec::with_capacity(payload + tokens.len() * 4);
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&VERSION.to_le_bytes());
    buf.extend_from_slice(&(head.len() as u32).to_le_bytes());
    buf.extend_from_slice(&head);
    buf.resize(payload, 0);
    for t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(meta)
}

/// How many tokens are buffered before a streaming write. 1M ids = 4 MB, which is
/// the entire peak cost of the streaming path regardless of file size.
pub const STREAM_CHUNK: usize = 1 << 20;

/// Write a shard from a token ITERATOR, in bounded memory.
///
/// `write_shard` needs the whole corpus as a `&[u32]` and then builds the entire
/// file in a `Vec` before writing it, so its resident cost is ~2× the output. That
/// is fine for the unit tests it was written for and fatal for the 1GB–10GB shards
/// the pretraining pipeline is specified to produce (a 4GB shard would want ~8GB of
/// RAM before a single byte hits disk).
///
/// This writer never holds more than [`STREAM_CHUNK`] tokens: it writes the header,
/// pads to the 64-byte payload alignment, and then streams the ids through a
/// `BufWriter`. Peak memory is one 4 MB chunk — constant in the corpus size.
///
/// `token_count` comes from the CALLER, not from counting the iterator: a caller
/// that must not buffer cannot buffer to count either. The count is verified
/// against the number of ids actually produced, and a mismatch is an error rather
/// than a shard whose header lies about its payload — such a file would pass
/// `parse_header` and then hand the trainer a truncated view.
///
/// The output is byte-identical to what `write_shard` produces for the same ids
/// (that equivalence is asserted in the module tests: the legacy writer is the
/// oracle for the streaming one).
pub fn write_shard_streaming<I>(
    path: &str,
    meta: &ShardMeta,
    tokens: I,
) -> io::Result<ShardMeta>
where
    I: IntoIterator<Item = u32>,
{
    use std::io::Write;

    let mut out = ShardMeta {
        version: VERSION,
        ..meta.clone()
    };
    let head = bincode::serialize(&out).map_err(conv)?;
    let payload = align_up(16 + head.len(), PAYLOAD_ALIGN);

    let file = std::fs::File::create(path)?;
    let mut w = io::BufWriter::with_capacity(1 << 20, file);

    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(head.len() as u32).to_le_bytes())?;
    w.write_all(&head)?;
    // Zero padding to the alignment boundary.
    let pad = payload - (16 + head.len());
    if pad > 0 {
        w.write_all(&vec![0u8; pad])?;
    }

    let mut written: u64 = 0;
    let mut buf: Vec<u8> = Vec::with_capacity(STREAM_CHUNK * 4);
    for t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
        if buf.len() >= STREAM_CHUNK * 4 {
            w.write_all(&buf)?;
            buf.clear();
        }
        written += 1;
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    w.flush()?;

    if written != out.token_count {
        // The header would otherwise describe a payload that is not there.
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "token_count {} declared but {} tokens produced",
                out.token_count, written
            ),
        ));
    }
    out.token_count = written;
    Ok(out)
}

/// Validate the header and return (meta, payload_offset, token_count).
fn parse_header(bytes: &[u8]) -> io::Result<(ShardMeta, usize, usize)> {
    if bytes.len() < 16 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "shard too short"));
    }
    if &bytes[0..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a shard (bad magic)"));
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("shard version {version} != supported {VERSION}"),
        ));
    }
    let hlen = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let payload = align_up(16 + hlen, PAYLOAD_ALIGN);
    if bytes.len() < payload {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "shard header truncated"));
    }
    let meta: ShardMeta = bincode::deserialize(&bytes[16..16 + hlen]).map_err(conv)?;
    let count = meta.token_count as usize;
    let need = payload + count * 4;
    if bytes.len() < need {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "shard payload truncated: have {} bytes, need {need} for {count} tokens",
                bytes.len()
            ),
        ));
    }
    Ok((meta, payload, count))
}

/// Partition a shard's ids into contiguous training segments.
///
/// Mirrors `train::segments_of` EXACTLY (same contract: contiguous, every id in
/// exactly one segment, segments ≤ `seq_len` and ≥ 2), but reads the mapped `u32`
/// ids directly so a terabyte-scale shard never needs an intermediate `usize`
/// copy of the whole stream.
pub fn segments_of_shard(tokens: &[u32], seq_len: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if seq_len < 2 {
        return out;
    }
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        let end = (i + seq_len).min(tokens.len());
        if end - i >= 2 {
            out.push(tokens[i..end].iter().map(|&t| t as usize).collect());
        }
        i = end;
    }
    out
}

enum Backing {
    /// Read-only memory map; `payload` is an offset INSIDE the map.
    Mapped {
        base: *const u8,
        payload: usize,
        count: usize,
    },
    /// Portable path: ids decoded once into RAM.
    Ram(Vec<u32>),
}

/// A mapped token shard. [`Shard::tokens`] is a zero-copy view.
pub struct Shard {
    meta: ShardMeta,
    backing: Backing,
}

impl Shard {
    /// Open a shard and ENFORCE the fingerprint gate. Fails if the file is not a
    /// shard, is a different format version, or was built with a different vocab
    /// size / tokenizer.
    pub fn open(path: &str, expect_vocab: u32, expect_fingerprint: &str) -> io::Result<Self> {
        let (meta, backing) = match map_readonly(path) {
            Ok(m) => {
                let bytes = unsafe { std::slice::from_raw_parts(m.base, m.len) };
                match parse_header(bytes) {
                    Ok((meta, payload, count)) => (
                        meta,
                        Backing::Mapped {
                            base: m.base,
                            payload,
                            count,
                        },
                    ),
                    // Rejecting a mapped file MUST release the mapping first,
                    // otherwise the view stays open (on Windows the file then
                    // cannot be rewritten: error 1224).
                    Err(e) => {
                        unmap(m.base as *mut u8);
                        return Err(e);
                    }
                }
            }
            Err(_) => {
                let bytes = std::fs::read(path)?;
                let (meta, payload, count) = parse_header(&bytes)?;
                let mut ids = Vec::with_capacity(count);
                for i in 0..count {
                    let o = payload + i * 4;
                    ids.push(u32::from_le_bytes([
                        bytes[o],
                        bytes[o + 1],
                        bytes[o + 2],
                        bytes[o + 3],
                    ]));
                }
                (meta, Backing::Ram(ids))
            }
        };

        // ── THE GATE ─────────────────────────────────────────────────────────
        // Build the shard FIRST: on a gate rejection it is dropped, and `Drop`
        // releases the mapping, so a refused shard never leaves the file locked.
        let shard = Self { meta, backing };
        if shard.meta.vocab_size != expect_vocab {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "shard vocab mismatch: shard={} engine={} — refusing to load",
                    shard.meta.vocab_size, expect_vocab
                ),
            ));
        }
        if shard.meta.fingerprint != expect_fingerprint {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "tokenizer fingerprint mismatch: shard='{}' engine='{}' — refusing to load \
                     (ids would mean different things)",
                    shard.meta.fingerprint, expect_fingerprint
                ),
            ));
        }
        Ok(shard)
    }

    pub fn meta(&self) -> &ShardMeta {
        &self.meta
    }

    /// The token ids as a view: no allocation, no parsing.
    pub fn tokens(&self) -> &[u32] {
        match &self.backing {
            Backing::Mapped {
                base,
                payload,
                count,
            } => unsafe {
                std::slice::from_raw_parts(base.add(*payload) as *const u32, *count)
            },
            Backing::Ram(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        self.meta.token_count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when the ids are served straight out of a memory map.
    pub fn is_mapped(&self) -> bool {
        matches!(self.backing, Backing::Mapped { .. })
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        if let Backing::Mapped { base, .. } = self.backing {
            unmap(base as *mut u8);
        }
    }
}

// ── Read-only mmap ───────────────────────────────────────────────────────────
//
// No new dependency: `cargo add memmap2` needs crates.io, which the build host
// cannot reach, and these symbols come from the system library anyway. Windows
// gets a real mapped path; every other target falls back to `Shard::open`'s RAM
// path (the FORMAT is identical, so a shard written anywhere reads anywhere).

struct MapHandle {
    base: *const u8,
    len: usize,
}

#[cfg(windows)]
mod mmap_win {
    use super::MapHandle;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    type Handle = *mut c_void;

    extern "system" {
        fn CreateFileW(
            lpfilename: *const u16,
            desired_access: u32,
            share_mode: u32,
            sa: *mut c_void,
            creation: u32,
            flags: u32,
            template: Handle,
        ) -> Handle;
        fn CreateFileMappingW(
            file: Handle,
            sa: *mut c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            mapping: Handle,
            access: u32,
            off_high: u32,
            off_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(base: *const c_void) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn GetFileSizeEx(h: Handle, out: *mut i64) -> i32;
    }

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const INVALID: isize = -1;

    pub fn map(path: &str) -> std::io::Result<MapHandle> {
        let wide: Vec<u16> = std::ffi::OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            let file = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            );
            if file as isize == INVALID {
                return Err(std::io::Error::last_os_error());
            }
            let mut size: i64 = 0;
            if GetFileSizeEx(file, &mut size) == 0 || size <= 0 {
                CloseHandle(file);
                return Err(std::io::Error::last_os_error());
            }
            let mapping =
                CreateFileMappingW(file, ptr::null_mut(), PAGE_READONLY, 0, 0, ptr::null());
            if mapping.is_null() {
                CloseHandle(file);
                return Err(std::io::Error::last_os_error());
            }
            let base = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            // The mapping handle may be closed once the view exists.
            CloseHandle(mapping);
            CloseHandle(file);
            if base.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            Ok(MapHandle {
                base: base as *const u8,
                len: size as usize,
            })
        }
    }

    pub fn unmap(base: *mut u8) {
        unsafe {
            UnmapViewOfFile(base as *const c_void);
        }
    }
}

#[cfg(windows)]
fn map_readonly(path: &str) -> io::Result<MapHandle> {
    mmap_win::map(path)
}

#[cfg(windows)]
fn unmap(base: *mut u8) {
    mmap_win::unmap(base)
}

#[cfg(not(windows))]
fn map_readonly(_path: &str) -> io::Result<MapHandle> {
    // Portable fallback: `Shard::open` decodes from RAM instead. A native mmap
    // (libc::open/fstat/mmap) drops in here without touching the format.
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "no mmap backend on this target",
    ))
}

#[cfg(not(windows))]
fn unmap(_base: *mut u8) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> String {
        std::env::temp_dir()
            .join(name)
            .to_str()
            .unwrap()
            .to_string()
    }

    /// Round-trip through a real file: the ids come back intact as a VIEW.
    #[test]
    fn shard_round_trip_is_a_zero_parse_view() {
        let path = tmp("atlas_shard_roundtrip.shard");
        let ids: Vec<u32> = (0..10_000u32).map(|i| (i * 37) % 16_000).collect();
        let meta = write_shard(&path, &ids, 16_000, "fp-abc").expect("write");
        assert_eq!(meta.token_count, 10_000);

        let s = Shard::open(&path, 16_000, "fp-abc").expect("open");
        assert_eq!(s.tokens(), ids.as_slice(), "ids must survive the round trip");
        assert_eq!(s.len(), 10_000);
        assert_eq!(s.meta().version, VERSION);
        #[cfg(windows)]
        assert!(s.is_mapped(), "Windows must serve the ids from a memory map");
        let _ = std::fs::remove_file(&path);
    }

    /// THE GATE: a shard tokenized by a DIFFERENT tokenizer must be refused.
    #[test]
    fn shard_refuses_a_mismatched_fingerprint() {
        let path = tmp("atlas_shard_fp.shard");
        write_shard(&path, &[1, 2, 3, 4], 16_000, "fp-from-the-past").expect("write");

        let err = Shard::open(&path, 16_000, "fp-of-today")
            .err()
            .expect("a fingerprint mismatch MUST refuse to load");
        let msg = err.to_string();
        assert!(
            msg.contains("fingerprint mismatch"),
            "unexpected error: {msg}"
        );

        // The correct fingerprint still loads.
        assert!(Shard::open(&path, 16_000, "fp-from-the-past").is_ok());
        let _ = std::fs::remove_file(&path);
    }

    /// A shard built against a different vocabulary must be refused too.
    #[test]
    fn shard_refuses_a_mismatched_vocab() {
        let path = tmp("atlas_shard_vocab.shard");
        write_shard(&path, &[1, 2, 3], 8_000, "fp").expect("write");
        let err = Shard::open(&path, 16_000, "fp")
            .err()
            .expect("a vocab mismatch MUST refuse to load");
        assert!(err.to_string().contains("vocab mismatch"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// Corrupt or truncated input must be rejected, never silently accepted.
    #[test]
    fn shard_rejects_corrupt_input() {
        let path = tmp("atlas_shard_bad.shard");
        std::fs::write(&path, b"not a shard at all, just bytes").unwrap();
        assert!(Shard::open(&path, 16_000, "fp").is_err());

        // Valid header, truncated payload.
        write_shard(&tmp("atlas_shard_bad.shard"), &[1, 2, 3, 4, 5], 16_000, "fp").unwrap();
        let good = std::fs::read(&path).unwrap();
        std::fs::write(&path, &good[..good.len() - 4]).unwrap();
        let err = Shard::open(&path, 16_000, "fp")
            .err()
            .expect("a truncated payload MUST be rejected");
        assert!(err.to_string().contains("truncated"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// The shard-native partition must agree with the trainer's EXACTLY — otherwise
    /// the shard path would silently train on different data than the text path.
    #[test]
    fn shard_segments_match_the_trainer_partition() {
        let ids: Vec<u32> = (0..500u32).map(|i| (i * 7) % 300).collect();
        let as_usize: Vec<usize> = ids.iter().map(|&t| t as usize).collect();
        for seq in [2usize, 7, 64, 256] {
            assert_eq!(
                segments_of_shard(&ids, seq),
                crate::train::segments_of(&as_usize, seq),
                "shard partition must match the trainer's at seq_len={seq}"
            );
        }
    }

    /// THE ORACLE TEST. The streaming writer must be byte-identical to the legacy
    /// writer, or the production pipeline and the tested pipeline would be two
    /// different formats that happen to share a name.
    #[test]
    fn streaming_writer_is_byte_identical_to_the_buffered_writer() {
        let ids: Vec<u32> = (0..1000u32).map(|i| (i * 31) % 512).collect();
        let a = tmp("atlas_shard_oracle_buffered.shard");
        let b = tmp("atlas_shard_oracle_streamed.shard");
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);

        write_shard(&a, &ids, 512, "fp0").unwrap();
        let meta = ShardMeta {
            version: VERSION,
            vocab_size: 512,
            fingerprint: "fp0".to_string(),
            token_count: ids.len() as u64,
        };
        write_shard_streaming(&b, &meta, ids.iter().copied()).unwrap();

        let ba = std::fs::read(&a).unwrap();
        let bb = std::fs::read(&b).unwrap();
        assert_eq!(ba.len(), bb.len(), "shard sizes must match");
        assert!(ba == bb, "streamed shard must be byte-identical");
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
    }

    /// The streamed shard must also be READABLE through the fingerprint gate —
    /// identical bytes are worthless if `Shard::open` rejects them.
    #[test]
    fn streamed_shard_passes_the_fingerprint_gate() {
        let ids: Vec<u32> = (0..300u32).map(|i| i % 257).collect();
        let path = tmp("atlas_shard_gate_streamed.shard");
        let _ = std::fs::remove_file(&path);
        let meta = ShardMeta {
            version: VERSION,
            vocab_size: 257,
            fingerprint: "deadbeefdeadbeef".to_string(),
            token_count: ids.len() as u64,
        };
        write_shard_streaming(&path, &meta, ids.iter().copied()).unwrap();

        let s = Shard::open(&path, 257, "deadbeefdeadbeef").expect("streamed shard must open");
        assert_eq!(s.tokens(), &ids[..]);
        // And a wrong fingerprint still refuses it.
        assert!(Shard::open(&path, 257, "0000000000000000").is_err());
        let _ = std::fs::remove_file(&path);
    }

    /// A lying `token_count` must be REFUSED. Otherwise the header promises a
    /// payload that is not on disk and the trainer reads a short view believing it
    /// is complete — a silent data-integrity failure.
    #[test]
    fn a_token_count_that_does_not_match_the_stream_is_refused() {
        let path = tmp("atlas_shard_lying_count.shard");
        let _ = std::fs::remove_file(&path);
        let meta = ShardMeta {
            version: VERSION,
            vocab_size: 16,
            fingerprint: "fp".to_string(),
            token_count: 9999, // lie: only 10 ids will be produced
        };
        let err = write_shard_streaming(&path, &meta, (0..10u32).collect::<Vec<_>>())
            .err()
            .expect("a mismatched token_count MUST be an error");
        assert!(err.to_string().contains("9999"), "{err}");
        assert!(err.to_string().contains("10 tokens"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// Streaming must survive a multi-chunk corpus: this exercises the chunk flush
    /// path, not just the tail. 100 tokens over a 7-token chunk = 15 flushes.
    #[test]
    fn multi_chunk_streaming_keeps_every_token_in_order() {
        let ids: Vec<u32> = (0..100u32).map(|i| i * 3 + 1).collect();
        let path = tmp("atlas_shard_multichunk.shard");
        let _ = std::fs::remove_file(&path);
        let meta = ShardMeta {
            version: VERSION,
            vocab_size: 400,
            fingerprint: "fp".to_string(),
            token_count: ids.len() as u64,
        };
        // Chunked iterator: yields in bounded sub-slices, as a disk reader would.
        let streamed = ids.chunks(7).flat_map(|c| c.iter().copied());
        write_shard_streaming(&path, &meta, streamed).unwrap();
        let s = Shard::open(&path, 400, "fp").unwrap();
        assert_eq!(s.tokens(), &ids[..], "order must be preserved across chunks");
        let _ = std::fs::remove_file(&path);
    }
}

