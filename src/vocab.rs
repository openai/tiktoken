use std::collections::BinaryHeap;
use std::mem::MaybeUninit;

use rustc_hash::FxHashMap as HashMap;

use crate::{DecodeKeyError, Rank};

pub(crate) const NO_RANK: Rank = Rank::MAX;
const CTRL_EMPTY: u8 = 0xFF;

// Maximum piece length handled by the zero-allocation stack-buffered BPE engine.
// Must be <= 127 so that the 7-bit part index fits in `(rank << 7) | idx` (with rank < 2^21).
const SMALL_BPE_LIMIT: usize = 64;

// ============ Low-level Unaligned Reads & Hashing ============

#[inline(always)]
unsafe fn read_u16_le(ptr: *const u8) -> u16 {
    u16::from_le(unsafe { (ptr as *const u16).read_unaligned() })
}

#[inline(always)]
unsafe fn read_u32_le(ptr: *const u8) -> u32 {
    u32::from_le(unsafe { (ptr as *const u32).read_unaligned() })
}

#[inline(always)]
unsafe fn read_u64_le(ptr: *const u8) -> u64 {
    u64::from_le(unsafe { (ptr as *const u64).read_unaligned() })
}

/// Packs a byte slice of length 3..=11 into `(w0: u64, w1: u32)` with zero-padding
/// and `len` encoded in the top 8 bits of `w1`.
///
/// Safety / preconditions: `3 <= key.len() <= 11`.
#[inline(always)]
fn pack_inline_3_to_11(key: &[u8]) -> (u64, u32) {
    let len = key.len();
    debug_assert!((3..=11).contains(&len));
    let ptr = key.as_ptr();
    unsafe {
        if len >= 4 && len <= 8 {
            // Single branch covering lengths 4..=8 via two overlapping 32-bit loads.
            let lo = read_u32_le(ptr) as u64;
            let hi = read_u32_le(ptr.add(len - 4)) as u64;
            let w0 = lo | (hi << ((len - 4) * 8));
            (w0, (len as u32) << 24)
        } else if len > 8 {
            // Lengths 9..=11: one 64-bit load + one shifted 32-bit tail load.
            let w0 = read_u64_le(ptr);
            let tail = read_u32_le(ptr.add(len - 4)) >> ((12 - len) * 8);
            (w0, tail | ((len as u32) << 24))
        } else {
            // Length 3: one 16-bit load + one byte load.
            let w0 = (read_u16_le(ptr) as u64) | ((*ptr.add(2) as u64) << 16);
            (w0, 3u32 << 24)
        }
    }
}

#[inline(always)]
fn hash_inline(w0: u64, w1: u32) -> u64 {
    const K1: u64 = 0xa076_1d64_78bd_642f;
    const K2: u64 = 0xe703_7ed1_a0b4_28db;
    let m = ((w0 ^ K1) as u128).wrapping_mul(((w1 as u64) ^ K2) as u128);
    (m as u64) ^ ((m >> 64) as u64)
}

#[inline(always)]
fn hash_long(key: &[u8]) -> u64 {
    const K1: u64 = 0xa076_1d64_78bd_642f;
    const K2: u64 = 0xe703_7ed1_a0b4_28db;
    const K3: u64 = 0x8ebc_6af0_9c88_c6e3;
    let len = key.len();
    debug_assert!(len >= 12);
    let mut ptr = key.as_ptr();
    let mut rem = len;
    let mut acc = (len as u64).wrapping_mul(K3);
    unsafe {
        while rem >= 8 {
            let w = read_u64_le(ptr);
            let m = ((w ^ acc) as u128).wrapping_mul(K1 as u128);
            acc = (m as u64) ^ ((m >> 64) as u64);
            ptr = ptr.add(8);
            rem -= 8;
        }
        if rem > 0 {
            let tail = read_u64_le(key.as_ptr().add(len - 8));
            let m = ((tail ^ acc) as u128).wrapping_mul(K2 as u128);
            acc = (m as u64) ^ ((m >> 64) as u64);
        }
    }
    acc
}

// ============ FlatEncoder: 128-Byte Cache-Line Bucket Table + LUT1 + LUT2 ============

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Slot16 {
    /// For len <= 11: inline bytes 0..8 (zero-padded).
    /// For len >= 12: first 8 bytes of key (quick prefix filter before arena compare).
    w0: u64,
    /// For len <= 11: low 24 bits = inline bytes 8..11 (zero-padded), high 8 bits = len (3..=11).
    /// For 12 <= len <= 254 (and arena offset < 2^24): low 24 bits = arena offset of key[8..], high 8 bits = len.
    /// For len >= 255 or arena offset >= 2^24: high 8 bits = 255, low 24 bits = index into `overflow`.
    w1: u32,
    rank: Rank,
}

impl Slot16 {
    const EMPTY: Self = Self {
        w0: 0,
        w1: 0,
        rank: NO_RANK,
    };
}

/// 128-byte aligned cache-line bucket holding 7 inline 16-byte slots + 16-byte tag header.
/// On Apple Silicon (128-byte cache lines), a single cache-line fetch brings in both tags
/// and all 7 candidate slots with zero heap pointer chasing.
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct CacheBucket7 {
    /// `tags[0..7]` hold 7-bit H2 tags (`0x00..=0x7F`) or `CTRL_EMPTY` (`0xFF`).
    /// `tags[7..16]` are sentinel `0xFE` (never matches any H2 tag or `CTRL_EMPTY`).
    tags: [u8; 16],
    slots: [Slot16; 7],
}

impl CacheBucket7 {
    const EMPTY: Self = {
        let mut tags = [0xFE; 16];
        let mut i = 0;
        while i < 7 {
            tags[i] = CTRL_EMPTY;
            i += 1;
        }
        Self {
            tags,
            slots: [Slot16::EMPTY; 7],
        }
    };
}

// ============ Packed 64-bit PairTable for Exact (Rank, Rank) -> Rank BPE Merges ============
//
// Format of each non-empty `u64` entry (when max_rank < 2^21 = 2,097,152):
//   bit 63     : 1 (VALID_BIT; empty slot == 0)
//   bits 42..63: merged_rank (21 bits)
//   bits 21..42: right_rank  (21 bits)
//   bits  0..21: left_rank   (21 bits)
//
// Correctness invariant: includes EVERY valid split `tok = tok[..s] || tok[s..]`
// where both halves exist in the vocab, for every vocab token of length >= 3.
// This preserves 100% exact tiktoken byte-concatenation merge semantics.

const PAIR_RANK_LIMIT: Rank = 1 << 21;
const VALID_BIT: u64 = 1u64 << 63;
const KEY_MASK_VALID: u64 = VALID_BIT | ((1u64 << 42) - 1);
const RANK_MASK21: u64 = (1u64 << 21) - 1;
const PAIR_PROBE_WIDTH: usize = 4;

#[inline(always)]
fn make_pair_key_valid(left: Rank, right: Rank) -> u64 {
    VALID_BIT | (left as u64) | ((right as u64) << 21)
}

#[inline(always)]
fn make_pair_entry_valid(left: Rank, right: Rank, merged: Rank) -> u64 {
    VALID_BIT | (left as u64) | ((right as u64) << 21) | ((merged as u64) << 42)
}

#[inline(always)]
fn hash_pair42(pair_valid: u64) -> u64 {
    let k = pair_valid & ((1u64 << 42) - 1);
    (k ^ (k >> 21)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[derive(Clone)]
struct PairTable64 {
    /// Length `cap + PAIR_PROBE_WIDTH` (first `PAIR_PROBE_WIDTH` elements mirrored at tail
    /// so 4-wide SIMD loads never wrap around).
    slots: Vec<u64>,
    mask: usize,
    shift: u32,
}

impl PairTable64 {
    fn build(entries: &[u64]) -> Self {
        // Target <= 55% load factor (power-of-two capacity -> actual ~41-44% on OpenAI vocabs,
        // meaning >98% of hits and misses resolve inside the initial 4-slot SIMD load!).
        let cap = ((entries.len() * 100) / 55 + 1).max(16).next_power_of_two();
        let mask = cap - 1;
        let shift = 64 - cap.trailing_zeros();
        let mut slots = vec![0u64; cap + PAIR_PROBE_WIDTH];

        for &e in entries {
            let key = e & KEY_MASK_VALID;
            let mut idx = (hash_pair42(key) >> shift) as usize;
            while slots[idx] != 0 {
                // Skip exact duplicates defensively (keys are unique for valid vocabs).
                if (slots[idx] & KEY_MASK_VALID) == key {
                    break;
                }
                idx = (idx + 1) & mask;
            }
            slots[idx] = e;
            if idx < PAIR_PROBE_WIDTH {
                slots[cap + idx] = e;
            }
        }

        Self { slots, mask, shift }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    #[cold]
    #[inline(never)]
    fn probe_overflow(&self, key: u64, start: usize) -> Rank {
        let mut idx = (start + PAIR_PROBE_WIDTH) & self.mask;
        let ptr = self.slots.as_ptr();
        loop {
            let e = unsafe { *ptr.add(idx) };
            if (e & KEY_MASK_VALID) == key {
                return ((e >> 42) & RANK_MASK21) as Rank;
            }
            if e == 0 {
                return NO_RANK;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    #[inline(always)]
    fn get(&self, left: Rank, right: Rank) -> Rank {
        use std::arch::aarch64::*;
        let key = make_pair_key_valid(left, right);
        let idx = (hash_pair42(key) >> self.shift) as usize;
        let p = unsafe { self.slots.as_ptr().add(idx) };
        unsafe {
            let vkey = vdupq_n_u64(key);
            let vmask = vdupq_n_u64(KEY_MASK_VALID);
            let a0 = vld1q_u64(p);
            let a1 = vld1q_u64(p.add(2));
            let m0 = vceqq_u64(vandq_u64(a0, vmask), vkey);
            let m1 = vceqq_u64(vandq_u64(a1, vmask), vkey);
            let hit = vorrq_u64(vandq_u64(a0, m0), vandq_u64(a1, m1));
            let z = vorrq_u64(vceqzq_u64(a0), vceqzq_u64(a1));
            let val = vgetq_lane_u64(hit, 0) | vgetq_lane_u64(hit, 1);
            let z_any = vgetq_lane_u64(z, 0) | vgetq_lane_u64(z, 1);
            // Single ~98%-predicted branch covering BOTH hits and misses without branch mispredict!
            if (val | z_any) != 0 {
                if val != 0 {
                    ((val >> 42) & RANK_MASK21) as Rank
                } else {
                    NO_RANK
                }
            } else {
                self.probe_overflow(key, idx)
            }
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    #[inline(always)]
    fn get(&self, left: Rank, right: Rank) -> Rank {
        let key = make_pair_key_valid(left, right);
        let mut idx = (hash_pair42(key) >> self.shift) as usize;
        let ptr = self.slots.as_ptr();
        loop {
            let e = unsafe { *ptr.add(idx) };
            if (e & KEY_MASK_VALID) == key {
                return ((e >> 42) & RANK_MASK21) as Rank;
            }
            if e == 0 {
                return NO_RANK;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Cache-friendly flat vocabulary encoder & BPE merge engine.
#[derive(Clone)]
pub(crate) struct FlatEncoder {
    /// 1-byte direct lookup table (1 KB, permanently L1-resident).
    lut1: [Rank; 256],
    /// 2-byte direct lookup table (256 KB, eliminates hashing on 2-byte direct hits and all BPE inits).
    lut2: Box<[Rank; 65536]>,
    /// Empty-slice rank (if a custom vocab ever inserts `b""`).
    empty_rank: Rank,
    /// Power-of-two array of 128-byte cache-line buckets storing all tokens with `len >= 3`.
    buckets: Vec<CacheBucket7>,
    bmask: usize,
    shift: u32,
    /// Contiguous byte arena storing `key[8..]` for tokens with `len >= 12`.
    arena: Vec<u8>,
    /// Overflow `(arena_offset, full_len)` table for tokens with `len >= 255` or `offset >= 2^24`.
    overflow: Vec<(u32, u32)>,
    max_token_len: usize,
    /// Exact `(left_rank, right_rank) -> merged_rank` table covering all valid byte splits
    /// of vocab tokens of length >= 3. Present whenever all 256 single bytes exist and
    /// `max_rank < 2^21`; otherwise BPE falls back seamlessly to byte-slice lookup.
    pair_table: Option<PairTable64>,
}

impl FlatEncoder {
    pub(crate) fn build(ranks: &HashMap<Vec<u8>, Rank>) -> Self {
        let mut lut1 = [NO_RANK; 256];
        let mut lut2: Box<[Rank; 65536]> =
            vec![NO_RANK; 65536].into_boxed_slice().try_into().unwrap();
        let mut empty_rank = NO_RANK;
        let mut table_count = 0usize;
        let mut arena_est = 0usize;
        let mut max_token_len = 0usize;
        let mut max_rank: Rank = 0;

        for (k, &r) in ranks {
            let l = k.len();
            if l > max_token_len {
                max_token_len = l;
            }
            if r > max_rank {
                max_rank = r;
            }
            match l {
                0 => empty_rank = r,
                1 => lut1[k[0] as usize] = r,
                2 => lut2[((k[0] as usize) << 8) | (k[1] as usize)] = r,
                _ => {
                    table_count += 1;
                    if l >= 12 {
                        arena_est += l - 8;
                    }
                }
            }
        }

        // Power-of-two bucket count targeting <= 72% nominal load (gives ~42% actual load on
        // r50k/cl100k/o200k so >99% of lookups resolve in a single 128-byte cache-line bucket).
        let needed_slots = (table_count * 100) / 72 + 7;
        let nbuckets = (needed_slots / 7 + 1).max(4).next_power_of_two();
        let bmask = nbuckets - 1;
        let shift = 64 - nbuckets.trailing_zeros();

        let mut buckets = vec![CacheBucket7::EMPTY; nbuckets];
        let mut arena = Vec::with_capacity(arena_est);
        let mut overflow = Vec::new();

        for (k, &r) in ranks {
            let l = k.len();
            if l <= 2 {
                continue;
            }
            let (h, slot) = if l <= 11 {
                let (w0, w1) = pack_inline_3_to_11(k);
                (hash_inline(w0, w1), Slot16 { w0, w1, rank: r })
            } else {
                let h = hash_long(k);
                let w0 = unsafe { read_u64_le(k.as_ptr()) };
                let off = arena.len();
                arena.extend_from_slice(&k[8..]);
                let w1 = if l < 255 && off < (1 << 24) {
                    ((l as u32) << 24) | (off as u32)
                } else {
                    let ov_idx = overflow.len() as u32;
                    overflow.push((off as u32, l as u32));
                    (255u32 << 24) | ov_idx
                };
                (h, Slot16 { w0, w1, rank: r })
            };
            let tag = (h & 0x7F) as u8;
            let mut b = ((h >> shift) as usize) & bmask;
            loop {
                let bkt = &mut buckets[b];
                if let Some(j) = (0..7).find(|&j| bkt.tags[j] == CTRL_EMPTY) {
                    bkt.tags[j] = tag;
                    bkt.slots[j] = slot;
                    break;
                }
                b = (b + 1) & bmask;
            }
        }

        let mut enc = Self {
            lut1,
            lut2,
            empty_rank,
            buckets,
            bmask,
            shift,
            arena,
            overflow,
            max_token_len,
            pair_table: None,
        };

        let all_single_bytes = enc.lut1.iter().all(|&r| r != NO_RANK);
        if all_single_bytes && max_rank < PAIR_RANK_LIMIT && ranks.len() >= 256 {
            let entries = enc.collect_all_valid_pairs(ranks);
            enc.pair_table = Some(PairTable64::build(&entries));
        }

        enc
    }

    fn collect_all_valid_pairs(&self, ranks: &HashMap<Vec<u8>, Rank>) -> Vec<u64> {
        let mut out = Vec::with_capacity(ranks.len() * 5 / 2);
        for (tok, &r) in ranks {
            let n = tok.len();
            if n < 3 {
                continue;
            }
            // split == 1: left half is 1 byte (guaranteed in lut1)
            let rr1 = self.get_raw(&tok[1..]);
            if rr1 != NO_RANK {
                let rl1 = self.get_1(tok[0]);
                out.push(make_pair_entry_valid(rl1, rr1, r));
            }
            // split == n - 1: right half is 1 byte (guaranteed in lut1)
            let rln = self.get_raw(&tok[..n - 1]);
            if rln != NO_RANK {
                let rrn = self.get_1(tok[n - 1]);
                out.push(make_pair_entry_valid(rln, rrn, r));
            }
            // Interior splits: check the longer half first for faster miss rejection.
            for split in 2..n - 1 {
                if split >= n - split {
                    let rl = self.get_raw(&tok[..split]);
                    if rl != NO_RANK {
                        let rr = self.get_raw(&tok[split..]);
                        if rr != NO_RANK {
                            out.push(make_pair_entry_valid(rl, rr, r));
                        }
                    }
                } else {
                    let rr = self.get_raw(&tok[split..]);
                    if rr != NO_RANK {
                        let rl = self.get_raw(&tok[..split]);
                        if rl != NO_RANK {
                            out.push(make_pair_entry_valid(rl, rr, r));
                        }
                    }
                }
            }
        }
        out
    }

    #[inline(always)]
    fn get_1(&self, b: u8) -> Rank {
        unsafe { *self.lut1.get_unchecked(b as usize) }
    }

    #[inline(always)]
    fn get_2(&self, b0: u8, b1: u8) -> Rank {
        unsafe { *self.lut2.get_unchecked(((b0 as usize) << 8) | (b1 as usize)) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
    #[inline(always)]
    fn probe_inline(&self, w0: u64, w1: u32) -> Rank {
        use std::arch::aarch64::*;
        let h = hash_inline(w0, w1);
        let tag = (h & 0x7F) as u8;
        let mut b = ((h >> self.shift) as usize) & self.bmask;
        let vtag = unsafe { vdupq_n_u8(tag) };
        loop {
            let bkt = unsafe { self.buckets.get_unchecked(b) };
            let group = unsafe { vld1q_u8(bkt.tags.as_ptr()) };
            let eq = unsafe { vceqq_u8(group, vtag) };
            let nibbles = unsafe {
                vget_lane_u64(
                    vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq))),
                    0,
                )
            };
            if nibbles != 0 {
                let mut m = nibbles & 0x0111_1111;
                while m != 0 {
                    let j = (m.trailing_zeros() >> 2) as usize;
                    let slot = unsafe { *bkt.slots.get_unchecked(j) };
                    if slot.w0 == w0 && slot.w1 == w1 {
                        return slot.rank;
                    }
                    m &= m - 1;
                }
            }
            if unsafe { vmaxvq_u8(group) } == CTRL_EMPTY {
                return NO_RANK;
            }
            b = (b + 1) & self.bmask;
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
    #[inline(always)]
    fn probe_inline(&self, w0: u64, w1: u32) -> Rank {
        let h = hash_inline(w0, w1);
        let tag = (h & 0x7F) as u8;
        let mut b = ((h >> self.shift) as usize) & self.bmask;
        loop {
            let bkt = unsafe { self.buckets.get_unchecked(b) };
            let mut has_empty = false;
            for j in 0..7 {
                let t = bkt.tags[j];
                if t == tag {
                    let slot = bkt.slots[j];
                    if slot.w0 == w0 && slot.w1 == w1 {
                        return slot.rank;
                    }
                } else if t == CTRL_EMPTY {
                    has_empty = true;
                }
            }
            if has_empty {
                return NO_RANK;
            }
            b = (b + 1) & self.bmask;
        }
    }

    #[inline(never)]
    fn probe_long(&self, key: &[u8]) -> Rank {
        let len = key.len();
        if len > self.max_token_len {
            return NO_RANK;
        }
        let h = hash_long(key);
        let w0 = unsafe { read_u64_le(key.as_ptr()) };
        let tail = &key[8..];
        let tag = (h & 0x7F) as u8;
        let mut b = ((h >> self.shift) as usize) & self.bmask;
        loop {
            let bkt = unsafe { self.buckets.get_unchecked(b) };
            let mut has_empty = false;
            for j in 0..7 {
                let t = bkt.tags[j];
                if t == tag {
                    let slot = bkt.slots[j];
                    if slot.w0 == w0 {
                        let slen = (slot.w1 >> 24) as usize;
                        if slen < 255 {
                            if slen == len {
                                let off = (slot.w1 & 0x00FF_FFFF) as usize;
                                if &self.arena[off..off + tail.len()] == tail {
                                    return slot.rank;
                                }
                            }
                        } else {
                            let (off, full_len) =
                                self.overflow[(slot.w1 & 0x00FF_FFFF) as usize];
                            if full_len as usize == len {
                                let off = off as usize;
                                if &self.arena[off..off + tail.len()] == tail {
                                    return slot.rank;
                                }
                            }
                        }
                    }
                } else if t == CTRL_EMPTY {
                    has_empty = true;
                }
            }
            if has_empty {
                return NO_RANK;
            }
            b = (b + 1) & self.bmask;
        }
    }

    #[inline(always)]
    fn get_ge3(&self, key: &[u8]) -> Rank {
        if key.len() <= 11 {
            let (w0, w1) = pack_inline_3_to_11(key);
            self.probe_inline(w0, w1)
        } else {
            self.probe_long(key)
        }
    }

    #[inline(always)]
    fn get_raw(&self, key: &[u8]) -> Rank {
        match key.len() {
            1 => self.get_1(unsafe { *key.get_unchecked(0) }),
            2 => self.get_2(
                unsafe { *key.get_unchecked(0) },
                unsafe { *key.get_unchecked(1) },
            ),
            3..=11 => {
                let (w0, w1) = pack_inline_3_to_11(key);
                self.probe_inline(w0, w1)
            }
            0 => self.empty_rank,
            _ => self.probe_long(key),
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, key: &[u8]) -> Option<Rank> {
        let r = self.get_raw(key);
        if r != NO_RANK { Some(r) } else { None }
    }

    // ============ BPE Merge Engine ============

    /// Encodes a piece directly into `out`, checking for a single-token direct hit first.
    /// Zero heap allocations on all pieces with `len <= SMALL_BPE_LIMIT` (64 bytes).
    #[inline(always)]
    pub(crate) fn encode_piece_into(&self, piece: &[u8], out: &mut Vec<Rank>) {
        let r = self.get_raw(piece);
        if r != NO_RANK {
            out.push(r);
        } else {
            self.encode_piece_missed_into(piece, out);
        }
    }

    /// Runs full BPE from 1-byte pieces WITHOUT taking a direct whole-piece shortcut.
    /// Matches upstream `byte_pair_encode(piece, &self.encoder)` semantics identically even on
    /// pathological custom vocabs where a token might not be reachable by merges.
    pub(crate) fn byte_pair_encode_raw_into(&self, piece: &[u8], out: &mut Vec<Rank>) {
        let n = piece.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            let r = self.get_1(piece[0]);
            assert!(r != NO_RANK, "missing single-byte token: {:?}", piece);
            out.push(r);
            return;
        }
        if let Some(ref pt) = self.pair_table {
            if n <= SMALL_BPE_LIMIT {
                self.bpe_small_pair_into::<false>(pt, piece, out);
            } else {
                self.bpe_large_pair_into(pt, piece, out);
            }
        } else if n < 100 {
            self.bpe_small_slice_into::<false>(piece, out);
        } else {
            self.bpe_large_slice_into(piece, out);
        }
    }

    #[inline(always)]
    fn encode_piece_missed_into(&self, piece: &[u8], out: &mut Vec<Rank>) {
        let n = piece.len();
        if n <= 1 {
            if n == 1 {
                panic!("missing single-byte token: {:?}", piece);
            }
            return;
        }

        // Fast paths when `piece` is already known to miss whole-piece vocab lookup.
        if let Some(ref pt) = self.pair_table {
            if n == 2 {
                out.push(self.get_1(unsafe { *piece.get_unchecked(0) }));
                out.push(self.get_1(unsafe { *piece.get_unchecked(1) }));
                return;
            }
            if n == 3 {
                let b0 = unsafe { *piece.get_unchecked(0) };
                let b1 = unsafe { *piece.get_unchecked(1) };
                let b2 = unsafe { *piece.get_unchecked(2) };
                let r0 = self.get_2(b0, b1);
                let r1 = self.get_2(b1, b2);
                if r0 == NO_RANK && r1 == NO_RANK {
                    out.push(self.get_1(b0));
                    out.push(self.get_1(b1));
                    out.push(self.get_1(b2));
                } else if r0 <= r1 {
                    out.push(r0);
                    out.push(self.get_1(b2));
                } else {
                    out.push(self.get_1(b0));
                    out.push(r1);
                }
                return;
            }
            if n == 4 {
                let b0 = unsafe { *piece.get_unchecked(0) };
                let b1 = unsafe { *piece.get_unchecked(1) };
                let b2 = unsafe { *piece.get_unchecked(2) };
                let b3 = unsafe { *piece.get_unchecked(3) };
                let r0 = self.get_2(b0, b1);
                let r1 = self.get_2(b1, b2);
                let r2 = self.get_2(b2, b3);
                let mut min_r = r0;
                let mut idx = 0usize;
                if r1 < min_r {
                    min_r = r1;
                    idx = 1;
                }
                if r2 < min_r {
                    min_r = r2;
                    idx = 2;
                }
                if min_r == NO_RANK {
                    out.push(self.get_1(b0));
                    out.push(self.get_1(b1));
                    out.push(self.get_1(b2));
                    out.push(self.get_1(b3));
                    return;
                }
                match idx {
                    0 => {
                        let c2 = self.get_1(b2);
                        let r03 = pt.get(r0, c2);
                        if r03 == NO_RANK && r2 == NO_RANK {
                            out.push(r0);
                            out.push(c2);
                            out.push(self.get_1(b3));
                        } else if r03 <= r2 {
                            out.push(r03);
                            out.push(self.get_1(b3));
                        } else {
                            out.push(r0);
                            out.push(r2);
                        }
                    }
                    1 => {
                        let c0 = self.get_1(b0);
                        let c3 = self.get_1(b3);
                        let r03 = pt.get(c0, r1);
                        let r14 = pt.get(r1, c3);
                        if r03 == NO_RANK && r14 == NO_RANK {
                            out.push(c0);
                            out.push(r1);
                            out.push(c3);
                        } else if r03 <= r14 {
                            out.push(r03);
                            out.push(c3);
                        } else {
                            out.push(c0);
                            out.push(r14);
                        }
                    }
                    _ => {
                        let c1 = self.get_1(b1);
                        let r14 = pt.get(c1, r2);
                        if r0 == NO_RANK && r14 == NO_RANK {
                            out.push(self.get_1(b0));
                            out.push(c1);
                            out.push(r2);
                        } else if r0 <= r14 {
                            out.push(r0);
                            out.push(r2);
                        } else {
                            out.push(self.get_1(b0));
                            out.push(r14);
                        }
                    }
                }
                return;
            }
            if n <= SMALL_BPE_LIMIT {
                self.bpe_small_pair_into::<true>(pt, piece, out);
            } else {
                self.bpe_large_pair_into(pt, piece, out);
            }
        } else if n < 100 {
            self.bpe_small_slice_into::<true>(piece, out);
        } else {
            self.bpe_large_slice_into(piece, out);
        }
    }

    /// Zero-allocation stack-buffered linked-list BPE using `PairTable64` and packed
    /// `(rank << 7) | idx` minimum scanning (auto-vectorized / explicit NEON `vminvq_u32`).
    #[inline(always)]
    fn bpe_small_pair_into<const KNOWN_MISS: bool>(
        &self,
        pt: &PairTable64,
        piece: &[u8],
        out: &mut Vec<Rank>,
    ) {
        let n = piece.len();
        debug_assert!((2..=SMALL_BPE_LIMIT).contains(&n));

        let mut pair_packed = MaybeUninit::<[u32; SMALL_BPE_LIMIT + 4]>::uninit();
        let pp = pair_packed.as_mut_ptr() as *mut u32;
        let m = n - 1;
        let padded_m = (m + 3) & !3;

        let mut min_packed = u32::MAX;
        unsafe {
            for i in 0..m {
                let r = self.get_2(*piece.get_unchecked(i), *piece.get_unchecked(i + 1));
                let pk = if r != NO_RANK {
                    (r << 7) | (i as u32)
                } else {
                    u32::MAX
                };
                *pp.add(i) = pk;
                if pk < min_packed {
                    min_packed = pk;
                }
            }
            if min_packed == u32::MAX {
                for &b in piece {
                    out.push(self.get_1(b));
                }
                return;
            }
            for i in m..padded_m {
                *pp.add(i) = u32::MAX;
            }

            let mut prev_u = MaybeUninit::<[u8; SMALL_BPE_LIMIT]>::uninit();
            let mut next_u = MaybeUninit::<[u8; SMALL_BPE_LIMIT]>::uninit();
            let mut cur_u = MaybeUninit::<[Rank; SMALL_BPE_LIMIT]>::uninit();
            let prev = prev_u.as_mut_ptr() as *mut u8;
            let next = next_u.as_mut_ptr() as *mut u8;
            let cur = cur_u.as_mut_ptr() as *mut Rank;

            for i in 0..n {
                *prev.add(i) = i.wrapping_sub(1) as u8; // 0 -> 255 sentinel
                *next.add(i) = (i + 1) as u8;
                *cur.add(i) = self.get_1(*piece.get_unchecked(i));
            }
            let mut count = n;

            while min_packed != u32::MAX {
                let i = (min_packed & 0x7F) as usize;
                let merged = min_packed >> 7;
                let r = *next.add(i) as usize;
                let nr = *next.add(r) as usize;
                *cur.add(i) = merged;
                *next.add(i) = nr as u8;
                *pp.add(r) = u32::MAX;
                count -= 1;

                if KNOWN_MISS && count == 2 {
                    // The concatenation of the final 2 parts is `piece[0..n]`, already known to miss.
                    break;
                }
                if !KNOWN_MISS && count == 1 {
                    break;
                }

                if nr < n {
                    *prev.add(nr) = i as u8;
                    let pr = pt.get(merged, *cur.add(nr));
                    *pp.add(i) = if pr != NO_RANK {
                        (pr << 7) | (i as u32)
                    } else {
                        u32::MAX
                    };
                } else {
                    *pp.add(i) = u32::MAX;
                }

                let p = *prev.add(i);
                if p != 255 {
                    let pu = p as usize;
                    let pr = pt.get(*cur.add(pu), merged);
                    *pp.add(pu) = if pr != NO_RANK {
                        (pr << 7) | (pu as u32)
                    } else {
                        u32::MAX
                    };
                }

                min_packed = find_min_packed_u32(pp, padded_m);
            }

            let mut idx = 0usize;
            while idx < n {
                out.push(*cur.add(idx));
                idx = *next.add(idx) as usize;
            }
        }
    }

    #[inline(never)]
    fn bpe_large_pair_into(&self, pt: &PairTable64, piece: &[u8], out: &mut Vec<Rank>) {
        let n = piece.len();
        assert!(n < u32::MAX as usize, "piece too large for BPE");

        struct LState {
            prev: u32,
            next: u32,
            cur_rank: Rank,
            next_rank: Rank,
        }

        let mut state: Vec<LState> = Vec::with_capacity(n);
        let mut heap: BinaryHeap<u64> = BinaryHeap::with_capacity(n);
        for i in 0..n {
            let next_rank = if i + 1 < n {
                let r = self.get_2(piece[i], piece[i + 1]);
                if r != NO_RANK {
                    heap.push(!(((r as u64) << 32) | (i as u64)));
                }
                r
            } else {
                NO_RANK
            };
            state.push(LState {
                prev: if i == 0 { u32::MAX } else { (i - 1) as u32 },
                next: (i + 1) as u32,
                cur_rank: self.get_1(piece[i]),
                next_rank,
            });
        }

        while let Some(packed) = heap.pop() {
            let key = !packed;
            let rank = (key >> 32) as Rank;
            let left = (key as u32) as usize;
            if rank != state[left].next_rank {
                continue;
            }
            let right = state[left].next as usize;
            let next_right = state[right].next as usize;

            state[left].cur_rank = rank;
            state[left].next = next_right as u32;
            state[right].next_rank = NO_RANK;

            if next_right < n {
                state[next_right].prev = left as u32;
                let nr = pt.get(rank, state[next_right].cur_rank);
                state[left].next_rank = nr;
                if nr != NO_RANK {
                    heap.push(!(((nr as u64) << 32) | (left as u64)));
                }
            } else {
                state[left].next_rank = NO_RANK;
            }

            let prev = state[left].prev;
            if prev != u32::MAX {
                let p = prev as usize;
                let pr = pt.get(state[p].cur_rank, rank);
                state[p].next_rank = pr;
                if pr != NO_RANK {
                    heap.push(!(((pr as u64) << 32) | (p as u64)));
                }
            }
        }

        let mut i = 0usize;
        while i < n {
            out.push(state[i].cur_rank);
            i = state[i].next as usize;
        }
    }

    /// Fallback byte-slice stack-buffered BPE for custom vocabs without `PairTable64`
    /// (e.g., missing some 1-byte tokens or `max_rank >= 2^21`).
    fn bpe_small_slice_into<const KNOWN_MISS: bool>(&self, piece: &[u8], out: &mut Vec<Rank>) {
        let n = piece.len();
        debug_assert!((2..100).contains(&n));

        let mut starts = [0u8; 101];
        let mut cur_ranks = [NO_RANK; 100];
        let mut pair_ranks = [NO_RANK; 100];

        let mut min_rank = NO_RANK;
        let mut min_idx = 0usize;
        for i in 0..n - 1 {
            let r = self.get_2(piece[i], piece[i + 1]);
            pair_ranks[i] = r;
            if r < min_rank {
                min_rank = r;
                min_idx = i;
            }
        }
        for i in 0..n {
            starts[i] = i as u8;
            cur_ranks[i] = self.get_1(piece[i]);
        }
        starts[n] = n as u8;
        let mut count = n;

        while min_rank != NO_RANK {
            let i = min_idx;
            cur_ranks[i] = min_rank;
            starts.copy_within(i + 2..count + 1, i + 1);
            cur_ranks.copy_within(i + 2..count, i + 1);
            pair_ranks.copy_within(i + 2..count, i + 1);
            count -= 1;

            if KNOWN_MISS && count == 2 {
                break;
            }
            if count == 1 {
                break;
            }

            if i > 0 {
                pair_ranks[i - 1] =
                    self.get_ge3(&piece[starts[i - 1] as usize..starts[i + 1] as usize]);
            }
            if i + 1 < count {
                pair_ranks[i] =
                    self.get_ge3(&piece[starts[i] as usize..starts[i + 2] as usize]);
            }

            min_rank = NO_RANK;
            min_idx = 0;
            for (j, &r) in pair_ranks[..count - 1].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = j;
                }
            }
        }

        for j in 0..count {
            let r = cur_ranks[j];
            assert!(
                r != NO_RANK,
                "missing token for piece slice {:?}",
                &piece[starts[j] as usize..starts[j + 1] as usize]
            );
            out.push(r);
        }
    }

    #[inline(never)]
    fn bpe_large_slice_into(&self, piece: &[u8], out: &mut Vec<Rank>) {
        let n = piece.len();
        assert!(n < u32::MAX as usize, "piece too large for BPE");

        struct SState {
            prev: u32,
            end: u32,
            next_end: u32,
            next_rank: Rank,
            cur_rank: Rank,
        }

        let mut state: Vec<SState> = Vec::with_capacity(n);
        state.push(SState {
            prev: u32::MAX,
            end: 1,
            next_end: 2,
            next_rank: NO_RANK,
            cur_rank: NO_RANK,
        });
        let mut heap: BinaryHeap<u64> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            let rank = self.get_2(piece[i], piece[i + 1]);
            if rank != NO_RANK {
                heap.push(!(((rank as u64) << 32) | (i as u64)));
                state[i].next_rank = rank;
            }
            state.push(SState {
                prev: i as u32,
                end: (i + 2) as u32,
                next_end: (i + 3) as u32,
                next_rank: NO_RANK,
                cur_rank: NO_RANK,
            });
        }

        let potential_merge = |state: &mut Vec<SState>,
                               heap: &mut BinaryHeap<u64>,
                               start: usize,
                               next_end_item: usize| {
            state[start].next_end = next_end_item as u32;
            state[start].next_rank = NO_RANK;
            if next_end_item <= n {
                let rank = self.get_ge3(&piece[start..next_end_item]);
                if rank != NO_RANK {
                    heap.push(!(((rank as u64) << 32) | (start as u64)));
                    state[start].next_rank = rank;
                }
            }
        };

        while let Some(packed) = heap.pop() {
            let key = !packed;
            let rank = (key >> 32) as Rank;
            let left_start = (key as u32) as usize;
            if rank != state[left_start].next_rank {
                continue;
            }
            let right_start = state[left_start].end as usize;
            let right_end = state[left_start].next_end as usize;
            let right_next_end = state[right_start].next_end as usize;

            state[left_start].cur_rank = rank;
            state[left_start].end = right_end as u32;
            potential_merge(&mut state, &mut heap, left_start, right_next_end);
            if right_end < n {
                state[right_end].prev = left_start as u32;
            }
            if left_start > 0 {
                let prev_start = state[left_start].prev as usize;
                potential_merge(&mut state, &mut heap, prev_start, right_end);
            }
            state[right_start].next_rank = NO_RANK;
        }

        let mut i = 0usize;
        while i < n {
            let s = &state[i];
            if s.cur_rank != NO_RANK {
                out.push(s.cur_rank);
            } else {
                let r = self.get_1(piece[i]);
                assert!(
                    r != NO_RANK,
                    "missing token for piece slice {:?}",
                    &piece[i..s.end as usize]
                );
                out.push(r);
            }
            i = s.end as usize;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
#[inline(always)]
unsafe fn find_min_packed_u32(ptr: *const u32, padded_m: usize) -> u32 {
    use std::arch::aarch64::*;
    unsafe {
        if padded_m == 4 {
            return vminvq_u32(vld1q_u32(ptr));
        }
        if padded_m == 8 {
            return vminvq_u32(vminq_u32(vld1q_u32(ptr), vld1q_u32(ptr.add(4))));
        }
        if padded_m == 12 {
            let v01 = vminq_u32(vld1q_u32(ptr), vld1q_u32(ptr.add(4)));
            return vminvq_u32(vminq_u32(v01, vld1q_u32(ptr.add(8))));
        }
        if padded_m == 16 {
            let v01 = vminq_u32(vld1q_u32(ptr), vld1q_u32(ptr.add(4)));
            let v23 = vminq_u32(vld1q_u32(ptr.add(8)), vld1q_u32(ptr.add(12)));
            return vminvq_u32(vminq_u32(v01, v23));
        }
        let mut v0 = vld1q_u32(ptr);
        let mut v1 = vld1q_u32(ptr.add(4));
        let mut off = 8;
        while off + 4 < padded_m {
            v0 = vminq_u32(v0, vld1q_u32(ptr.add(off)));
            v1 = vminq_u32(v1, vld1q_u32(ptr.add(off + 4)));
            off += 8;
        }
        if off < padded_m {
            v0 = vminq_u32(v0, vld1q_u32(ptr.add(off)));
        }
        vminvq_u32(vminq_u32(v0, v1))
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
#[inline(always)]
unsafe fn find_min_packed_u32(ptr: *const u32, padded_m: usize) -> u32 {
    let mut min_v = u32::MAX;
    let mut i = 0;
    while i < padded_m {
        let v = unsafe { *ptr.add(i) };
        if v < min_v {
            min_v = v;
        }
        i += 1;
    }
    min_v
}

// ============ FlatDecoder: Direct-Indexed Contiguous Arena + Fast 8-Byte Copy ============

const DEC_ABSENT: u32 = u32::MAX;
const DEC_IS_SPECIAL: u32 = 0x8000_0000;
const DEC_LEN_MASK: u32 = 0x7FFF_FFFF;

#[derive(Clone)]
pub(crate) struct FlatDecoder {
    /// Contiguous byte buffer holding all regular and special token bytes, plus 8 zero-pad
    /// bytes at the end so 8-byte unaligned loads never read out of bounds.
    arena: Vec<u8>,
    /// Direct-indexed `(arena_offset, len_and_flags)` for dense token ranks `0..entries.len()`.
    /// `len_and_flags == DEC_ABSENT` indicates an invalid token; bit 31 marks special tokens.
    entries: Vec<(u32, u32)>,
    /// Fallback map for sparse custom token ranks beyond the dense array cap (empty on all OpenAI vocabs).
    sparse: HashMap<Rank, (u32, u32)>,
    max_token_len: usize,
}

impl FlatDecoder {
    /// Builds `FlatDecoder` from regular `encoder` and `special_tokens_encoder`, returning
    /// `(FlatDecoder, unique_regular_rank_count)` so `CoreBPE::new_internal` can enforce the
    /// exact duplicate-rank assertion without building a separate `FxHashMap<Rank, Vec<u8>>`.
    pub(crate) fn build(
        encoder: &HashMap<Vec<u8>, Rank>,
        special_tokens_encoder: &HashMap<String, Rank>,
    ) -> (Self, usize) {
        let total_tokens = encoder.len() + special_tokens_encoder.len();
        let dense_limit = (total_tokens.saturating_mul(2) + 1024).min(16_000_000) as Rank;

        let mut dense_max: usize = 0;
        let mut has_dense = false;
        let mut total_bytes: usize = 0;
        let mut max_token_len: usize = 0;

        for (k, &r) in encoder {
            total_bytes += k.len();
            if k.len() > max_token_len {
                max_token_len = k.len();
            }
            if r < dense_limit {
                has_dense = true;
                if (r as usize) > dense_max {
                    dense_max = r as usize;
                }
            }
        }
        for (k, &r) in special_tokens_encoder {
            total_bytes += k.len();
            if k.len() > max_token_len {
                max_token_len = k.len();
            }
            if r < dense_limit {
                has_dense = true;
                if (r as usize) > dense_max {
                    dense_max = r as usize;
                }
            }
        }

        assert!(
            total_bytes <= u32::MAX as usize,
            "total vocab bytes exceed u32 arena limit"
        );
        assert!(
            max_token_len < DEC_LEN_MASK as usize,
            "single token exceeds max length"
        );

        let entries_len = if has_dense { dense_max + 1 } else { 0 };
        let mut arena = Vec::with_capacity(total_bytes + 8);
        let mut entries = vec![(0u32, DEC_ABSENT); entries_len];
        let mut sparse: HashMap<Rank, (u32, u32)> = HashMap::default();

        // Insert special tokens first (marked with DEC_IS_SPECIAL) so that if a custom vocab
        // ever collides a regular and special rank, regular wins — matching upstream priority.
        for (k, &r) in special_tokens_encoder {
            let b = k.as_bytes();
            let off = arena.len() as u32;
            arena.extend_from_slice(b);
            let lf = (b.len() as u32) | DEC_IS_SPECIAL;
            if (r as usize) < entries_len {
                entries[r as usize] = (off, lf);
            } else {
                sparse.insert(r, (off, lf));
            }
        }

        let mut unique_regular_ranks = 0usize;
        for (k, &r) in encoder {
            let off = arena.len() as u32;
            arena.extend_from_slice(k);
            let lf = k.len() as u32;
            if (r as usize) < entries_len {
                let slot = &mut entries[r as usize];
                if slot.1 == DEC_ABSENT || (slot.1 & DEC_IS_SPECIAL) != 0 {
                    unique_regular_ranks += 1;
                }
                *slot = (off, lf);
            } else {
                let prev = sparse.insert(r, (off, lf));
                if prev.is_none() || (prev.unwrap().1 & DEC_IS_SPECIAL) != 0 {
                    unique_regular_ranks += 1;
                }
            }
        }

        // Pad 8 zero bytes at the end of `arena` so unaligned u64 loads for len <= 8 are always in-bounds.
        arena.resize(arena.len() + 8, 0);

        (
            Self {
                arena,
                entries,
                sparse,
                max_token_len,
            },
            unique_regular_ranks,
        )
    }

    #[cold]
    #[inline(never)]
    fn sparse_entry(&self, token: Rank) -> (u32, u32) {
        self.sparse.get(&token).copied().unwrap_or((0, DEC_ABSENT))
    }

    #[inline(always)]
    fn lookup_entry(&self, token: Rank) -> (u32, u32) {
        let idx = token as usize;
        if idx < self.entries.len() {
            unsafe { *self.entries.get_unchecked(idx) }
        } else {
            self.sparse_entry(token)
        }
    }

    /// Returns bytes for a regular (non-special) token only.
    #[inline(always)]
    pub(crate) fn get_regular(&self, token: Rank) -> Option<&[u8]> {
        let (off, lf) = self.lookup_entry(token);
        if lf == DEC_ABSENT || (lf & DEC_IS_SPECIAL) != 0 {
            return None;
        }
        let off = off as usize;
        let len = lf as usize;
        Some(unsafe { self.arena.get_unchecked(off..off + len) })
    }

    /// Returns bytes for either a regular or special token (regular takes precedence).
    #[inline(always)]
    #[cfg_attr(not(any(feature = "python", test)), allow(dead_code))]
    pub(crate) fn get_any(&self, token: Rank) -> Option<&[u8]> {
        let (off, lf) = self.lookup_entry(token);
        if lf == DEC_ABSENT {
            return None;
        }
        let off = off as usize;
        let len = (lf & DEC_LEN_MASK) as usize;
        Some(unsafe { self.arena.get_unchecked(off..off + len) })
    }

    /// Decodes a slice of tokens into a contiguous byte vector using direct array indexing
    /// and a fast 8-byte unaligned copy path for common (`<= 8`-byte) tokens.
    pub(crate) fn decode_bytes(&self, tokens: &[Rank]) -> Result<Vec<u8>, DecodeKeyError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let slack = self.max_token_len + 8;
        let mut ret: Vec<u8> = Vec::with_capacity(tokens.len().saturating_mul(4).saturating_add(slack));
        let arena_ptr = self.arena.as_ptr();
        let entries = self.entries.as_slice();
        let entries_len = entries.len();

        let mut dst = ret.as_mut_ptr();
        let mut end_safe = unsafe { ret.as_mut_ptr().add(ret.capacity() - slack) };
        let mut written = 0usize;

        for (idx, &token) in tokens.iter().enumerate() {
            let (off, lf) = if (token as usize) < entries_len {
                unsafe { *entries.get_unchecked(token as usize) }
            } else {
                self.sparse_entry(token)
            };
            if lf == DEC_ABSENT {
                return Err(DecodeKeyError { token });
            }
            let len = (lf & DEC_LEN_MASK) as usize;

            if dst >= end_safe {
                unsafe {
                    ret.set_len(written);
                }
                let remaining = tokens.len() - idx;
                ret.reserve(remaining.saturating_mul(4).saturating_add(slack));
                dst = unsafe { ret.as_mut_ptr().add(written) };
                end_safe = unsafe { ret.as_mut_ptr().add(ret.capacity() - slack) };
            }

            let src = unsafe { arena_ptr.add(off as usize) };
            unsafe {
                if len <= 8 {
                    let w = (src as *const u64).read_unaligned();
                    (dst as *mut u64).write_unaligned(w);
                } else {
                    std::ptr::copy_nonoverlapping(src, dst, len);
                }
                dst = dst.add(len);
            }
            written += len;
        }

        unsafe {
            ret.set_len(written);
        }
        Ok(ret)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_pair_encode;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() >> 32) as usize % upper
        }
    }

    fn build_synthetic_full_vocab(seed: u64, rank_offset: Rank) -> HashMap<Vec<u8>, Rank> {
        let mut map = HashMap::default();
        let mut next_rank = rank_offset;
        // All 256 single bytes
        for b in 0u8..=255 {
            map.insert(vec![b], next_rank);
            next_rank += 1;
        }
        // Deterministic multi-byte tokens with intentional overlaps, ties, and long tokens
        let mut rng = Rng(seed);
        let alphabet: &[u8] = b"abcdef0123 \n\t\xc3\xa9\xe4\xb8\xad";
        // Add 2-byte pairs
        for &a in alphabet {
            for &b in alphabet {
                if rng.gen_range(3) != 0 {
                    map.entry(vec![a, b]).or_insert_with(|| {
                        let r = next_rank;
                        next_rank += 1;
                        r
                    });
                }
            }
        }
        // Add specific tie-breaking tokens
        for tok in [
            b"aa".as_slice(),
            b"aaa",
            b"aaaa",
            b"ab",
            b"ba",
            b"aba",
            b"bab",
            b"abab",
            b"abcd",
            b"bc",
            b"abc",
            b"bcd",
            b"abcdefgh",
            b"abcdefgh1",
            b"abcdefgh12",
            b"abcdefgh123",
            b"abcdefgh1234",
            b"abcdefgh12345678",
        ] {
            map.entry(tok.to_vec()).or_insert_with(|| {
                let r = next_rank;
                next_rank += 1;
                r
            });
        }
        // Random tokens of length 3..=20
        for _ in 0..3000 {
            let len = 3 + rng.gen_range(18);
            let tok: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.gen_range(alphabet.len())])
                .collect();
            map.entry(tok).or_insert_with(|| {
                let r = next_rank;
                next_rank += 1;
                r
            });
        }
        // Long tokens crossing 11, 12, 64, 128, 254, 255, 256, 300 bytes
        for len in [12usize, 15, 16, 32, 64, 128, 254, 255, 256, 300] {
            let tok = vec![b'z'; len];
            map.entry(tok).or_insert_with(|| {
                let r = next_rank;
                next_rank += 1;
                r
            });
        }
        map
    }

    fn orig_encode_piece(ranks: &HashMap<Vec<u8>, Rank>, piece: &[u8]) -> Vec<Rank> {
        if let Some(&t) = ranks.get(piece) {
            vec![t]
        } else {
            byte_pair_encode(piece, ranks)
        }
    }

    #[test]
    fn test_flat_encoder_exact_lookup_all_lengths_and_prefix_collisions() {
        let mut ranks = build_synthetic_full_vocab(42, 0);
        // Also test empty key and 512-byte key with identical 8-byte prefix
        ranks.insert(Vec::new(), 900_000);
        let mut long_a = b"abcdefgh".to_vec();
        long_a.extend(std::iter::repeat_n(b'A', 260));
        let mut long_b = b"abcdefgh".to_vec();
        long_b.extend(std::iter::repeat_n(b'B', 260));
        ranks.insert(long_a.clone(), 900_001);
        ranks.insert(long_b.clone(), 900_002);

        let flat = FlatEncoder::build(&ranks);
        assert!(flat.pair_table.is_some());

        // Every inserted key must match exactly
        for (k, &r) in &ranks {
            assert_eq!(flat.get(k), Some(r), "mismatch for len={}", k.len());
        }

        // Absent keys of every length (including matching 8-byte prefixes) must return None
        for len in 1..=320 {
            let mut probe = b"abcdefgh".to_vec();
            if len < 8 {
                probe.truncate(len);
                probe[0] = 0xFF;
                if !ranks.contains_key(&probe) {
                    assert_eq!(flat.get(&probe), None);
                }
            } else {
                probe.resize(len, b'Q');
                if !ranks.contains_key(&probe) {
                    assert_eq!(flat.get(&probe), None, "false hit for len={}", len);
                }
            }
        }
    }

    #[test]
    fn test_bpe_equivalence_pair_table_small_large_and_pathological() {
        let ranks = build_synthetic_full_vocab(1337, 0);
        let flat = FlatEncoder::build(&ranks);
        assert!(flat.pair_table.is_some());

        let mut test_pieces: Vec<Vec<u8>> = vec![
            b"a".to_vec(),
            b"aa".to_vec(),
            b"aaa".to_vec(),
            b"aaaa".to_vec(),
            b"aaaaa".to_vec(),
            b"aaaaaa".to_vec(),
            b"ab".to_vec(),
            b"aba".to_vec(),
            b"abab".to_vec(),
            b"ababa".to_vec(),
            b"abcd".to_vec(),
            b"abcde".to_vec(),
            b"xyz".to_vec(),
            b"xyzw".to_vec(),
            b"xyzwpq".to_vec(),
            b"a".repeat(63),
            b"a".repeat(64),
            b"a".repeat(65),
            b"a".repeat(99),
            b"a".repeat(100),
            b"a".repeat(101),
            b"a".repeat(300),
            b"ab".repeat(250),
            b"z".repeat(255),
            b"z".repeat(257),
            b"abcdefgh1234567890".to_vec(),
        ];

        // Add all lengths 1..=130 of random pieces + 1000 random fuzz pieces
        let mut rng = Rng(99991);
        let alphabet: &[u8] = b"abcdef0123 \n\t\xc3\xa9\xe4\xb8\xadXY";
        for len in 1..=130 {
            let p: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.gen_range(alphabet.len())])
                .collect();
            test_pieces.push(p);
        }
        for _ in 0..1500 {
            let len = 1 + rng.gen_range(160);
            let p: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.gen_range(alphabet.len())])
                .collect();
            test_pieces.push(p);
        }

        for p in &test_pieces {
            let expected = orig_encode_piece(&ranks, p);
            let mut got = Vec::new();
            flat.encode_piece_into(p, &mut got);
            assert_eq!(got, expected, "encode_piece_into mismatch for len={}", p.len());

            let expected_raw = byte_pair_encode(p, &ranks);
            let mut got_raw = Vec::new();
            flat.byte_pair_encode_raw_into(p, &mut got_raw);
            assert_eq!(
                got_raw, expected_raw,
                "byte_pair_encode_raw_into mismatch for len={}",
                p.len()
            );
        }
    }

    #[test]
    fn test_bpe_unreachable_token_raw_vs_direct() {
        // Insert a multi-byte token whose intermediate 2-byte pairs do NOT exist in vocab!
        let mut ranks = HashMap::default();
        for b in 0u8..=255 {
            ranks.insert(vec![b], b as Rank);
        }
        ranks.insert(b"qzxv".to_vec(), 300);

        let flat = FlatEncoder::build(&ranks);
        assert!(flat.pair_table.is_some());

        // Direct lookup finds [300]
        let mut got_direct = Vec::new();
        flat.encode_piece_into(b"qzxv", &mut got_direct);
        assert_eq!(got_direct, vec![300]);

        // Raw BPE (as used in _encode_unstable_native) matches upstream byte_pair_encode
        let expected_raw = byte_pair_encode(b"qzxv", &ranks);
        let mut got_raw = Vec::new();
        flat.byte_pair_encode_raw_into(b"qzxv", &mut got_raw);
        assert_eq!(got_raw, expected_raw);
    }

    #[test]
    fn test_bpe_fallback_without_pair_table() {
        // 1) High ranks >= 2^21 forces fallback byte-slice BPE path
        let ranks_hi = build_synthetic_full_vocab(77, PAIR_RANK_LIMIT + 100);
        let flat_hi = FlatEncoder::build(&ranks_hi);
        assert!(flat_hi.pair_table.is_none());

        let mut rng = Rng(54321);
        let alphabet: &[u8] = b"abcdef0123 \n\tXY";
        for len in [1, 2, 3, 4, 5, 10, 32, 64, 65, 99, 100, 101, 150] {
            let p: Vec<u8> = (0..len)
                .map(|_| alphabet[rng.gen_range(alphabet.len())])
                .collect();
            let expected = orig_encode_piece(&ranks_hi, &p);
            let mut got = Vec::new();
            flat_hi.encode_piece_into(&p, &mut got);
            assert_eq!(got, expected, "fallback high-rank mismatch len={}", len);
        }

        // 2) Partial vocab (missing most 1-byte tokens) also uses fallback path cleanly
        let mut ranks_partial = HashMap::default();
        ranks_partial.insert(b"a".to_vec(), 0);
        ranks_partial.insert(b"b".to_vec(), 1);
        ranks_partial.insert(b"c".to_vec(), 2);
        ranks_partial.insert(b"ab".to_vec(), 3);
        ranks_partial.insert(b"bc".to_vec(), 4);
        ranks_partial.insert(b"abc".to_vec(), 5);
        let flat_partial = FlatEncoder::build(&ranks_partial);
        assert!(flat_partial.pair_table.is_none());
        for p in [b"ab".as_slice(), b"abc", b"abcb", b"aabbcc", &b"abc".repeat(40)] {
            let expected = orig_encode_piece(&ranks_partial, p);
            let mut got = Vec::new();
            flat_partial.encode_piece_into(p, &mut got);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn test_flat_decoder_dense_sparse_special_and_errors() {
        let mut encoder = HashMap::default();
        encoder.insert(Vec::new(), 0);
        encoder.insert(b"a".to_vec(), 1);
        encoder.insert(b"hello".to_vec(), 2);
        encoder.insert(b"12345678".to_vec(), 3); // exact 8 bytes
        encoder.insert(b"123456789".to_vec(), 4); // 9 bytes (> 8)
        encoder.insert(b"x".repeat(200), 5); // long token triggering reserve
        encoder.insert(b"sparse_tok".to_vec(), 50_000_000); // sparse rank

        let mut special = HashMap::default();
        special.insert("<|endoftext|>".to_string(), 10);
        special.insert("<|sparse_sp|>".to_string(), 60_000_000);
        // Deliberate rank collision with regular token 2: regular must win (matches upstream)
        special.insert("<|shadowed|>".to_string(), 2);

        let (dec, unique_regular) = FlatDecoder::build(&encoder, &special);
        assert_eq!(unique_regular, encoder.len());

        assert_eq!(dec.get_regular(0), Some(b"".as_slice()));
        assert_eq!(dec.get_regular(1), Some(b"a".as_slice()));
        assert_eq!(dec.get_regular(2), Some(b"hello".as_slice()));
        assert_eq!(dec.get_any(2), Some(b"hello".as_slice()));
        assert_eq!(dec.get_regular(10), None);
        assert_eq!(dec.get_any(10), Some(b"<|endoftext|>".as_slice()));
        assert_eq!(dec.get_regular(50_000_000), Some(b"sparse_tok".as_slice()));
        assert_eq!(dec.get_regular(60_000_000), None);
        assert_eq!(dec.get_any(60_000_000), Some(b"<|sparse_sp|>".as_slice()));
        assert_eq!(dec.get_any(999), None);

        // Empty decode
        assert_eq!(dec.decode_bytes(&[]).unwrap(), Vec::<u8>::new());

        // Mixed dense, sparse, special, and long tokens (triggers buffer growth!)
        let mut toks = vec![0, 1, 2, 3, 4, 10, 50_000_000, 60_000_000];
        for _ in 0..50 {
            toks.push(5);
        }
        let mut expected = Vec::new();
        for &t in &toks {
            expected.extend_from_slice(dec.get_any(t).unwrap());
        }
        assert_eq!(dec.decode_bytes(&toks).unwrap(), expected);

        // Invalid token returns DecodeKeyError with exact token ID
        let err = dec.decode_bytes(&[1, 2, 77777, 3]).unwrap_err();
        assert_eq!(err.token, 77777);

        // Duplicate rank detection
        let mut dup = HashMap::default();
        dup.insert(b"a".to_vec(), 0);
        dup.insert(b"b".to_vec(), 0);
        let (_, unique_dup) = FlatDecoder::build(&dup, &HashMap::default());
        assert_eq!(unique_dup, 1);
        assert_ne!(unique_dup, dup.len());
    }
}
