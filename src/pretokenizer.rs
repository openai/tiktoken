//! Stateless, 100% bit-exact hand-written byte pre-tokenizers for all standard OpenAI patterns,
//! with automatic `fancy_regex` fallback for custom user patterns.

use fancy_regex::Regex;

use crate::pretokenizer_tables::{
    BIT_LOWER, BIT_MARK, BIT_NUM, BIT_PUNCT, BIT_RN, BIT_SPACE, BIT_UPPER, MASK_BOTH_UW, MASK_L,
    MASK_U, MASK_W, ascii_class, unicode_class,
};
use crate::{EncodeError, hash_current_thread};

/// Standard `r50k_base` / `gpt2` / `p50k_base` / `p50k_edit` pattern from `openai_public.py`.
const R50K_PAT: &str =
    r#"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"#;

/// Legacy GPT-2 pattern (mathematically identical to `R50K_PAT`).
const R50K_LEGACY_PAT: &str =
    r#"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}]+| ?[\p{N}]+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#;

/// Pre-possessive `r50k_base` pattern (also mathematically identical to `R50K_PAT`).
const R50K_LEGACY_PAT_2: &str =
    r#"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#;

/// Standard `cl100k_base` pattern from `openai_public.py`.
const CL100K_PAT: &str = r#"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"#;

/// Standard `o200k_base` / `o200k_harmony` pattern from `openai_public.py`.
const O200K_PAT: &str = r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;

#[derive(Clone)]
pub(crate) enum PreTokenizer {
    R50k,
    Cl100k,
    O200k,
    Fallback(Vec<Regex>),
}

impl PreTokenizer {
    pub(crate) fn new(
        pattern: &str,
        max_num_threads: usize,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        match pattern {
            R50K_PAT | R50K_LEGACY_PAT | R50K_LEGACY_PAT_2 => Ok(Self::R50k),
            CL100K_PAT => Ok(Self::Cl100k),
            O200K_PAT => Ok(Self::O200k),
            _ => {
                let regex = Regex::new(pattern)?;
                Ok(Self::Fallback(
                    (0..max_num_threads).map(|_| regex.clone()).collect(),
                ))
            }
        }
    }

    #[inline]
    pub(crate) fn for_each_piece<'a, F>(&self, text: &'a str, mut f: F)
    where
        F: FnMut(&'a [u8]),
    {
        match self {
            Self::R50k => scan_r50k(text, f),
            Self::Cl100k => scan_cl100k(text, f),
            Self::O200k => scan_o200k(text, f),
            Self::Fallback(regex_tls) => {
                let regex = &regex_tls[hash_current_thread() % regex_tls.len()];
                for mat in regex.find_iter(text) {
                    f(mat.unwrap().as_str().as_bytes());
                }
            }
        }
    }

    #[inline]
    pub(crate) fn try_for_each_piece<'a, F>(&self, text: &'a str, mut f: F) -> Result<(), EncodeError>
    where
        F: FnMut(&'a [u8]),
    {
        match self {
            Self::R50k => {
                scan_r50k(text, f);
                Ok(())
            }
            Self::Cl100k => {
                scan_cl100k(text, f);
                Ok(())
            }
            Self::O200k => {
                scan_o200k(text, f);
                Ok(())
            }
            Self::Fallback(regex_tls) => {
                let regex = &regex_tls[hash_current_thread() % regex_tls.len()];
                for mat_res in regex.find_iter(text) {
                    let mat = mat_res.map_err(|e| EncodeError {
                        message: format!("Regex error while tokenizing: {e}"),
                    })?;
                    f(mat.as_str().as_bytes());
                }
                Ok(())
            }
        }
    }
}

// ============================================================================
// Low-level UTF-8 + SWAR ASCII Scanning Primitives
// ============================================================================

#[cfg(target_endian = "little")]
const HI_BITS: u64 = 0x8080_8080_8080_8080;
#[cfg(target_endian = "little")]
const LO_MASK: u64 = 0x7F7F_7F7F_7F7F_7F7F;

/// Returns a bitmask where bit 7 of each byte is set IFF that byte is NOT ASCII `'a'..='z'`.
#[cfg(target_endian = "little")]
#[inline(always)]
fn swar_non_lower_mask(w: u64) -> u64 {
    let hi = w & HI_BITS;
    let lo = w & LO_MASK;
    // Since bit 7 of each byte in `lo` is 0, neither +0x1F nor +0x05 can carry across bytes:
    //   lo + 0x1F has bit 7 == 1 iff lo >= 0x61 ('a')
    //   lo + 0x05 has bit 7 == 1 iff lo >= 0x7B ('z' + 1)
    hi | ((!(lo + 0x1F1F_1F1F_1F1F_1F1F) | (lo + 0x0505_0505_0505_0505)) & HI_BITS)
}

/// Returns a bitmask where bit 7 of each byte is set IFF that byte is NOT ASCII `'A'..='Z' | 'a'..='z'`.
#[cfg(target_endian = "little")]
#[inline(always)]
fn swar_non_letter_mask(w: u64) -> u64 {
    let hi = w & HI_BITS;
    let lo = (w | 0x2020_2020_2020_2020) & LO_MASK;
    hi | ((!(lo + 0x1F1F_1F1F_1F1F_1F1F) | (lo + 0x0505_0505_0505_0505)) & HI_BITS)
}

/// Decodes one UTF-8 scalar value starting at `bytes[pos]` where `bytes[pos] >= 0x80`.
/// Returns `(class_mask, byte_len)`.
///
/// # Safety
/// `bytes` must be valid UTF-8, `pos < bytes.len()`, and `bytes[pos]` must be a valid
/// UTF-8 leading byte (`>= 0x80`).
#[inline(always)]
unsafe fn decode_non_ascii_class(bytes: &[u8], pos: usize) -> (u8, usize) {
    debug_assert!(pos < bytes.len());
    let ptr = bytes.as_ptr();
    let b0 = unsafe { *ptr.add(pos) };
    debug_assert!(b0 >= 0x80);
    if b0 < 0xE0 {
        debug_assert!(pos + 1 < bytes.len());
        let b1 = unsafe { *ptr.add(pos + 1) };
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        (unicode_class(cp), 2)
    } else if b0 < 0xF0 {
        debug_assert!(pos + 2 < bytes.len());
        let b1 = unsafe { *ptr.add(pos + 1) };
        let b2 = unsafe { *ptr.add(pos + 2) };
        let cp = (((b0 & 0x0F) as u32) << 12)
            | (((b1 & 0x3F) as u32) << 6)
            | ((b2 & 0x3F) as u32);
        (unicode_class(cp), 3)
    } else {
        debug_assert!(pos + 3 < bytes.len());
        let b1 = unsafe { *ptr.add(pos + 1) };
        let b2 = unsafe { *ptr.add(pos + 2) };
        let b3 = unsafe { *ptr.add(pos + 3) };
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((b1 & 0x3F) as u32) << 12)
            | (((b2 & 0x3F) as u32) << 6)
            | ((b3 & 0x3F) as u32);
        (unicode_class(cp), 4)
    }
}

/// Returns `(class_mask, byte_len)` for the UTF-8 character at `bytes[pos]`.
///
/// # Safety
/// `bytes` must be valid UTF-8 and `pos < bytes.len()` must be on a char boundary.
#[inline(always)]
unsafe fn char_class_and_len(bytes: &[u8], pos: usize) -> (u8, usize) {
    debug_assert!(pos < bytes.len());
    let b0 = unsafe { *bytes.as_ptr().add(pos) };
    let c = ascii_class(b0);
    if c != 0 {
        (c, 1)
    } else {
        unsafe { decode_non_ascii_class(bytes, pos) }
    }
}

/// Unicode continuation loop for `scan_*_fast`. Kept out-of-line so ASCII hot paths stay compact.
#[inline(never)]
unsafe fn scan_mask_unicode(bytes: &[u8], mut pos: usize, mask: u8) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        let c = ascii_class(b);
        if (c & mask) != 0 {
            pos += 1;
        } else if c == 0 {
            let (uc, clen) = unsafe { decode_non_ascii_class(bytes, pos) };
            if (uc & mask) != 0 {
                pos += clen;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    pos
}

/// Branchless 8-byte SWAR scanner for `\p{L}*` (`MASK_L`), falling back to Unicode on bytes `>= 0x80`.
#[inline(always)]
unsafe fn scan_letters_fast(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    #[cfg(target_endian = "little")]
    {
        while pos + 8 <= len {
            let w = unsafe { ptr.add(pos).cast::<u64>().read_unaligned() };
            let non = swar_non_letter_mask(w);
            if non != 0 {
                pos += (non.trailing_zeros() >> 3) as usize;
                if unsafe { *ptr.add(pos) } >= 0x80 {
                    return unsafe { scan_mask_unicode(bytes, pos, MASK_L) };
                }
                return pos;
            }
            pos += 8;
        }
    }
    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        if (b | 0x20).wrapping_sub(b'a') < 26 {
            pos += 1;
            continue;
        }
        if b >= 0x80 {
            return unsafe { scan_mask_unicode(bytes, pos, MASK_L) };
        }
        break;
    }
    pos
}

/// Branchless 8-byte SWAR scanner for `[\p{Ll}\p{Lm}\p{Lo}\p{M}]*` (`MASK_W`), falling back to Unicode on bytes `>= 0x80`.
#[inline(always)]
unsafe fn scan_lower_w_fast(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    #[cfg(target_endian = "little")]
    {
        while pos + 8 <= len {
            let w = unsafe { ptr.add(pos).cast::<u64>().read_unaligned() };
            let non = swar_non_lower_mask(w);
            if non != 0 {
                pos += (non.trailing_zeros() >> 3) as usize;
                if unsafe { *ptr.add(pos) } >= 0x80 {
                    return unsafe { scan_mask_unicode(bytes, pos, MASK_W) };
                }
                return pos;
            }
            pos += 8;
        }
    }
    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        if b.wrapping_sub(b'a') < 26 {
            pos += 1;
            continue;
        }
        if b >= 0x80 {
            return unsafe { scan_mask_unicode(bytes, pos, MASK_W) };
        }
        break;
    }
    pos
}

/// Fast ASCII-ALU scanner for `\p{N}*` (`BIT_NUM`), falling back to Unicode on bytes `>= 0x80`.
#[inline(always)]
unsafe fn scan_digits_fast(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        if b.wrapping_sub(b'0') < 10 {
            pos += 1;
            continue;
        }
        if b >= 0x80 {
            return unsafe { scan_mask_unicode(bytes, pos, BIT_NUM) };
        }
        break;
    }
    pos
}

/// Scans maximal consecutive characters matching `BIT_PUNCT` (`[^\s\p{L}\p{N}]`), with a tight ASCII hot loop.
#[inline(always)]
unsafe fn scan_punct_fast(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        let c = ascii_class(b);
        if c == BIT_PUNCT {
            pos += 1;
            continue;
        }
        if c == 0 {
            return unsafe { scan_mask_unicode(bytes, pos, BIT_PUNCT) };
        }
        break;
    }
    pos
}

/// Case-sensitive contraction matcher for `r50k_base`: `'(?:[sdmt]|ll|ve|re)`.
/// Caller already verified `bytes[pos] == b'\''`.
#[inline(always)]
unsafe fn match_contraction_r50k_at_quote(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    if pos + 1 >= len {
        return 0;
    }
    let ptr = bytes.as_ptr();
    let b1 = unsafe { *ptr.add(pos + 1) };
    match b1 {
        b's' | b'd' | b'm' | b't' => 2,
        b'l' if pos + 2 < len && unsafe { *ptr.add(pos + 2) } == b'l' => 3,
        b'v' if pos + 2 < len && unsafe { *ptr.add(pos + 2) } == b'e' => 3,
        b'r' if pos + 2 < len && unsafe { *ptr.add(pos + 2) } == b'e' => 3,
        _ => 0,
    }
}

/// Case-insensitive contraction matcher for `cl100k_base` / `o200k_base`: `(?i:'s|'t|'re|'ve|'m|'ll|'d)`.
/// Includes Unicode case-folding `'s'` <-> `'\u{017F}'` (LATIN SMALL LETTER LONG S, UTF-8 `[0xC5, 0xBF]`).
/// Caller already verified `bytes[pos] == b'\''`.
#[inline(always)]
unsafe fn match_contraction_ci_at_quote(bytes: &[u8], pos: usize) -> usize {
    let len = bytes.len();
    if pos + 1 >= len {
        return 0;
    }
    let ptr = bytes.as_ptr();
    let b1 = unsafe { *ptr.add(pos + 1) };
    match b1 | 0x20 {
        b's' | b'd' | b'm' | b't' => 2,
        b'l' if pos + 2 < len && (unsafe { *ptr.add(pos + 2) } | 0x20) == b'l' => 3,
        b'v' if pos + 2 < len && (unsafe { *ptr.add(pos + 2) } | 0x20) == b'e' => 3,
        b'r' if pos + 2 < len && (unsafe { *ptr.add(pos + 2) } | 0x20) == b'e' => 3,
        _ if b1 == 0xC5 && pos + 2 < len && unsafe { *ptr.add(pos + 2) } == 0xBF => 3,
        _ => 0,
    }
}

#[inline(never)]
unsafe fn scan_num_unicode_tail(bytes: &[u8], mut pos: usize, remaining: usize) -> usize {
    let len = bytes.len();
    for _ in 0..remaining {
        if pos >= len {
            break;
        }
        let (c, clen) = unsafe { char_class_and_len(bytes, pos) };
        if (c & BIT_NUM) != 0 {
            pos += clen;
        } else {
            break;
        }
    }
    pos
}

/// Fast ASCII-ALU helper consuming up to 2 more `\p{N}` characters after an initial ASCII digit.
#[inline(always)]
unsafe fn scan_num_1_to_3_ascii(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut pos = start + 1;
    if pos < len {
        let b1 = unsafe { *ptr.add(pos) };
        if b1.wrapping_sub(b'0') < 10 {
            pos += 1;
            if pos < len {
                let b2 = unsafe { *ptr.add(pos) };
                if b2.wrapping_sub(b'0') < 10 {
                    pos += 1;
                } else if b2 >= 0x80 {
                    let (uc, clen) = unsafe { decode_non_ascii_class(bytes, pos) };
                    if (uc & BIT_NUM) != 0 {
                        pos += clen;
                    }
                }
            }
        } else if b1 >= 0x80 {
            return unsafe { scan_num_unicode_tail(bytes, pos, 2) };
        }
    }
    pos
}

/// Scans maximal `\s` run starting at `start` (caller guarantees char at `start` is `\s`).
/// Returns `(end, last_ws_start, last_rn_end)` where `last_rn_end == 0` if no `\r` or `\n` occurred.
#[inline(always)]
unsafe fn scan_whitespace_run(bytes: &[u8], start: usize) -> (usize, usize, usize) {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut pos = start;
    let mut last_ws_start = start;
    let mut last_rn_end = 0usize;

    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        #[cfg(target_endian = "little")]
        if b == b' ' && pos + 8 <= len {
            let w = unsafe { ptr.add(pos).cast::<u64>().read_unaligned() };
            let diff = w ^ 0x2020_2020_2020_2020;
            let adv = if diff == 0 {
                8
            } else {
                (diff.trailing_zeros() >> 3) as usize
            };
            debug_assert!(adv >= 1);
            pos += adv;
            last_ws_start = pos - 1;
            continue;
        }
        let c = ascii_class(b);
        if (c & BIT_SPACE) != 0 {
            last_ws_start = pos;
            pos += 1;
            if (c & BIT_RN) != 0 {
                last_rn_end = pos;
            }
            continue;
        }
        if c == 0 {
            let (uc, clen) = unsafe { decode_non_ascii_class(bytes, pos) };
            if (uc & BIT_SPACE) != 0 {
                last_ws_start = pos;
                pos += clen;
                continue;
            }
        }
        break;
    }
    (pos, last_ws_start, last_rn_end)
}

/// Scans maximal `\s` run starting at `start` without tracking `\r`/`\n` (for `r50k_base`).
#[inline(always)]
unsafe fn scan_whitespace_run_r50k(bytes: &[u8], start: usize) -> (usize, usize) {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut pos = start;
    let mut last_ws_start = start;

    while pos < len {
        let b = unsafe { *ptr.add(pos) };
        #[cfg(target_endian = "little")]
        if b == b' ' && pos + 8 <= len {
            let w = unsafe { ptr.add(pos).cast::<u64>().read_unaligned() };
            let diff = w ^ 0x2020_2020_2020_2020;
            let adv = if diff == 0 {
                8
            } else {
                (diff.trailing_zeros() >> 3) as usize
            };
            debug_assert!(adv >= 1);
            pos += adv;
            last_ws_start = pos - 1;
            continue;
        }
        let c = ascii_class(b);
        if (c & BIT_SPACE) != 0 {
            last_ws_start = pos;
            pos += 1;
            continue;
        }
        if c == 0 {
            let (uc, clen) = unsafe { decode_non_ascii_class(bytes, pos) };
            if (uc & BIT_SPACE) != 0 {
                last_ws_start = pos;
                pos += clen;
                continue;
            }
        }
        break;
    }
    (pos, last_ws_start)
}

// ============================================================================
// Pattern 1: r50k_base / gpt2 / p50k_base / p50k_edit
// '(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s
// ============================================================================

fn scan_r50k<'a, F>(text: &'a str, mut f: F)
where
    F: FnMut(&'a [u8]),
{
    let bytes = text.as_bytes();
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0;

    // SAFETY: `bytes` comes from `&str` (valid UTF-8), and `i` always sits on a char boundary < len.
    unsafe {
        while i < len {
            let b0 = *ptr.add(i);
            let end = if b0 == b' ' {
                // Hottest entry: ' ' followed by \p{L}++, \p{N}++, [^\s\p{L}\p{N}]++, or whitespace run
                if i + 1 < len {
                    let b1 = *ptr.add(i + 1);
                    let c1 = ascii_class(b1);
                    if (c1 & MASK_L) != 0 {
                        scan_letters_fast(bytes, i + 2)
                    } else if c1 == BIT_PUNCT {
                        scan_punct_fast(bytes, i + 2)
                    } else if c1 == BIT_NUM {
                        scan_digits_fast(bytes, i + 2)
                    } else if c1 == 0 {
                        let (uc1, l1) = decode_non_ascii_class(bytes, i + 1);
                        if (uc1 & MASK_L) != 0 {
                            scan_letters_fast(bytes, i + 1 + l1)
                        } else if (uc1 & BIT_NUM) != 0 {
                            scan_digits_fast(bytes, i + 1 + l1)
                        } else if (uc1 & BIT_PUNCT) != 0 {
                            scan_punct_fast(bytes, i + 1 + l1)
                        } else {
                            let (ws_end, last_ws_start) = scan_whitespace_run_r50k(bytes, i);
                            if ws_end == len || last_ws_start == i {
                                ws_end
                            } else {
                                last_ws_start
                            }
                        }
                    } else {
                        let (ws_end, last_ws_start) = scan_whitespace_run_r50k(bytes, i);
                        if ws_end == len || last_ws_start == i {
                            ws_end
                        } else {
                            last_ws_start
                        }
                    }
                } else {
                    len
                }
            } else {
                let c0 = ascii_class(b0);
                if (c0 & MASK_L) != 0 {
                    scan_letters_fast(bytes, i + 1)
                } else if c0 == BIT_PUNCT {
                    if b0 == b'\'' {
                        let clen = match_contraction_r50k_at_quote(bytes, i);
                        if clen != 0 {
                            i + clen
                        } else {
                            scan_punct_fast(bytes, i + 1)
                        }
                    } else {
                        scan_punct_fast(bytes, i + 1)
                    }
                } else if c0 == BIT_NUM {
                    scan_digits_fast(bytes, i + 1)
                } else if c0 != 0 {
                    // Non-' ' ASCII whitespace (\r, \n, \t, \x0b, \x0c)
                    let (ws_end, last_ws_start) = scan_whitespace_run_r50k(bytes, i);
                    if ws_end == len || last_ws_start == i {
                        ws_end
                    } else {
                        last_ws_start
                    }
                } else {
                    // Non-ASCII leading byte
                    let (uc0, len0) = decode_non_ascii_class(bytes, i);
                    if (uc0 & MASK_L) != 0 {
                        scan_letters_fast(bytes, i + len0)
                    } else if (uc0 & BIT_NUM) != 0 {
                        scan_digits_fast(bytes, i + len0)
                    } else if (uc0 & BIT_PUNCT) != 0 {
                        scan_punct_fast(bytes, i + len0)
                    } else {
                        let (ws_end, last_ws_start) = scan_whitespace_run_r50k(bytes, i);
                        if ws_end == len || last_ws_start == i {
                            ws_end
                        } else {
                            last_ws_start
                        }
                    }
                }
            };

            f(bytes.get_unchecked(i..end));
            i = end;
        }
    }
}

// ============================================================================
// Pattern 2: cl100k_base
// '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s
// ============================================================================

#[inline(always)]
fn resolve_ws_cl100k(
    start: usize,
    len: usize,
    ws_end: usize,
    last_ws_start: usize,
    last_rn_end: usize,
) -> usize {
    if ws_end == len {
        // \s++$
        ws_end
    } else if last_rn_end != 0 {
        // \s*[\r\n]
        last_rn_end
    } else if last_ws_start > start {
        // \s+(?!\S)
        last_ws_start
    } else {
        // \s
        ws_end
    }
}

fn scan_cl100k<'a, F>(text: &'a str, mut f: F)
where
    F: FnMut(&'a [u8]),
{
    let bytes = text.as_bytes();
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0;

    // SAFETY: `bytes` comes from `&str` (valid UTF-8), and `i` always sits on a char boundary < len.
    unsafe {
        while i < len {
            let b0 = *ptr.add(i);
            let c0 = ascii_class(b0);

            // Unified fast check for ASCII P = [^\r\n\p{L}\p{N}] (BIT_SPACE=0x20 or BIT_PUNCT=0x40),
            // which accounts for ~65-80% of all pieces across prose, code, and JSON!
            let end = if c0.wrapping_sub(BIT_SPACE) < (BIT_RN - BIT_SPACE) {
                if b0 == b'\'' {
                    let clen = match_contraction_ci_at_quote(bytes, i);
                    if clen != 0 {
                        i + clen
                    } else if i + 1 < len {
                        let (c1, l1) = char_class_and_len(bytes, i + 1);
                        if (c1 & MASK_L) != 0 {
                            scan_letters_fast(bytes, i + 1 + l1)
                        } else {
                            let mut end = scan_punct_fast(bytes, i + 1);
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        }
                    } else {
                        len
                    }
                } else if i + 1 < len {
                    let b1 = *ptr.add(i + 1);
                    let c1 = ascii_class(b1);
                    if (c1 & MASK_L) != 0 {
                        // Branch 2: [^\r\n\p{L}\p{N}] \p{L}++ (hottest path across all ASCII domains!)
                        scan_letters_fast(bytes, i + 2)
                    } else if c1 != 0 {
                        if c0 == BIT_PUNCT {
                            // Branch 4: [^\s\p{L}\p{N}]++[\r\n]*+
                            let mut end = if c1 == BIT_PUNCT {
                                scan_punct_fast(bytes, i + 2)
                            } else {
                                i + 1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        } else if b0 == b' ' && c1 == BIT_PUNCT {
                            // Branch 4: ' ' [^\s\p{L}\p{N}]++[\r\n]*+
                            let mut end = scan_punct_fast(bytes, i + 2);
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_cl100k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    } else {
                        // c1 == 0: non-ASCII char after ASCII P
                        let (uc1, l1) = decode_non_ascii_class(bytes, i + 1);
                        if (uc1 & MASK_L) != 0 {
                            scan_letters_fast(bytes, i + 1 + l1)
                        } else if c0 == BIT_PUNCT {
                            let mut end = if (uc1 & BIT_PUNCT) != 0 {
                                scan_punct_fast(bytes, i + 1 + l1)
                            } else {
                                i + 1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        } else if b0 == b' ' && (uc1 & BIT_PUNCT) != 0 {
                            let mut end = scan_punct_fast(bytes, i + 1 + l1);
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_cl100k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    }
                } else {
                    len
                }
            } else if (c0 & MASK_L) != 0 {
                // Branch 2: \p{L}++
                scan_letters_fast(bytes, i + 1)
            } else if c0 == BIT_NUM {
                // Branch 3: \p{N}{1,3}+
                scan_num_1_to_3_ascii(bytes, i)
            } else if c0 != 0 {
                // c0 == BIT_SPACE | BIT_RN ('\r' or '\n'): Branches 5-8
                let (ws_end, last_ws_start, last_rn_end) = scan_whitespace_run(bytes, i);
                resolve_ws_cl100k(i, len, ws_end, last_ws_start, last_rn_end)
            } else {
                // Non-ASCII leading byte
                let (uc0, len0) = decode_non_ascii_class(bytes, i);
                if (uc0 & MASK_L) != 0 {
                    scan_letters_fast(bytes, i + len0)
                } else if (uc0 & BIT_NUM) != 0 {
                    scan_num_unicode_tail(bytes, i + len0, 2)
                } else {
                    let i1 = i + len0;
                    if i1 < len {
                        let (c1, l1) = char_class_and_len(bytes, i1);
                        if (c1 & MASK_L) != 0 {
                            scan_letters_fast(bytes, i1 + l1)
                        } else if (uc0 & BIT_PUNCT) != 0 {
                            let mut end = if (c1 & BIT_PUNCT) != 0 {
                                scan_punct_fast(bytes, i1 + l1)
                            } else {
                                i1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_cl100k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    } else {
                        len
                    }
                }
            };

            f(bytes.get_unchecked(i..end));
            i = end;
        }
    }
}

// ============================================================================
// Pattern 3: o200k_base / o200k_harmony
// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// |\p{N}{1,3}
// | ?[^\s\p{L}\p{N}]+[\r\n/]*
// |\s*[\r\n]+
// |\s+(?!\S)
// |\s+
// ============================================================================

#[inline(always)]
fn resolve_ws_o200k(
    start: usize,
    len: usize,
    ws_end: usize,
    last_ws_start: usize,
    last_rn_end: usize,
) -> usize {
    if last_rn_end != 0 {
        // \s*[\r\n]+ (comes BEFORE \s+(?!\S) in o200k_base!)
        last_rn_end
    } else if ws_end == len {
        // \s+(?!\S) at EOF
        ws_end
    } else if last_ws_start > start {
        // \s+(?!\S) before non-whitespace
        last_ws_start
    } else {
        // \s+ (single whitespace before non-whitespace)
        ws_end
    }
}

/// Continues scanning `U*` from `pos` (with `last_w_end` seen so far in `U*`), resolving Branch 1
/// (`U* W+ C?`) and falling back to Branch 2 (`U+ W* C?`) in a single O(N) pass.
/// Precondition: at least one char in `MASK_U | MASK_W` has been seen or sits at `pos`.
#[inline(never)]
unsafe fn scan_o200k_after_u_prefix(bytes: &[u8], mut pos: usize, mut last_w_end: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    while pos < len {
        let (c, clen) = unsafe { char_class_and_len(bytes, pos) };
        if (c & MASK_U) != 0 {
            pos += clen;
            if (c & MASK_BOTH_UW) != 0 {
                last_w_end = pos;
            }
        } else {
            if (c & BIT_LOWER) != 0 {
                // Branch 1 succeeds: U* + W+ (starting with this Lo) + C?
                let mut end = unsafe { scan_lower_w_fast(bytes, pos + clen) };
                if end < len && unsafe { *ptr.add(end) } == b'\'' {
                    end += unsafe { match_contraction_ci_at_quote(bytes, end) };
                }
                return end;
            }
            break;
        }
    }
    // No Lo after U*: if any BothL|Mk occurred inside U*, Branch 1 succeeds at `last_w_end`;
    // otherwise all chars were Up and Branch 2 succeeds at `pos`.
    let mut end = if last_w_end != 0 { last_w_end } else { pos };
    if end < len && unsafe { *ptr.add(end) } == b'\'' {
        end += unsafe { match_contraction_ci_at_quote(bytes, end) };
    }
    end
}

/// Attempts Branch 1 body `U* W+ C?` starting at `start` (used when `c0` is `\p{M}` which is in
/// both `P` and `W`, so if `P? = c0` fails Branch 1 we must backtrack `P?` to empty).
#[inline(never)]
unsafe fn try_o200k_branch1_body(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut pos = start;
    let mut last_w_end = 0usize;

    while pos < len {
        let (c, clen) = unsafe { char_class_and_len(bytes, pos) };
        if (c & MASK_U) != 0 {
            pos += clen;
            if (c & MASK_BOTH_UW) != 0 {
                last_w_end = pos;
            }
        } else {
            if (c & BIT_LOWER) != 0 {
                let mut end = unsafe { scan_lower_w_fast(bytes, pos + clen) };
                if end < len && unsafe { *ptr.add(end) } == b'\'' {
                    end += unsafe { match_contraction_ci_at_quote(bytes, end) };
                }
                return Some(end);
            }
            break;
        }
    }
    if last_w_end != 0 {
        let mut end = last_w_end;
        if end < len && unsafe { *ptr.add(end) } == b'\'' {
            end += unsafe { match_contraction_ci_at_quote(bytes, end) };
        }
        Some(end)
    } else {
        None
    }
}

/// Dispatches an already-decoded Unicode `MASK_U | MASK_W` char `(uc, clen)` starting at `pos`
/// without re-decoding it.
#[inline(always)]
unsafe fn scan_o200k_from_decoded_uw(bytes: &[u8], pos: usize, uc: u8, clen: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    if uc == BIT_LOWER {
        let mut end = unsafe { scan_lower_w_fast(bytes, pos + clen) };
        if end < len && unsafe { *ptr.add(end) } == b'\'' {
            end += unsafe { match_contraction_ci_at_quote(bytes, end) };
        }
        end
    } else {
        let next = pos + clen;
        let last_w = if (uc & MASK_BOTH_UW) != 0 { next } else { 0 };
        unsafe { scan_o200k_after_u_prefix(bytes, next, last_w) }
    }
}

/// Fast ASCII-ALU helper for scanning an `o200k` word whose first word char is ASCII uppercase
/// at `first_up_pos` (`bytes[first_up_pos]` is `'A'..='Z'`).
#[inline(always)]
unsafe fn scan_o200k_from_ascii_upper(bytes: &[u8], first_up_pos: usize) -> usize {
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut j = first_up_pos + 1;
    while j < len && unsafe { *ptr.add(j) }.wrapping_sub(b'A') < 26 {
        j += 1;
    }
    if j < len {
        let bj = unsafe { *ptr.add(j) };
        if bj.wrapping_sub(b'a') < 26 {
            let mut end = unsafe { scan_lower_w_fast(bytes, j + 1) };
            if end < len && unsafe { *ptr.add(end) } == b'\'' {
                end += unsafe { match_contraction_ci_at_quote(bytes, end) };
            }
            end
        } else if bj < 0x80 {
            let mut end = j;
            if bj == b'\'' {
                end += unsafe { match_contraction_ci_at_quote(bytes, end) };
            }
            end
        } else {
            unsafe { scan_o200k_after_u_prefix(bytes, j, 0) }
        }
    } else {
        len
    }
}

fn scan_o200k<'a, F>(text: &'a str, mut f: F)
where
    F: FnMut(&'a [u8]),
{
    let bytes = text.as_bytes();
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let mut i = 0;

    // SAFETY: `bytes` comes from `&str` (valid UTF-8), and `i` always sits on a char boundary < len.
    unsafe {
        while i < len {
            let b0 = *ptr.add(i);
            let c0 = ascii_class(b0);

            // Unified fast check for ASCII P = [^\r\n\p{L}\p{N}] (BIT_SPACE=0x20 or BIT_PUNCT=0x40),
            // handling both space-prefixed words and punct-prefixed words/punct runs cleanly!
            let end = if c0.wrapping_sub(BIT_SPACE) < (BIT_RN - BIT_SPACE) {
                if i + 1 < len {
                    let b1 = *ptr.add(i + 1);
                    let c1 = ascii_class(b1);
                    if c1 == BIT_LOWER {
                        // Hottest path: " word", ".foo", "\"id"
                        let mut end = scan_lower_w_fast(bytes, i + 2);
                        if end < len && *ptr.add(end) == b'\'' {
                            end += match_contraction_ci_at_quote(bytes, end);
                        }
                        end
                    } else if c1 == BIT_UPPER {
                        scan_o200k_from_ascii_upper(bytes, i + 1)
                    } else if c1 != 0 {
                        if c0 == BIT_PUNCT {
                            let mut end = if c1 == BIT_PUNCT {
                                scan_punct_fast(bytes, i + 2)
                            } else {
                                i + 1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n' | b'/') {
                                end += 1;
                            }
                            end
                        } else if b0 == b' ' && c1 == BIT_PUNCT {
                            let mut end = scan_punct_fast(bytes, i + 2);
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n' | b'/') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_o200k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    } else {
                        // c1 == 0: non-ASCII after ASCII P
                        let (uc1, l1) = decode_non_ascii_class(bytes, i + 1);
                        if (uc1 & (MASK_U | MASK_W)) != 0 {
                            scan_o200k_from_decoded_uw(bytes, i + 1, uc1, l1)
                        } else if c0 == BIT_PUNCT {
                            let mut end = if (uc1 & BIT_PUNCT) != 0 {
                                scan_punct_fast(bytes, i + 1 + l1)
                            } else {
                                i + 1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n' | b'/') {
                                end += 1;
                            }
                            end
                        } else if b0 == b' ' && (uc1 & BIT_PUNCT) != 0 {
                            let mut end = scan_punct_fast(bytes, i + 1 + l1);
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n' | b'/') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_o200k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    }
                } else {
                    len
                }
            } else if c0 == BIT_LOWER {
                let mut end = scan_lower_w_fast(bytes, i + 1);
                if end < len && *ptr.add(end) == b'\'' {
                    end += match_contraction_ci_at_quote(bytes, end);
                }
                end
            } else if c0 == BIT_UPPER {
                scan_o200k_from_ascii_upper(bytes, i)
            } else if c0 == BIT_NUM {
                scan_num_1_to_3_ascii(bytes, i)
            } else if c0 != 0 {
                // c0 == BIT_SPACE | BIT_RN ('\r' or '\n'): Branch 5 (\s*[\r\n]+) always wins
                let (ws_end, last_ws_start, last_rn_end) = scan_whitespace_run(bytes, i);
                resolve_ws_o200k(i, len, ws_end, last_ws_start, last_rn_end)
            } else {
                // Non-ASCII leading byte
                let (uc0, len0) = decode_non_ascii_class(bytes, i);
                if (uc0 & MASK_L) != 0 {
                    scan_o200k_from_decoded_uw(bytes, i, uc0, len0)
                } else if (uc0 & BIT_MARK) != 0 {
                    // \p{M} is in P AND in U AND in W: try P? = c0 first, then backtrack to W+ = c0
                    let i1 = i + len0;
                    if let Some(end) = try_o200k_branch1_body(bytes, i1) {
                        end
                    } else {
                        let mut end = i1;
                        if end < len && *ptr.add(end) == b'\'' {
                            end += match_contraction_ci_at_quote(bytes, end);
                        }
                        end
                    }
                } else if (uc0 & BIT_NUM) != 0 {
                    scan_num_unicode_tail(bytes, i + len0, 2)
                } else {
                    let i1 = i + len0;
                    if i1 < len {
                        let (c1, l1) = char_class_and_len(bytes, i1);
                        if (c1 & (MASK_U | MASK_W)) != 0 {
                            scan_o200k_from_decoded_uw(bytes, i1, c1, l1)
                        } else if (uc0 & BIT_PUNCT) != 0 {
                            let mut end = if (c1 & BIT_PUNCT) != 0 {
                                scan_punct_fast(bytes, i1 + l1)
                            } else {
                                i1
                            };
                            while end < len && matches!(*ptr.add(end), b'\r' | b'\n' | b'/') {
                                end += 1;
                            }
                            end
                        } else {
                            let (ws_end, last_ws_start, last_rn_end) =
                                scan_whitespace_run(bytes, i);
                            resolve_ws_o200k(i, len, ws_end, last_ws_start, last_rn_end)
                        }
                    } else {
                        len
                    }
                }
            };

            f(bytes.get_unchecked(i..end));
            i = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pretokenizer_tables::BIT_CASELESS_L;
    use fancy_regex::Regex;

    fn collect_scanner<'a>(pt: &PreTokenizer, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        pt.for_each_piece(text, |piece| {
            out.push(std::str::from_utf8(piece).expect("piece must be valid UTF-8"));
        });
        out
    }

    fn collect_fancy<'a>(re: &Regex, text: &'a str) -> Vec<&'a str> {
        re.find_iter(text).map(|m| m.unwrap().as_str()).collect()
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn test_swar_masks_exhaustive_all_256_bytes() {
        for b in 0u8..=255 {
            let w = u64::from(b);
            let non_lower = (swar_non_lower_mask(w) & 0x80) != 0;
            assert_eq!(non_lower, !b.is_ascii_lowercase(), "swar_non_lower mismatch for byte 0x{b:02X}");

            let non_letter = (swar_non_letter_mask(w) & 0x80) != 0;
            assert_eq!(non_letter, !b.is_ascii_alphabetic(), "swar_non_letter mismatch for byte 0x{b:02X}");

            // Also verify no cross-byte carry when adjacent bytes are 0xFF or 0x7F
            let w_carry = (0x7F7F_7F7F_7F7F_007Fu64) | ((b as u64) << 8);
            let non_lower2 = ((swar_non_lower_mask(w_carry) >> 8) & 0x80) != 0;
            assert_eq!(non_lower2, !b.is_ascii_lowercase());
            let non_letter2 = ((swar_non_letter_mask(w_carry) >> 8) & 0x80) != 0;
            assert_eq!(non_letter2, !b.is_ascii_alphabetic());
        }
    }

    #[test]
    fn test_exhaustive_unicode_classes_all_scalar_values() {
        let re_l = Regex::new(r"^\p{L}$").unwrap();
        let re_n = Regex::new(r"^\p{N}$").unwrap();
        let re_lu_lt = Regex::new(r"^[\p{Lu}\p{Lt}]$").unwrap();
        let re_ll = Regex::new(r"^\p{Ll}$").unwrap();
        let re_lm_lo = Regex::new(r"^[\p{Lm}\p{Lo}]$").unwrap();
        let re_m = Regex::new(r"^\p{M}$").unwrap();
        let re_s = Regex::new(r"^\s$").unwrap();
        let re_punct = Regex::new(r"^[^\s\p{L}\p{N}]$").unwrap();
        let re_u = Regex::new(r"^[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]$").unwrap();
        let re_w = Regex::new(r"^[\p{Ll}\p{Lm}\p{Lo}\p{M}]$").unwrap();
        let re_p = Regex::new(r"^[^\r\n\p{L}\p{N}]$").unwrap();

        let mut buf = [0u8; 4];
        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let s = ch.encode_utf8(&mut buf);
            let cls = unicode_class(cp);

            if cp < 128 {
                assert_eq!(ascii_class(cp as u8), cls, "ASCII LUT mismatch at U+{cp:04X}");
                assert_ne!(cls, 0, "ASCII class must be non-zero at U+{cp:04X}");
            }

            assert_eq!((cls & MASK_L) != 0, re_l.is_match(s).unwrap(), "\\p{{L}} mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_NUM) != 0, re_n.is_match(s).unwrap(), "\\p{{N}} mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_UPPER) != 0, re_lu_lt.is_match(s).unwrap(), "[\\p{{Lu}}\\p{{Lt}}] mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_LOWER) != 0, re_ll.is_match(s).unwrap(), "\\p{{Ll}} mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_CASELESS_L) != 0, re_lm_lo.is_match(s).unwrap(), "[\\p{{Lm}}\\p{{Lo}}] mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_MARK) != 0, re_m.is_match(s).unwrap(), "\\p{{M}} mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_SPACE) != 0, re_s.is_match(s).unwrap(), "\\s mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_PUNCT) != 0, re_punct.is_match(s).unwrap(), "[^\\s\\p{{L}}\\p{{N}}] mismatch at U+{cp:04X}");
            assert_eq!((cls & MASK_U) != 0, re_u.is_match(s).unwrap(), "MASK_U mismatch at U+{cp:04X}");
            assert_eq!((cls & MASK_W) != 0, re_w.is_match(s).unwrap(), "MASK_W mismatch at U+{cp:04X}");
            assert_eq!(cls.wrapping_sub(0x20) < 0x60, re_p.is_match(s).unwrap(), "P mismatch at U+{cp:04X}");
            assert_eq!((cls & BIT_RN) != 0, ch == '\r' || ch == '\n', "BIT_RN mismatch at U+{cp:04X}");
        }

        for b in 128u8..=255 {
            assert_eq!(ascii_class(b), 0, "Non-ASCII sentinel must be 0 for byte 0x{b:02X}");
        }
    }

    #[test]
    fn test_exhaustive_case_folding_contractions_all_scalar_values() {
        let re_ci_single = Regex::new(r"^(?i:[sdmt]|ll|ve|re)$").unwrap();
        let re_ci_chars = Regex::new(r"^(?i:'|s|d|m|t|l|v|e|r)$").unwrap();
        let mut buf = [0u8; 4];

        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let s = ch.encode_utf8(&mut buf);
            if re_ci_chars.is_match(s).unwrap() {
                assert!(
                    matches!(
                        ch,
                        '\'' | 's' | 'S' | '\u{017F}'
                            | 'd' | 'D'
                            | 'm' | 'M'
                            | 't' | 'T'
                            | 'l' | 'L'
                            | 'v' | 'V'
                            | 'e' | 'E'
                            | 'r' | 'R'
                    ),
                    "Unexpected case-folded char U+{cp:04X} ({ch:?})"
                );
            }
            let with_quote = format!("'{s}");
            let expected = re_ci_single.is_match(s).unwrap();
            let got = unsafe { match_contraction_ci_at_quote(with_quote.as_bytes(), 0) != 0 };
            assert_eq!(got, expected, "Contraction mismatch for U+{cp:04X} ({ch:?})");
        }
    }

    #[test]
    fn test_handcrafted_edge_cases_all_patterns() {
        let patterns = [
            R50K_PAT,
            R50K_LEGACY_PAT,
            R50K_LEGACY_PAT_2,
            CL100K_PAT,
            O200K_PAT,
        ];

        let cases: &[&str] = &[
            "",
            " ",
            "  ",
            "   ",
            "\n",
            "\r",
            "\r\n",
            "\n\r",
            "\t",
            "a",
            "A",
            "0",
            "!",
            "'",
            "hello world",
            "  hello   world  ",
            "today\n ",
            "today\n \n",
            "today\n  \n",
            "today\n  ",
            "today\n  x",
            "today\r\n  ",
            "today\r\n \r\n ",
            " \u{0085}0",
            " \u{0085}a",
            " \u{0085} ",
            "\u{00A0}a",
            " \u{00A0}a",
            " \u{00A0}0",
            "\u{3000}\u{3000}a",
            "\u{3000}\n\u{3000}",
            "\ta",
            "\t a",
            "\t\na",
            "\n\ta",
            "rer",
            "'rer",
            "'s",
            "'S",
            "'\u{017F}",
            "'\u{017F}a",
            "a'\u{017F}b",
            "A'\u{017F}",
            "'t'm'd'll've're's",
            "'T'M'D'LL'VE'RE'S",
            "'Ll'vE'Re'rE",
            "'la",
            "''s",
            " 's",
            " 'S",
            " 'a",
            "'A",
            "'A's",
            "'s't",
            "it's It's IT'S IT's it'S",
            "don't DON'T we're WE'RE we've I'm I'll I'd",
            "中A",
            "A中",
            "A中B",
            "中Aa",
            "中A中",
            "中文's",
            "中文'S",
            "中文'\u{017F}",
            "中文A",
            "A中B's",
            "A中B中C",
            "ABC's",
            " ABC's",
            "HTMLParser's",
            "USA!",
            "\u{0301}",
            "\u{0301}A",
            "\u{0301}a",
            "\u{0301}!",
            "\u{0301} ",
            "\u{0301}\n",
            "\u{0301}'s",
            "\u{0301}'\u{017F}",
            "\u{0301}A's",
            "\u{0301}\u{0302}A",
            "\u{0301}A\u{0302}",
            "\u{0301}A\u{0302}B",
            "\u{0301}A\u{0302}'s",
            "\u{0301}A\u{0302}B's",
            " \u{0301}",
            " \u{0301}!",
            " \u{0301}A",
            " \u{0301}a",
            "!\u{0301}",
            "!\u{0301}A",
            "\n\u{0301}",
            "\u{0301}中A",
            "ǅa",
            "ǅA",
            "ǅ",
            "ʰA",
            "Aʰ",
            "AʰB",
            "Aʰa",
            "!\n/",
            "!\r\n///",
            " !\n/\r/",
            "!\n/a",
            "//a",
            "/a",
            "///\n///",
            "0",
            "12",
            "123",
            "1234",
            "1234567",
            " 123",
            " 1234",
            "٢٣٤٥",
            "ⅣⅤⅥⅦ",
            "½⅓¼⅕",
            "0٢3",
            "01٢3",
            "😀a",
            "😀A",
            "😀!",
            " 😀!",
            "😀\n/",
            "abcdefghij1234567890ABCDEFGHIJ",
            "abcdefgh\u{00E9}ijklmnop",
            "请考试我的软件！12345",
            "café naïve résumé 日本語 한국어 العربية עברית Ελληνικά Кириллица",
        ];

        for pat in patterns {
            let re = Regex::new(pat).unwrap();
            let pt = PreTokenizer::new(pat, 1).unwrap();
            assert!(!matches!(pt, PreTokenizer::Fallback(_)));
            for &s in cases {
                let expected = collect_fancy(&re, s);
                let got = collect_scanner(&pt, s);
                assert_eq!(got, expected, "Mismatch for pattern={pat:?} input={s:?}");
            }
        }
    }

    #[test]
    fn test_exhaustive_3char_and_4char_tricky_alphabets() {
        let alphabet3: &[char] = &[
            '\'', 's', 'S', '\u{017F}', 'r', 'e', ' ', '\t', '\r', '\n',
            '\u{0085}', '\u{3000}', '/', '!', '0', 'a', 'A', 'é', 'É',
            'ǅ', 'ʰ', '中', '\u{0301}', '٢', '😀',
        ];

        let patterns = [
            ("r50k", R50K_PAT),
            ("r50k_legacy", R50K_LEGACY_PAT),
            ("cl100k", CL100K_PAT),
            ("o200k", O200K_PAT),
        ];

        let compiled: Vec<_> = patterns
            .iter()
            .map(|&(name, pat)| (name, Regex::new(pat).unwrap(), PreTokenizer::new(pat, 1).unwrap()))
            .collect();

        let mut s = String::with_capacity(16);
        for &c0 in alphabet3 {
            s.clear();
            s.push(c0);
            for (name, re, pt) in &compiled {
                assert_eq!(collect_scanner(pt, &s), collect_fancy(re, &s), "{name} 1-char {s:?}");
            }
            for &c1 in alphabet3 {
                s.clear();
                s.push(c0);
                s.push(c1);
                for (name, re, pt) in &compiled {
                    assert_eq!(collect_scanner(pt, &s), collect_fancy(re, &s), "{name} 2-char {s:?}");
                }
            }
        }

        // All 25^3 = 15,625 3-char strings
        for &c0 in alphabet3 {
            for &c1 in alphabet3 {
                for &c2 in alphabet3 {
                    s.clear();
                    s.push(c0);
                    s.push(c1);
                    s.push(c2);
                    for (name, re, pt) in &compiled {
                        assert_eq!(collect_scanner(pt, &s), collect_fancy(re, &s), "{name} 3-char {s:?}");
                    }
                }
            }
        }

        // Exhaustive 14^4 = 38,416 4-char strings targeting contraction, whitespace, Lo/M overlap & SWAR boundaries
        let alphabet4: &[char] = &[
            '\'', 's', '\u{017F}', 'r', 'e', ' ', '\n', '/', '!', '0', 'a', 'A', '中', '\u{0301}',
        ];
        for &c0 in alphabet4 {
            for &c1 in alphabet4 {
                for &c2 in alphabet4 {
                    for &c3 in alphabet4 {
                        s.clear();
                        s.push(c0);
                        s.push(c1);
                        s.push(c2);
                        s.push(c3);
                        for (name, re, pt) in &compiled[..4] {
                            if *name == "r50k_legacy" {
                                continue;
                            }
                            assert_eq!(collect_scanner(pt, &s), collect_fancy(re, &s), "{name} 4-char {s:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_differential_random_fuzz_25k_strings() {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        let tricky_alphabet: &[char] = &[
            '\'', 's', 'S', '\u{017F}', 'd', 'D', 'm', 'M', 't', 'T', 'l', 'L', 'v', 'V',
            'e', 'E', 'r', 'R', 'a', 'z', 'A', 'Z', '0', '9', ' ', '\t', '\x0b', '\x0c',
            '\r', '\n', '/', '!', '.', ',', '-', '_', '"', '\\',
            '\u{0085}', '\u{00A0}', '\u{1680}', '\u{2000}', '\u{2028}', '\u{202F}', '\u{3000}',
            'é', 'É', 'ß', 'Д', 'д', 'Ω', 'ω', 'ǅ', 'ǲ', 'ʰ', '々', '中', '文', 'あ', '한',
            'ا', 'א', '\u{0301}', '\u{0308}', '\u{0903}', '\u{20DD}', '\u{E0100}',
            '٢', 'Ⅳ', '½', '①', '😀', '🚀', '§', '©', '\u{200D}', '\0',
        ];

        let patterns = [
            ("r50k", R50K_PAT),
            ("cl100k", CL100K_PAT),
            ("o200k", O200K_PAT),
        ];
        let compiled: Vec<_> = patterns
            .iter()
            .map(|&(name, pat)| (name, Regex::new(pat).unwrap(), PreTokenizer::new(pat, 1).unwrap()))
            .collect();

        let mut s = String::new();
        for trial in 0..25_000usize {
            s.clear();
            let mode = trial % 4;
            let len = (next_u64() % 48) as usize + 1;
            match mode {
                0 => {
                    for _ in 0..len {
                        let idx = (next_u64() as usize) % tricky_alphabet.len();
                        s.push(tricky_alphabet[idx]);
                    }
                }
                1 => {
                    for _ in 0..len {
                        let b = (next_u64() % 128) as u8;
                        s.push(b as char);
                    }
                }
                2 => {
                    for _ in 0..len {
                        loop {
                            let r = next_u64();
                            let cp = if (r & 3) == 0 {
                                ((r >> 2) % 0x110000) as u32
                            } else {
                                ((r >> 2) % 0x10000) as u32
                            };
                            if let Some(ch) = char::from_u32(cp) {
                                s.push(ch);
                                break;
                            }
                        }
                    }
                }
                _ => {
                    for _ in 0..len {
                        let r = next_u64() % 100;
                        if r < 25 {
                            s.push(' ');
                        } else if r < 35 {
                            s.push(if r % 2 == 0 { '\n' } else { '\r' });
                        } else if r < 60 {
                            s.push((b'a' + (next_u64() % 26) as u8) as char);
                        } else if r < 75 {
                            s.push((b'A' + (next_u64() % 26) as u8) as char);
                        } else {
                            let idx = (next_u64() as usize) % tricky_alphabet.len();
                            s.push(tricky_alphabet[idx]);
                        }
                    }
                }
            }

            for (name, re, pt) in &compiled {
                assert_eq!(
                    collect_scanner(pt, &s),
                    collect_fancy(re, &s),
                    "Fuzz mismatch trial={trial} mode={mode} {name} input={s:?}"
                );
            }
        }
    }

    #[test]
    fn test_fallback_custom_and_invalid_patterns() {
        let custom = PreTokenizer::new(r"[a-z]+|[0-9]+|\s+|.", 4).unwrap();
        assert!(matches!(custom, PreTokenizer::Fallback(_)));
        let pieces = collect_scanner(&custom, "abc 123!");
        assert_eq!(pieces, vec!["abc", " ", "123", "!"]);

        assert!(PreTokenizer::new(r"[unclosed", 4).is_err());
    }
}
