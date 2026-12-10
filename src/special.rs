use std::collections::HashSet;

use aho_corasick::{AhoCorasick, Input, Match, MatchKind};
use rustc_hash::FxHashMap as HashMap;

use crate::{EncodeError, Rank};

/// Compact bitset over special-token pattern indices `0..num_patterns`.
/// Uses an inline `u64` (zero heap allocation) for encodings with <= 64 special tokens
/// (covering gpt2, r50k, p50k, p50k_edit, cl100k_base, o200k_base) and falls back
/// to a compact `Vec<u64>` for larger sets (e.g. o200k_harmony with 1,090 tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitSet {
    Inline(u64),
    Heap(Vec<u64>),
}

impl BitSet {
    #[inline]
    pub fn empty(num_patterns: usize) -> Self {
        if num_patterns <= 64 {
            BitSet::Inline(0)
        } else {
            BitSet::Heap(vec![0u64; num_patterns.div_ceil(64)])
        }
    }

    #[inline]
    pub fn insert(&mut self, idx: usize) {
        match self {
            BitSet::Inline(bits) => {
                debug_assert!(idx < 64);
                *bits |= 1u64 << idx;
            }
            BitSet::Heap(words) => {
                words[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        match self {
            BitSet::Inline(bits) => idx < 64 && ((*bits >> idx) & 1) != 0,
            BitSet::Heap(words) => {
                let w = idx >> 6;
                w < words.len() && ((words[w] >> (idx & 63)) & 1) != 0
            }
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        match self {
            BitSet::Inline(bits) => *bits == 0,
            BitSet::Heap(words) => words.iter().all(|&w| w == 0),
        }
    }

    pub fn is_full(&self, num_patterns: usize) -> bool {
        if num_patterns == 0 {
            return true;
        }
        match self {
            BitSet::Inline(bits) => {
                let mask = if num_patterns == 64 {
                    u64::MAX
                } else {
                    (1u64 << num_patterns) - 1
                };
                (*bits & mask) == mask
            }
            BitSet::Heap(words) => {
                let full_words = num_patterns >> 6;
                let rem = num_patterns & 63;
                if words.len() < full_words + usize::from(rem > 0) {
                    return false;
                }
                if words[..full_words].iter().any(|&w| w != u64::MAX) {
                    return false;
                }
                if rem > 0 {
                    let mask = (1u64 << rem) - 1;
                    return (words[full_words] & mask) == mask;
                }
                true
            }
        }
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn complement(&self, num_patterns: usize) -> BitSet {
        if num_patterns == 0 {
            return BitSet::Inline(0);
        }
        match self {
            BitSet::Inline(bits) => {
                let mask = if num_patterns == 64 {
                    u64::MAX
                } else {
                    (1u64 << num_patterns) - 1
                };
                BitSet::Inline((!*bits) & mask)
            }
            BitSet::Heap(words) => {
                let n_words = num_patterns.div_ceil(64);
                let mut out = vec![0u64; n_words];
                for (dst, &src) in out.iter_mut().zip(words.iter()) {
                    *dst = !src;
                }
                for dst in out.iter_mut().skip(words.len()) {
                    *dst = u64::MAX;
                }
                let rem = num_patterns & 63;
                if rem > 0 {
                    let mask = (1u64 << rem) - 1;
                    out[n_words - 1] &= mask;
                }
                BitSet::Heap(out)
            }
        }
    }
}

/// Fast-path set representation for `allowed_special` / `disallowed_special`
/// over the known special tokens of a `CoreBPE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecialSet {
    /// No special tokens selected.
    None,
    /// All known special tokens selected.
    All,
    /// Specific non-empty proper subset of special token pattern indices.
    Bits(BitSet),
}

impl SpecialSet {
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, SpecialSet::None)
    }

    #[inline]
    pub fn is_all(&self) -> bool {
        matches!(self, SpecialSet::All)
    }

    #[inline]
    pub fn contains(&self, pat_idx: usize) -> bool {
        match self {
            SpecialSet::None => false,
            SpecialSet::All => true,
            SpecialSet::Bits(bits) => bits.contains(pat_idx),
        }
    }

    /// Normalize a `BitSet` into `None`, `All`, or `Bits`.
    pub fn from_bitset(bits: BitSet, num_patterns: usize) -> Self {
        if num_patterns == 0 || bits.is_empty() {
            SpecialSet::None
        } else if bits.is_full(num_patterns) {
            SpecialSet::All
        } else {
            SpecialSet::Bits(bits)
        }
    }

    /// Return `all_special_tokens - self`.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn complement(&self, num_patterns: usize) -> Self {
        if num_patterns == 0 {
            return SpecialSet::None;
        }
        match self {
            SpecialSet::None => SpecialSet::All,
            SpecialSet::All => SpecialSet::None,
            SpecialSet::Bits(bits) => SpecialSet::from_bitset(bits.complement(num_patterns), num_patterns),
        }
    }
}

/// Error returned by `CoreBPE::encode_with_special_sets`.
#[derive(Debug, Clone)]
pub enum EncodeSpecialError {
    Regex(EncodeError),
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    Disallowed(String),
}

/// Stateless SIMD special-token matcher backed by `aho-corasick`.
///
/// Replaces the 128-clone `special_regex_tls` (`fancy_regex`) with a single shared
/// `Send + Sync` automaton using `MatchKind::LeftmostFirst` built in the exact key
/// iteration order of `special_tokens_encoder`, preserving exact upstream alternation
/// match precedence while scanning at SIMD `memchr`/`memmem`/Teddy speed.
#[derive(Clone)]
pub struct SpecialMatcher {
    patterns: Vec<String>,
    ranks: Vec<Rank>,
    pat_index: HashMap<String, usize>,
    /// LeftmostFirst automaton matching upstream `fancy_regex` alternation semantics.
    ac: Option<AhoCorasick>,
    /// Secondary Standard automaton built ONLY when `has_overlaps == true` (custom encodings
    /// with overlapping/prefix special tokens) so `find_overlapping_iter` can verify
    /// disallowed special tokens identically to upstream's separate disallowed regex pass.
    overlap_ac: Option<AhoCorasick>,
    max_pat_len: usize,
    has_overlaps: bool,
}

impl SpecialMatcher {
    pub fn new(special_tokens_encoder: &HashMap<String, Rank>) -> Self {
        let num_patterns = special_tokens_encoder.len();
        if num_patterns == 0 {
            return Self {
                patterns: Vec::new(),
                ranks: Vec::new(),
                pat_index: HashMap::default(),
                ac: None,
                overlap_ac: None,
                max_pat_len: 0,
                has_overlaps: false,
            };
        }

        let mut patterns = Vec::with_capacity(num_patterns);
        let mut ranks = Vec::with_capacity(num_patterns);
        let mut pat_index = HashMap::with_capacity_and_hasher(num_patterns, Default::default());
        let mut max_pat_len = 0usize;

        // Preserve exact iteration order of `special_tokens_encoder` so
        // `MatchKind::LeftmostFirst` resolves same-start-offset ties identically
        // to upstream `parts.join("|")` in `fancy_regex`.
        for (idx, (token, &rank)) in special_tokens_encoder.iter().enumerate() {
            max_pat_len = max_pat_len.max(token.len());
            patterns.push(token.clone());
            ranks.push(rank);
            pat_index.insert(token.clone(), idx);
        }

        let has_overlaps = detect_potential_overlaps(&patterns);

        let ac = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostFirst)
            .build(&patterns)
            .expect("failed to build LeftmostFirst Aho-Corasick automaton");

        let overlap_ac = if has_overlaps {
            Some(
                AhoCorasick::builder()
                    .match_kind(MatchKind::Standard)
                    .build(&patterns)
                    .expect("failed to build Standard Aho-Corasick automaton"),
            )
        } else {
            None
        };

        Self {
            patterns,
            ranks,
            pat_index,
            ac: Some(ac),
            overlap_ac,
            max_pat_len,
            has_overlaps,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    #[inline]
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    #[inline]
    pub fn has_overlaps(&self) -> bool {
        self.has_overlaps
    }

    #[inline]
    pub fn pattern(&self, pat_idx: usize) -> &str {
        &self.patterns[pat_idx]
    }

    #[inline]
    pub fn rank(&self, pat_idx: usize) -> Rank {
        self.ranks[pat_idx]
    }

    #[inline]
    pub fn index_of(&self, token: &str) -> Option<usize> {
        self.pat_index.get(token).copied()
    }

    /// Convert a Rust `HashSet<&str>` of allowed special tokens into a compact `SpecialSet`.
    pub fn set_from_hashset(&self, tokens: &HashSet<&str>) -> SpecialSet {
        let n = self.patterns.len();
        if n == 0 || tokens.is_empty() {
            return SpecialSet::None;
        }
        let mut bits = BitSet::empty(n);
        for &tok in tokens {
            if let Some(idx) = self.index_of(tok) {
                bits.insert(idx);
            }
        }
        SpecialSet::from_bitset(bits, n)
    }

    /// Find the next special token match at or after `start_byte` using LeftmostFirst semantics.
    #[inline]
    pub fn find_from(&self, text: &str, start_byte: usize) -> Option<Match> {
        if start_byte >= text.len() {
            return None;
        }
        let ac = self.ac.as_ref()?;
        let input = Input::new(text.as_bytes()).span(start_byte..text.len());
        ac.find(input)
    }

    /// Find the leftmost disallowed special token in `text`, if any.
    ///
    /// Returns the exact matched token string so Python can raise via
    /// `raise_disallowed_special_token(token)`.
    pub fn find_first_disallowed<'a>(
        &'a self,
        text: &str,
        disallowed: &SpecialSet,
    ) -> Option<&'a str> {
        if disallowed.is_empty() || text.is_empty() {
            return None;
        }
        let ac = self.ac.as_ref()?;

        // Fast path: all known special tokens are disallowed (default `enc.encode(text)`!).
        // A single SIMD `ac.find(text)` finds the leftmost special token in one scan.
        if disallowed.is_all() {
            return ac
                .find(text.as_bytes())
                .map(|m| self.patterns[m.pattern().as_usize()].as_str());
        }

        // Fast path: non-overlapping special tokens (all standard OpenAI encodings).
        // Every special token occurrence in `text` is disjoint, so advancing to `m.end()`
        // on non-disallowed matches visits every occurrence in exact left-to-right order.
        if !self.has_overlaps {
            let mut pos = 0;
            let bytes = text.as_bytes();
            while pos < bytes.len() {
                let input = Input::new(bytes).span(pos..bytes.len());
                match ac.find(input) {
                    Some(m) => {
                        let pid = m.pattern().as_usize();
                        if disallowed.contains(pid) {
                            return Some(self.patterns[pid].as_str());
                        }
                        // Non-overlapping tokens cannot start inside m.start()..m.end().
                        pos = m.end().max(m.start() + 1);
                    }
                    None => return None,
                }
            }
            return None;
        }

        // Overlapping custom special tokens: use `find_overlapping_iter` on the Standard
        // automaton to visit all overlapping/prefix matches, picking the leftmost start offset.
        if let Some(overlap_ac) = self.overlap_ac.as_ref() {
            let mut best: Option<(usize, usize)> = None; // (start, pat_idx)
            for m in overlap_ac.find_overlapping_iter(text.as_bytes()) {
                if let Some((best_start, _)) = best {
                    // `find_overlapping_iter` yields matches in non-decreasing `m.end()` order.
                    // Any future match has `end >= m.end()`, so `start >= end - max_pat_len`.
                    // Once `m.end() > best_start + max_pat_len`, no future match can start <= best_start.
                    if m.end() > best_start.saturating_add(self.max_pat_len) {
                        break;
                    }
                }
                let pid = m.pattern().as_usize();
                if disallowed.contains(pid) {
                    let cand = (m.start(), pid);
                    if best.is_none_or(|b| cand < b) {
                        best = Some(cand);
                    }
                }
            }
            return best.map(|(_, pid)| self.patterns[pid].as_str());
        }

        None
    }
}

/// Conservatively detect whether any two distinct patterns in `patterns` could overlap
/// (as a prefix, substring, or suffix-prefix overlap) or if any pattern can self-overlap.
///
/// Runs in O(N log N + total_pattern_bytes). Returns `false` for all 7 standard OpenAI
/// encodings (whose special tokens all start with `<|` and contain no `<` after index 0).
fn detect_potential_overlaps(patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }

    let mut first_bytes = [false; 256];
    for p in patterns {
        let bytes = p.as_bytes();
        if bytes.is_empty() {
            return true;
        }
        first_bytes[bytes[0] as usize] = true;
    }

    // If any pattern contains any pattern's first byte at index >= 1, a substring,
    // suffix-prefix, or self-overlap could occur.
    for p in patterns {
        for &b in &p.as_bytes()[1..] {
            if first_bytes[b as usize] {
                return true;
            }
        }
    }

    // Check for same-start prefix overlaps (p1 is a prefix of p2) via sorted adjacent pairs.
    let mut sorted: Vec<&str> = patterns.iter().map(|s| s.as_str()).collect();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[1].starts_with(pair[0]) {
            return true;
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_map(items: &[(&str, Rank)]) -> HashMap<String, Rank> {
        items.iter().map(|&(s, r)| (s.to_owned(), r)).collect()
    }

    #[test]
    fn test_openai_tokens_non_overlapping() {
        let cl100k = make_map(&[
            ("<|endoftext|>", 100257),
            ("<|fim_prefix|>", 100258),
            ("<|fim_middle|>", 100259),
            ("<|fim_suffix|>", 100260),
            ("<|endofprompt|>", 100276),
        ]);
        let m = SpecialMatcher::new(&cl100k);
        assert!(!m.has_overlaps());
        assert_eq!(m.len(), 5);

        let mut harmony = make_map(&[
            ("<|startoftext|>", 199998),
            ("<|endoftext|>", 199999),
            ("<|endofprompt|>", 200018),
            ("<|return|>", 200002),
            ("<|start|>", 200006),
            ("<|end|>", 200007),
        ]);
        for i in 200013..201088 {
            harmony.insert(format!("<|reserved_{i}|>"), i);
        }
        let hm = SpecialMatcher::new(&harmony);
        assert!(!hm.has_overlaps());
        assert!(hm.len() > 1000);

        // Verify BitSet::Heap operations on > 64 tokens
        let mut bs = BitSet::empty(hm.len());
        let eot_idx = hm.index_of("<|endoftext|>").unwrap();
        bs.insert(eot_idx);
        let set = SpecialSet::from_bitset(bs, hm.len());
        assert!(set.contains(eot_idx));
        let comp = set.complement(hm.len());
        assert!(!comp.contains(eot_idx));
        assert!(comp.contains(hm.index_of("<|return|>").unwrap()));
    }

    #[test]
    fn test_overlapping_tokens_detection_and_disallowed() {
        let overlap = make_map(&[
            ("<|ab|>", 1),
            ("ab|><|cd|>", 2),
            ("<|cd|>", 3),
        ]);
        let m = SpecialMatcher::new(&overlap);
        assert!(m.has_overlaps());

        let mut dis_bits = BitSet::empty(m.len());
        dis_bits.insert(m.index_of("ab|><|cd|>").unwrap());
        let dis = SpecialSet::from_bitset(dis_bits, m.len());

        // Must find "ab|><|cd|>" even though "<|ab|>" starts earlier at offset 0!
        assert_eq!(
            m.find_first_disallowed("<|ab|><|cd|>", &dis),
            Some("ab|><|cd|>")
        );
    }

    #[test]
    fn test_prefix_tokens_detection_and_disallowed() {
        let pref = make_map(&[("<|a|>", 1), ("<|a|>b", 2)]);
        let m = SpecialMatcher::new(&pref);
        assert!(m.has_overlaps());

        let mut dis_bits = BitSet::empty(m.len());
        dis_bits.insert(m.index_of("<|a|>b").unwrap());
        let dis = SpecialSet::from_bitset(dis_bits, m.len());

        assert_eq!(m.find_first_disallowed("xx<|a|>byy", &dis), Some("<|a|>b"));
        assert_eq!(m.find_first_disallowed("xx<|a|>yy", &dis), None);
    }

    #[test]
    fn test_empty_special_matcher() {
        let empty: HashMap<String, Rank> = HashMap::default();
        let m = SpecialMatcher::new(&empty);
        assert!(m.is_empty());
        assert_eq!(m.find_from("hello", 0), None);
        assert_eq!(m.find_first_disallowed("hello", &SpecialSet::All), None);
    }
}
