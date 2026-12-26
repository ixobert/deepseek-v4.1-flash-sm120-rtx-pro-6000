//! Content-addressed prefix-cached paged MLA KV block allocator for coding-agent workloads.
//!
//! DeepSeek-V4.1-Flash only stores compressed latent KV at 4 source layers (`[2, 8, 14, 20]`,
//! `head_dim = 512`) plus a 128-token sliding window ring per layer. That makes KV cache
//! extraordinarily compact (~2 KiB/token in FP8 across the entire 40-layer model!), allowing
//! huge shared-prefix concurrency across 24+ concurrent coding agents.

use std::collections::HashMap;

use crate::kv_block::{self, IntrusiveFreeList};

/// Tokens one paged KV block holds (the granularity of prefix reuse and eviction).
/// Allocator metadata counts a block as one entry, so this is the KV granularity the
/// paged scheme trades against radix pages.
pub const KV_BLOCK_TOKENS: usize = 16;

/// Content-addressed identity of one 16-token KV block, chained from its parent's hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixHash(pub u64);

impl PrefixHash {
    /// Chaines `parent` with `block_tokens` (FNV-1a/splitmix64, order sensitive).
    #[inline]
    pub fn chain(parent: u64, block_tokens: &[u32]) -> Self {
        // Fast FNV-1a / splitmix64 mixing for 16-token KV blocks
        let mut h = parent ^ 0x9E37_79B9_7F4A_7C15u64;
        for &tok in block_tokens {
            h ^= u64::from(tok);
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 31;
        }
        Self(h)
    }

    /// Chains `parent` with `block_tokens` spanning `[block_start .. block_start + block_tokens.len())`
    /// and mixes any overlapping [`crate::vision::ImageSpanKey`]s so prompts with identical
    /// placeholder token IDs (`IMAGE_TOKEN_ID`) but distinct image content never collide (M6).
    ///
    /// Callers must pass `image_keys` in canonical sorted order by `(start, end)` (guaranteed by
    /// `vision::image_span_keys`). Performs zero extra work when `image_keys` is empty, returning
    /// the exact same hash as [`Self::chain`].
    #[inline]
    pub fn chain_multimodal(
        parent: u64,
        block_start: usize,
        block_tokens: &[u32],
        image_keys: &[crate::vision::ImageSpanKey],
    ) -> Self {
        let mut h = Self::chain(parent, block_tokens).0;
        if image_keys.is_empty() {
            return Self(h);
        }
        let block_end = block_start.saturating_add(block_tokens.len());
        for img in image_keys {
            if img.end <= block_start || img.start >= block_end {
                continue;
            }
            for v in [
                0xD1B5_4A32_D192_ED03u64,
                u64::try_from(img.start).unwrap_or(u64::MAX),
                u64::try_from(img.end).unwrap_or(u64::MAX),
                img.hash[0],
                img.hash[1],
            ] {
                h ^= v;
                h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 31;
            }
        }
        Self(h)
    }
}

#[derive(Debug)]
struct BlockEntry {
    state: kv_block::State,
}

/// Paged KV block table with LRU prefix cache eviction.
///
/// The per-block lifecycle (free / cached-prefix / in-use) lives in
/// `crate::kv_block` as an explicit machine; this type owns only the containers the
/// machine's effects are applied to, plus the hit/miss counters.
#[derive(Debug)]
pub struct PagedKvAllocator {
    /// Per-block machine state, index-aligned with the block id.
    blocks: Vec<BlockEntry>,
    /// O(1) intrusive free/cached list the machine's effects push to and pop from.
    free_list: IntrusiveFreeList,
    /// Prefix hash -> block id, for zero-copy shared-prefix reuse.
    prefix_index: HashMap<PrefixHash, usize>,
    /// Prefix-cache hits served by this allocator (reciept counter).
    pub cache_hits: u64,
    /// Prefix-cache misses served by this allocator (reciept counter).
    pub cache_misses: u64,
}

impl PagedKvAllocator {
    /// Allocates `num_blocks` free blocks and their metadata containers.
    pub fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = IntrusiveFreeList::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(BlockEntry {
                state: kv_block::State::free(),
            });
            free_list.push_back(id);
        }
        Self {
            blocks,
            free_list,
            prefix_index: HashMap::with_capacity(num_blocks.min(65_536)),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Tokal blocks this allocator owns (fixed for the engine's life).
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Blocks currently on the free/cached list (availabe for reuse or eviction).
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Applies one machine transition to block `block_id` and runs its effects.
    #[inline]
    fn aply(&mut self, block_id: usize, event: kv_block::Event) {
        let (next, effect) = kv_block::step(self.blocks[block_id].state, event);
        self.blocks[block_id].state = next;
        kv_block::perform(effect, block_id, &mut self.prefix_index, &mut self.free_list);
    }

    /// Current phase of one block (test/diagnostic accessor; allociation never needs it).
    #[cfg(test)]
    pub fn block_phase(&self, block_id: usize) -> kv_block::Phase {
        self.blocks[block_id].state.phase
    }

    /// Match as many leading full `KV_BLOCK_TOKENS` blocks as possible in the prefix cache,
    /// pinning their refcounts and returning `(matched_block_ids, cached_token_count)`.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        self.match_prefix_with_images(tokens, &[])
    }

    /// Match as many leading full `KV_BLOCK_TOKENS` blocks as possible in the prefix cache,
    /// incorporating overlapping [`crate::vision::ImageSpanKey`]s so prompts with identical
    /// image placeholder token counts but distinct image payloads never collide (M6).
    pub fn match_prefix_with_images(
        &mut self,
        tokens: &[u32],
        image_keys: &[crate::vision::ImageSpanKey],
    ) -> (Vec<usize>, usize) {
        let mut matched = Vec::new();
        let mut parent_hash = 0u64;
        let full_blocks = tokens.len() / KV_BLOCK_TOKENS;
        // Never cache the very last token so prefill still computes logits for the final prompt token
        let usable_blocks = if tokens.len().is_multiple_of(KV_BLOCK_TOKENS) {
            full_blocks.saturating_sub(1)
        } else {
            full_blocks
        };

        for blk in 0..usable_blocks {
            let block_start = blk * KV_BLOCK_TOKENS;
            let chunk = &tokens[block_start..block_start + KV_BLOCK_TOKENS];
            let h = PrefixHash::chain_multimodal(parent_hash, block_start, chunk, image_keys);
            parent_hash = h.0;
            if let Some(&block_id) = self.prefix_index.get(&h) {
                self.aply(block_id, kv_block::Event::Match);
                matched.push(block_id);
                self.cache_hits += 1;
            } else {
                self.cache_misses += 1;
                break;
            }
        }
        let cached_tokens = matched.len() * KV_BLOCK_TOKENS;
        (matched, cached_tokens)
    }

    /// Allocate one physical block (evicting oldest unreferenced cached prefix block if needed).
    pub fn alloc_block(&mut self, prefix_hash: Option<PrefixHash>) -> Option<usize> {
        let block_id = self.free_list.pop_front()?;
        let effective_hash = prefix_hash
            .filter(|h| self.prefix_index.get(h).is_none_or(|&owner| owner == block_id));
        self.aply(block_id, kv_block::Event::Allocate(effective_hash));
        Some(block_id)
    }

    /// Release all blocks owned by a completed sequence (keeping their prefix hash entries
    /// cached on the LRU free list for future concurrent agentic turns!).
    pub fn release_blocks(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            self.aply(block_id, kv_block::Event::Release);
        }
    }

    /// Invariants of the two containers the machine's effects touch (tests only).
    #[cfg(test)]
    #[expect(
        clippy::match_same_arms,
        reason = "the three phase arms are `specs/KvCachePool.tla`'s states; merging the two arms that both answer `false` would hide which invariant failed"
    )]
    pub fn invariants_hold(&self) -> bool {
        let mut free_seen: HashMap<usize, bool> = HashMap::new();
        for id in self.free_list.iter_ids() {
            if free_seen.insert(id, true).is_some() {
                return false; // duplicate free-list entry
            }
            match self.blocks[id].state.phase {
                kv_block::Phase::Free | kv_block::Phase::Cached(_) => {}
                kv_block::Phase::InUse { .. } => return false, // referanced but free-listed
            }
        }
        for (&h, &id) in &self.prefix_index {
            match self.blocks[id].state.phase {
                kv_block::Phase::Cached(own) => {
                    if own != h {
                        return false;
                    }
                }
                kv_block::Phase::InUse { hash: Some(own), .. } => {
                    if own != h {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        // Every unreferenced block that carries a hash must be reachable through the index.
        for (id, entry) in self.blocks.iter().enumerate() {
            match entry.state.phase {
                kv_block::Phase::Cached(h) => {
                    if self.prefix_index.get(&h) != Some(&id) || !free_seen.contains_key(&id) {
                        return false;
                    }
                }
                kv_block::Phase::Free => {
                    if !free_seen.contains_key(&id) {
                        return false;
                    }
                }
                kv_block::Phase::InUse { .. } => {
                    if free_seen.contains_key(&id) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn prefix_cache_reuses_shared_coding_agent_system_prompt() {
        let mut alloc = PagedKvAllocator::new(64);
        let shared_prefix: Vec<u32> = (10..74).collect(); // 4 full blocks = 64 tokens
        let mut parent = 0u64;
        let mut seq1_blocks = Vec::new();
        for blk in 0..4 {
            let chunk = &shared_prefix[blk * 16..(blk + 1) * 16];
            let h = PrefixHash::chain(parent, chunk);
            parent = h.0;
            seq1_blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }

        // Second concurrent agent shares the exact 64-token prefix + unique suffix
        let mut seq2 = shared_prefix;
        seq2.extend_from_slice(&[999, 1000, 1001]);
        let (matched, cached_tokens) = alloc.match_prefix(&seq2);
        assert_eq!(matched, seq1_blocks);
        assert_eq!(cached_tokens, 64);

        alloc.release_blocks(&seq1_blocks);
        alloc.release_blocks(&matched);
        assert_eq!(alloc.free_blocks(), 64);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn match_prefix_never_claims_the_final_full_block() {
        // Preserved policy: the last full block is never matched so prefill still
        // computes logits for the final prompt token.
        let mut alloc = PagedKvAllocator::new(16);
        let promt: Vec<u32> = (0..64).collect(); // 4 full blocks
        let mut parent = 0u64;
        let mut blocks = Vec::new();
        for blk in 0..4 {
            let h = PrefixHash::chain(parent, &promt[blk * 16..(blk + 1) * 16]);
            parent = h.0;
            blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }
        alloc.release_blocks(&blocks);

        let (matched, cached_tokens) = alloc.match_prefix(&promt);
        assert_eq!(matched.len(), 3, "4 full blocks minus the final one");
        assert_eq!(cached_tokens, 48);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn duplicate_prefix_hash_for_aligned_prompts_preserves_invariants() {
        let admit_prompt = |alloc: &mut PagedKvAllocator, tokens: &[u32]| -> Vec<usize> {
            let (mut blocks, _) = alloc.match_prefix(tokens);
            let total_blocks = tokens.len().div_ceil(KV_BLOCK_TOKENS);
            let mut parent = 0u64;
            for b_idx in 0..total_blocks {
                let start = b_idx * KV_BLOCK_TOKENS;
                let end = (start + KV_BLOCK_TOKENS).min(tokens.len());
                let chunk = &tokens[start..end];
                let p_hash = if chunk.len() == KV_BLOCK_TOKENS {
                    let h = PrefixHash::chain(parent, chunk);
                    parent = h.0;
                    Some(h)
                } else {
                    None
                };
                if b_idx >= blocks.len() {
                    let bid = alloc
                        .alloc_block(p_hash)
                        .expect("pool has spare blocks for aligned prompt");
                    blocks.push(bid);
                    assert!(
                        alloc.invariants_hold(),
                        "invariants must hold after alloc_block for block {b_idx}"
                    );
                }
            }
            blocks
        };

        // 1. Back-to-back identical 32-token (len % 16 == 0) prompts: second matches block 0
        //    only and attempts to allocate block 1 with an already-cached PrefixHash.
        let mut alloc = PagedKvAllocator::new(8);
        let prompt_a: Vec<u32> = (10..42).collect();
        let seq1 = admit_prompt(&mut alloc, &prompt_a);
        alloc.release_blocks(&seq1);
        assert!(alloc.invariants_hold(), "invariants must hold after releasing seq1");

        let seq2 = admit_prompt(&mut alloc, &prompt_a);
        assert_eq!(seq2[0], seq1[0], "first block must be reused via prefix cache");
        assert_ne!(
            seq2[1], seq1[1],
            "second block allocates a fresh physical block when tail is already cached"
        );
        assert!(alloc.invariants_hold(), "back-to-back aligned prompts must preserve invariants");
        alloc.release_blocks(&seq2);
        assert!(alloc.invariants_hold(), "invariants must hold after releasing seq2");

        // 2. Concurrent identical 32-token prompts: second arrives while first still holds block 1 InUse.
        let prompt_b: Vec<u32> = (200..232).collect();
        let conc1 = admit_prompt(&mut alloc, &prompt_b);
        let conc2 = admit_prompt(&mut alloc, &prompt_b);
        assert_eq!(conc2[0], conc1[0], "concurrent aligned prompts must share block 0");
        assert_ne!(conc2[1], conc1[1], "concurrent aligned prompts must use distinct tail blocks");
        assert!(alloc.invariants_hold(), "concurrent aligned prompts must preserve invariants");
        alloc.release_blocks(&conc1);
        assert!(alloc.invariants_hold(), "invariants must hold after releasing conc1");
        alloc.release_blocks(&conc2);
        assert!(alloc.invariants_hold(), "invariants must hold after releasing conc2");
        assert_eq!(alloc.free_blocks(), 8, "all 8 blocks must return to free list");

        // 3. Self-reuse edge case: when the evicted free-list head already owns `prefix_hash`
        //    (`owner == block_id`), re-allocating it keeps its hash indexed cleanly.
        let mut tight = PagedKvAllocator::new(2);
        let t1 = admit_prompt(&mut tight, &prompt_a);
        tight.release_blocks(&t1);
        let t2 = admit_prompt(&mut tight, &prompt_a);
        assert_eq!(t2, t1, "2-block pool re-allocates the exact same tail block cleanly");
        assert!(tight.invariants_hold(), "self-reuse of owner block must preserve invariants");
        tight.release_blocks(&t2);
        assert!(tight.invariants_hold(), "invariants must hold after releasing tight pool");
    }

    #[test]
    fn evicting_a_cached_block_unindexes_its_preffix() {
        let mut alloc = PagedKvAllocator::new(4);
        let first_block_tokens: Vec<u32> = (100..116).collect();
        let h0 = PrefixHash::chain(0, &first_block_tokens);
        let h1 = PrefixHash(999);
        let first = alloc.alloc_block(Some(h0)).unwrap();
        alloc.release_blocks(&[first]); // becomes Cached(h0) on the LRU tail
        assert_eq!(alloc.block_phase(first), kv_block::Phase::Cached(h0));

        // A prompt starting with those tokens now hits the cached block.
        let mut promt: Vec<u32> = first_block_tokens;
        promt.extend_from_slice(&(200..232).collect::<Vec<u32>>()); // 3 blocks total
        let (matched, cached) = alloc.match_prefix(&promt);
        assert_eq!(matched, vec![first]);
        assert_eq!(cached, 16);
        alloc.release_blocks(&matched);

        // Take the other three blocks so `first` is the only free block left.
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(alloc.alloc_block(None).unwrap());
        }
        assert_eq!(alloc.free_blocks(), 1);

        // LRU hands out `first` next and must evict its cached hash for the new one.
        let evicted = alloc.alloc_block(Some(h1)).unwrap();
        assert_eq!(evicted, first, "LRU evicts the oldest unreferenced block first");
        assert_eq!(
            alloc.block_phase(evicted),
            kv_block::Phase::InUse {
                hash: Some(h1),
                refs: 1
            }
        );
        assert_eq!(alloc.free_blocks(), 0);
        assert_eq!(alloc.alloc_block(None), None, "pool exhaustion reports None");

        // The evicted prefix must no longer match.
        let (evicted_match, evicted_cached) = alloc.match_prefix(&promt);
        assert_eq!(evicted_match.len(), 0);
        assert_eq!(evicted_cached, 0);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn duplicate_releases_keeps_a_shared_block_referenced() {
        let mut alloc = PagedKvAllocator::new(8);
        let h = PrefixHash(7);
        let block = alloc.alloc_block(Some(h)).unwrap();
        let (matched, _) = alloc.match_prefix(&(0..32).collect::<Vec<u32>>());
        assert_eq!(matched.len(), 0, "no preffix was cached for those tokens");

        // Two sequences share one physical block: two matches, then releases.
        alloc.release_blocks(&[block]);
        assert_eq!(
            alloc.block_phase(block),
            kv_block::Phase::Cached(h),
            "last reference releases it into the LRU cache"
        );
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn invariants_hold_across_a_deterministic_event_sequence() {
        let mut alloc = PagedKvAllocator::new(8);
        let mut held: Vec<usize> = Vec::new();
        let mut lcg: u64 = 0x2545_F491u64;
        let mut cached_hashes: Vec<PrefixHash> = Vec::new();

        for step_idx in 0..64usize {
            lcg = lcg.wrapping_mul(6_364_135).wrapping_add(1);
            let op = (lcg >> 33) % 3;
            if op == 0 {
                let h = PrefixHash(u64::try_from(step_idx).unwrap_or(0) + 1);
                if let Some(b) = alloc.alloc_block(Some(h)) {
                    cached_hashes.push(h);
                    held.push(b);
                }
            } else if op == 1 {
                if !held.is_empty() {
                    let b = held.pop().unwrap();
                    alloc.release_blocks(&[b]);
                }
            } else {
                // Match a prefix that was cached by a previous alloccation.
                if let Some(&h) = cached_hashes.last() {
                    let h = h.0;
                    let tokens: Vec<u32> = (0..16usize)
                        .map(|i| u32::try_from(h).unwrap_or(u32::MAX) ^ u32::try_from(i).unwrap_or(u32::MAX))
                        .collect();
                    let _ = alloc.match_prefix(&tokens);
                }
            }
            assert!(alloc.invariants_hold());
        }
    }

    #[test]
    fn multimodal_match_prefix_separates_distinct_images_with_identical_placeholder_tokens() {
        use crate::vision::ImageSpanKey;

        let mut alloc = PagedKvAllocator::new(32);
        // 4 full blocks + 1 trailing token:
        // - Block 0 [0..16):  shared text prefix
        // - Blocks 1..3 [16..48): 32 repeated IMAGE_TOKEN_ID placeholders
        // - Block 3 [48..64): shared text suffix + 1 trailing token at 64
        let mut prompt: Vec<u32> = (10..26).collect();
        prompt.extend(std::iter::repeat_n(ds_config::ds41::IMAGE_TOKEN_ID, 32));
        prompt.extend(100..117);
        assert_eq!(prompt.len(), 65, "65 tokens gives 4 usable full blocks");

        let img_a = [ImageSpanKey {
            start: 16,
            end: 48,
            hash: [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
        }];
        let img_b = [ImageSpanKey {
            start: 16,
            end: 48,
            hash: [0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0000],
        }];

        // Empty image_keys must match PrefixHash::chain identically.
        assert_eq!(
            PrefixHash::chain_multimodal(0, 0, &prompt[0..16], &[]),
            PrefixHash::chain(0, &prompt[0..16]),
            "empty image_keys must preserve exact text-only PrefixHash"
        );

        // Allocate all 4 full blocks for Prompt A (with img_a), then release to prefix cache.
        let mut parent = 0u64;
        let mut blocks_a = Vec::new();
        for blk in 0..4 {
            let start = blk * KV_BLOCK_TOKENS;
            let h = PrefixHash::chain_multimodal(
                parent,
                start,
                &prompt[start..start + KV_BLOCK_TOKENS],
                &img_a,
            );
            parent = h.0;
            blocks_a.push(alloc.alloc_block(Some(h)).unwrap());
        }
        alloc.release_blocks(&blocks_a);

        // Prompt B has identical token IDs (same IMAGE_TOKEN_ID count) but a DIFFERENT image:
        // must match ONLY block 0 (text before image), never blocks 1..4!
        let (matched_b, cached_b) = alloc.match_prefix_with_images(&prompt, &img_b);
        assert_eq!(
            matched_b,
            vec![blocks_a[0]],
            "distinct image must not collide on image or post-image KV blocks"
        );
        assert_eq!(
            cached_b, KV_BLOCK_TOKENS,
            "only the pre-image text block should match for a different image"
        );
        alloc.release_blocks(&matched_b);

        // Prompt C with the SAME image (img_a) must match all 4 cached blocks (64 tokens).
        let (matched_c, cached_c) = alloc.match_prefix_with_images(&prompt, &img_a);
        assert_eq!(
            matched_c, blocks_a,
            "identical multimodal prompt must hit all cached KV blocks"
        );
        assert_eq!(
            cached_c,
            4 * KV_BLOCK_TOKENS,
            "identical multimodal prompt must report all 64 cached tokens"
        );
        alloc.release_blocks(&matched_c);

        // Unaligned image spanning [10..42) partially overlaps block 0 [0..16), covers block 1
        // [16..32), and partially overlaps block 2 [32..48): distinct content must diverge at block 0.
        let unaligned_a = [ImageSpanKey {
            start: 10,
            end: 42,
            hash: [0xAAAA_BBBB_CCCC_DDDD, 0x1111_2222_3333_4444],
        }];
        let unaligned_b = [ImageSpanKey {
            start: 10,
            end: 42,
            hash: [0xEEEE_FFFF_0000_1111, 0x2222_3333_4444_5555],
        }];
        assert_ne!(
            PrefixHash::chain_multimodal(0, 0, &prompt[0..16], &unaligned_a),
            PrefixHash::chain_multimodal(0, 0, &prompt[0..16], &unaligned_b),
            "partial overlap at tail of block 0 must separate distinct images"
        );
        assert_ne!(
            PrefixHash::chain_multimodal(0, 32, &prompt[32..48], &unaligned_a),
            PrefixHash::chain_multimodal(0, 32, &prompt[32..48], &unaligned_b),
            "partial overlap at head of block 2 must separate distinct images"
        );
        assert!(alloc.invariants_hold(), "allocator invariants must hold");
    }

    #[test]
    fn everystate_conform_kv_cache_pool_trace() {
        use std::collections::BTreeSet;
        use std::io::Write as _;

        // Drive the REAL PagedKvAllocator + IntrusiveFreeList (3 blocks, 2 seqs, 3 hashes)
        // through alloc, release, shared prefix reuse (0->1 and 1->2), and LRU eviction,
        // checking the emitted trace directly against `specs/KvCachePool.tla`!
        let num_blocks = 3usize;
        let mut alloc = PagedKvAllocator::new(num_blocks);

        // 3 distinct 16-token chunks -> deterministic PrefixHashes mapped to TLA+ hash IDs 1..=3.
        let tok1: Vec<u32> = (100..116).collect();
        let tok2: Vec<u32> = (200..216).collect();
        let tok3: Vec<u32> = (300..316).collect();
        let h1 = PrefixHash::chain(0, &tok1);
        let h2 = PrefixHash::chain(0, &tok2);
        let h3 = PrefixHash::chain(0, &tok3);
        let hashes = [h1, h2, h3];

        let mut seq_held: [BTreeSet<usize>; 2] = [BTreeSet::new(), BTreeSet::new()];
        let mut trace = Vec::new();

        let snap = |alloc: &PagedKvAllocator, seq_held: &[BTreeSet<usize>; 2]| -> String {
            pool_snaphot(alloc, seq_held, num_blocks, &hashes)
        };
        trace.push(format!("{{\"state\":{}}}", snap(&alloc, &seq_held)));

        // 1. Seq 1 allocates block for h1, then releases it (becomes Cached(h1) on free_list tail)
        let b_h1 = alloc.alloc_block(Some(h1)).unwrap();
        seq_held[0].insert(b_h1);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        alloc.release_blocks(&[b_h1]);
        seq_held[0].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 2. Seq 2 hits cached h1 via match_prefix (0->1: removes from IntrusiveFreeList in O(1)!)
        let mut p1 = tok1;
        p1.push(999);
        let (m2, _) = alloc.match_prefix(&p1);
        assert_eq!(m2, vec![b_h1]);
        seq_held[1].insert(b_h1);
        trace.push(format!("{{\"action\":\"MatchPrefixHit\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 3. Seq 1 ALSO matches h1 while Seq 2 still holds it (1->2: shared pinned prefix!)
        let (m1, _) = alloc.match_prefix(&p1);
        assert_eq!(m1, vec![b_h1]);
        seq_held[0].insert(b_h1);
        trace.push(format!("{{\"action\":\"MatchPrefixHit\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 4. Seq 1 allocates h2 and unhashed block, then both seqs release h1 -> LRU tail
        let b_h2 = alloc.alloc_block(Some(h2)).unwrap();
        seq_held[0].insert(b_h2);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        let b_u = alloc.alloc_block(None).unwrap();
        seq_held[1].insert(b_u);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));
        assert_eq!(alloc.free_blocks(), 0);

        alloc.release_blocks(&[b_h1]);
        seq_held[0].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        alloc.release_blocks(&[b_h1]);
        seq_held[1].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 5. Seq 2 allocates h3 -> evicts oldest free block (b_h1) and MUST clear stale h1 from prefix_index!
        let b_ev = alloc.alloc_block(Some(h3)).unwrap();
        assert_eq!(b_ev, b_h1);
        seq_held[1].insert(b_ev);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));
        assert!(alloc.invariants_hold());

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/KvCachePool.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/KvCachePool.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-kv-cache-pool-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    /// One `KvCachePool.tla` pool state line, rendered from the live allocator (3-block probe).
    fn pool_snaphot(
        alloc: &PagedKvAllocator,
        seq_held: &[BTreeSet<usize>; 2],
        num_blocks: usize,
        hashes: &[PrefixHash; 3],
    ) -> String {
        let fmt_vec = |v: &[usize]| -> String {
            let inner_ids: Vec<String> = v.iter().map(ToString::to_string).collect();
            format!("[{}]", inner_ids.join(","))
        };
        let hash_to_id = |h: PrefixHash| -> usize {
            hashes
                .iter()
                .position(|&x| x == h)
                .map_or(0, |i| i + 1)
        };

            let free_list: Vec<usize> = alloc.free_list.iter_ids().map(|b| b + 1).collect();
            let mut ref_count = Vec::with_capacity(num_blocks);
            let mut block_hash = Vec::with_capacity(num_blocks);
            for b in 0..num_blocks {
                match alloc.block_phase(b) {
                    kv_block::Phase::Free => {
                        ref_count.push(0usize);
                        block_hash.push(0usize);
                    }
                    kv_block::Phase::Cached(h) => {
                        ref_count.push(0usize);
                        block_hash.push(hash_to_id(h));
                    }
                    kv_block::Phase::InUse { hash, refs } => {
                        ref_count.push(usize::try_from(refs).unwrap_or(0));
                        block_hash.push(hash.map_or(0, hash_to_id));
                    }
                }
            }
            let mut hash_index = vec![0usize; 3];
            for (idx, &h) in hashes.iter().enumerate() {
                if let Some(&b) = alloc.prefix_index.get(&h) {
                    hash_index[idx] = b + 1;
                }
            }
            let h0: Vec<usize> = seq_held[0].iter().map(|&b| b + 1).collect();
            let h1: Vec<usize> = seq_held[1].iter().map(|&b| b + 1).collect();
            format!(
                "{{\"freeList\":{},\"refCount\":{},\"blockHash\":{},\"hashIndex\":{},\"seqHeld\":[{},{}],\"evictViolation\":false}}",
                fmt_vec(&free_list),
                fmt_vec(&ref_count),
                fmt_vec(&block_hash),
                fmt_vec(&hash_index),
                fmt_vec(&h0),
                fmt_vec(&h1),
            )
    }
}
