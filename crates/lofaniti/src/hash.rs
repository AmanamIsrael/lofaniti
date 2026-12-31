//! Bit-identical fast 64-bit hashing and bigram mixing shared with lofaniti's training pipeline.

pub const K1: u64 = 0x9E37_79B9_7F4A_7C15;
pub const K2: u64 = 0xBF58_476D_1CE4_E5B9;
pub const K3: u64 = 0x94D0_49BB_1331_11EB;

/// Ultra-fast deterministic byte hash: 1 multiply per byte + avalanche finalizer.
#[inline(always)]
pub fn fx_hash_fast(data: &[u8], seed: u64) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64 ^ seed;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(K1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(K2);
    h ^= h >> 29;
    h
}

/// 2-cycle ordered adjacent word bigram mixer (`w[i-1] -> w[i]`).
#[inline(always)]
pub fn mix_bigram(prev: u64, curr: u64) -> u64 {
    let mut h = (prev ^ curr.wrapping_mul(K1)).wrapping_mul(K2);
    h ^= h >> 29;
    h
}

/// 2-cycle ordered skip-1 word bigram mixer (`w[i-2] -> w[i]`, bridges articles like "the"/"a"/"my").
#[inline(always)]
pub fn mix_skip_bigram(prev2: u64, curr: u64) -> u64 {
    let mut h = (prev2 ^ curr.wrapping_mul(K3)).wrapping_mul(K2);
    h ^= h >> 29;
    h
}
