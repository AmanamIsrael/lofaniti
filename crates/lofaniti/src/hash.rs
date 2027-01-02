//! One fast byte hash for the word tables and for the model's features.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

const K1: u64 = 0x9E37_79B9_7F4A_7C15;
const K2: u64 = 0xBF58_476D_1CE4_E5B9;
const K3: u64 = 0x94D0_49BB_1331_11EB;

#[inline(always)]
pub(crate) fn start(seed: u64) -> u64 {
    0x517C_C1B7_2722_0A95 ^ seed
}

#[inline(always)]
pub(crate) fn step(h: u64, b: u8) -> u64 {
    (h ^ b as u64).wrapping_mul(K1)
}

#[inline(always)]
pub(crate) fn finish(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(K2);
    h ^ (h >> 29)
}

/// Combine two hashes in order. `gap` separates neighbours from words with one word between them.
#[inline(always)]
pub(crate) fn pair(first: u64, second: u64, gap: bool) -> u64 {
    finish(first ^ second.wrapping_mul(if gap { K3 } else { K1 }))
}

#[derive(Clone, Copy)]
pub(crate) struct ByteHasher(u64);

impl Default for ByteHasher {
    fn default() -> Self {
        Self(start(0))
    }
}

impl Hasher for ByteHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0 = bytes.iter().fold(self.0, |h, &b| step(h, b));
    }

    fn write_usize(&mut self, n: usize) {
        self.0 = step(self.0, n as u8);
    }

    fn finish(&self) -> u64 {
        finish(self.0)
    }
}

pub(crate) type ByteMap<K, V> = HashMap<K, V, BuildHasherDefault<ByteHasher>>;
