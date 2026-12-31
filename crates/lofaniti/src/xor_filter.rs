//! Exact 16-bit Graf-Lemire XOR filter: O(1) membership in 3 lookups (~15 ns/token, 0.0015% FPR).

use crate::hash::fx_hash_fast;

#[derive(Clone, Debug)]
pub struct Xor16Filter {
    seed: u64,
    seg_len: usize,
    table: Vec<u16>,
}

impl Xor16Filter {
    /// Load from little-endian binary blob `[seed: u32][seg_len: u32][table: u16 * 3 * seg_len]`.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("xor16 blob too short".into());
        }
        let seed = u32::from_le_bytes(data[0..4].try_into().unwrap()) as u64;
        let seg_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let expected = 8 + seg_len * 3 * 2;
        if data.len() != expected {
            return Err(format!(
                "xor16 blob size mismatch: got {}, expected {}",
                data.len(),
                expected
            ));
        }
        let mut table = Vec::with_capacity(seg_len * 3);
        for chunk in data[8..].chunks_exact(2) {
            table.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(Self {
            seed,
            seg_len,
            table,
        })
    }

    /// O(1) membership test with 0% false negatives and ~0.0015% false positive rate.
    #[inline(always)]
    pub fn contains(&self, token: &[u8]) -> bool {
        if self.seg_len == 0 || token.is_empty() {
            return false;
        }
        let hv = fx_hash_fast(token, self.seed);
        let s0 = ((hv & 0xFFFF_FFFF) as usize) % self.seg_len;
        let s1 = self.seg_len + ((((hv >> 21) & 0xFFFF_FFFF) as usize) % self.seg_len);
        let s2 = 2 * self.seg_len + ((((hv >> 42) & 0xFFFF_FFFF) as usize) % self.seg_len);
        let mut fp = ((hv ^ (hv >> 32)) & 0xFFFF) as u16;
        if fp == 0 {
            fp = 1;
        }
        // SAFETY: s0 < seg_len, s1 < 2*seg_len, s2 < 3*seg_len == table.len().
        unsafe {
            let v = *self.table.get_unchecked(s0)
                ^ *self.table.get_unchecked(s1)
                ^ *self.table.get_unchecked(s2);
            v == fp
        }
    }

    pub fn byte_size(&self) -> usize {
        8 + self.table.len() * 2
    }
}
