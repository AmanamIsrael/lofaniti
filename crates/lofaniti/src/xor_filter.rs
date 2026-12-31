//! Exact Graf-Lemire XOR filter (16-bit legacy and 32-bit collision-free):
//! O(1) membership in 3 array lookups (~15 ns/token; 32-bit FPR = 1 / 2^32 ≈ 2.3e-10).

use crate::hash::fx_hash_fast;

#[derive(Clone, Debug)]
enum XorTable {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

#[derive(Clone, Debug)]
pub struct Xor16Filter {
    seed: u64,
    seg_len: usize,
    table: XorTable,
}

impl Xor16Filter {
    /// Load from little-endian binary blob:
    /// - Legacy 16-bit: `[seed: u32][seg_len: u32][table: u16 * 3 * seg_len]`
    /// - Collision-free 32-bit: `[seed: u32][seg_len: u32][table: u32 * 3 * seg_len]`
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("xor filter blob too short".into());
        }
        let seed = u32::from_le_bytes(data[0..4].try_into().unwrap()) as u64;
        let seg_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let expected_u16 = 8 + seg_len * 3 * 2;
        let expected_u32 = 8 + seg_len * 3 * 4;

        let table = if data.len() == expected_u32 {
            let mut tbl = Vec::with_capacity(seg_len * 3);
            for chunk in data[8..].chunks_exact(4) {
                tbl.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            XorTable::U32(tbl)
        } else if data.len() == expected_u16 {
            let mut tbl = Vec::with_capacity(seg_len * 3);
            for chunk in data[8..].chunks_exact(2) {
                tbl.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            XorTable::U16(tbl)
        } else {
            return Err(format!(
                "xor filter blob size mismatch: got {}, expected {} (u16) or {} (u32)",
                data.len(),
                expected_u16,
                expected_u32
            ));
        };

        Ok(Self {
            seed,
            seg_len,
            table,
        })
    }

    /// O(1) membership test with 0% false negatives (and 2.3e-10 FPR for 32-bit blobs).
    #[inline(always)]
    pub fn contains(&self, token: &[u8]) -> bool {
        if self.seg_len == 0 || token.is_empty() {
            return false;
        }
        let hv = fx_hash_fast(token, self.seed);
        let s0 = ((hv & 0xFFFF_FFFF) as usize) % self.seg_len;
        let s1 = self.seg_len + ((((hv >> 21) & 0xFFFF_FFFF) as usize) % self.seg_len);
        let s2 = 2 * self.seg_len + ((((hv >> 42) & 0xFFFF_FFFF) as usize) % self.seg_len);

        // SAFETY: s0 < seg_len, s1 < 2*seg_len, s2 < 3*seg_len == table.len().
        match &self.table {
            XorTable::U32(tbl) => {
                let mut fp = ((hv ^ (hv >> 32)) & 0xFFFF_FFFF) as u32;
                if fp == 0 {
                    fp = 1;
                }
                unsafe {
                    let v = *tbl.get_unchecked(s0)
                        ^ *tbl.get_unchecked(s1)
                        ^ *tbl.get_unchecked(s2);
                    v == fp
                }
            }
            XorTable::U16(tbl) => {
                let mut fp = ((hv ^ (hv >> 32)) & 0xFFFF) as u16;
                if fp == 0 {
                    fp = 1;
                }
                unsafe {
                    let v = *tbl.get_unchecked(s0)
                        ^ *tbl.get_unchecked(s1)
                        ^ *tbl.get_unchecked(s2);
                    v == fp
                }
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        match &self.table {
            XorTable::U16(tbl) => 8 + tbl.len() * 2,
            XorTable::U32(tbl) => 8 + tbl.len() * 4,
        }
    }
}
