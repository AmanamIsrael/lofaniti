//! Hostile input: odd Unicode, very long messages, and text made to be slow.

use lofaniti::{Action, Moderator};
use std::time::{Duration, Instant};

/// A small repeatable random number generator (xorshift).
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

#[test]
fn any_text_gets_a_valid_verdict() {
    let m = Moderator::embedded().unwrap();
    let mut random = Random(0x10FA);
    // Ranges where case folding, decomposition or byte length surprise people.
    let ranges = [
        0x00..0x80,
        0x80..0x250,
        0x300..0x370,
        0x400..0x530,
        0x590..0x700,
        0x900..0x980,
        0x1E00..0x2070,
        0x2460..0x2500,
        0x3040..0x3100,
        0xAC00..0xAD00,
        0xFB00..0xFB50,
        0xFF00..0xFFF0,
        0x1D400..0x1D800,
        0x1F100..0x1F650,
        0xE0000..0xE0080,
    ];
    for _ in 0..4000 {
        let text: String = (0..random.below(60))
            .filter_map(|_| {
                let range = ranges[random.below(ranges.len())].clone();
                char::from_u32(range.start + random.below(range.len()) as u32)
            })
            .collect();
        let v = m.check(&text);
        assert!((0.0..=1.0).contains(&v.score), "{text:?}: {v:?}");
        assert_eq!(v.is_profane, v.action == Action::Block, "{text:?}: {v:?}");
    }
}

#[test]
fn abuse_after_long_padding_is_found() {
    let m = Moderator::embedded().unwrap();
    for padding in ["hello there my friend. ", "İ", "ﷺ ", "\u{200B}", "a\u{301}", "😀", "\n", "好", ". ", "x "] {
        for size in [100, 5_000, 60_000] {
            let text = padding.repeat(size / padding.len()) + " you are a fucking idiot";
            assert_eq!(m.check(&text).action, Action::Block, "{size} bytes of {padding:?}");
        }
    }
}

/// 64 KB is the largest message that the server accepts. Time must grow with length, not with its square.
#[test]
fn no_message_is_slow() {
    let m = Moderator::embedded().unwrap();
    for part in [
        "a ",
        "f ",
        "f*",
        "*",
        "f.",
        "1",
        "l1",
        "fu",
        "sh!",
        "a-",
        "he called me a ",
        "go and ",
        "bitch-",
        "ﷺ",
        "ก",
        "傻",
        "aa",
        "you ",
        "\u{301}",
    ] {
        let text = part.repeat(65_536 / part.len());
        let started = Instant::now();
        m.check(&text);
        // Under 10 ms in a release build. Tests run without optimisation, on shared machines.
        assert!(started.elapsed() < Duration::from_secs(2), "{part:?} took {:?}", started.elapsed());
    }
}
