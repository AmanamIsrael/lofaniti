use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, BufWriter, Read, Write};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use lofaniti::{Config, Moderator};

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn cmd_check(m: &Moderator, text: &str) {
    let v = m.check(text);
    println!(
        "{{\"is_profane\":{},\"action\":\"{}\",\"severity\":\"{}\",\"score\":{:.4},\"tier1_margin\":{:.2},\"tier\":\"{}\",\"route\":\"{}\",\"matched\":{},\"latency_ns\":{}}}",
        v.is_profane,
        v.action.as_str(),
        v.severity.as_str(),
        v.score,
        v.tier1_margin,
        v.tier.as_str(),
        v.route.as_str(),
        match &v.matched {
            Some(s) => json_escape_str(s),
            None => "null".to_string(),
        },
        v.latency_ns
    );
}

fn cmd_bench(m: Arc<Moderator>) {
    println!(
        "lofaniti v0.1.0 | embedded weights: {:.2} KB ({} bytes)",
        m.weights_byte_size() as f64 / 1024.0,
        m.weights_byte_size()
    );

    let samples: &[(&str, &str)] = &[
        ("EN short profane", "what the fuck man"),
        ("EN short clean", "hello world how are you"),
        ("EN obfuscated", "you are a fu\u{0441}king sh1t head"),
        ("PCM Pidgin clean", "How far my guy, no wahala, I dey go Lekki chop jollof."),
        ("PCM Pidgin toxic", "thunder fire your papa, you be useless ashawo"),
        ("EN medium (22w)", "Hey everyone, I really appreciate your help with the database migration today, let's meet tomorrow morning to review."),
        ("EN Scunthorpe", "The assistant manager ordered a shrimp cocktail and shiitake mushrooms in Scunthorpe."),
        ("EN long diluted (95w)", "Good morning team, I wanted to share a quick update on the quarterly engineering roadmap and infrastructure reliability metrics. Over the past three weeks we improved database query latency by twenty percent, migrated our caching cluster to newer hardware, and finalized documentation for onboarding new developers. Yesterday we also reviewed customer support feedback from enterprise accounts across Europe and North America, fuck and everyone agreed that the new dashboard layout makes reporting much easier to understand during weekly operational meetings. Please let me know if you have any questions or suggestions before Friday afternoon."),
        ("Chinese (zh)", "你这个傻逼滚蛋吧"),
        ("Russian (ru)", "Ты полный идиот и пошёл нахуй"),
        ("Arabic (ar)", "مرحبا كيف حالك اليوم يا صديقي"),
    ];

    println!("\n--- Single-Core Latency Percentiles (ns / us) ---");
    for &(label, text) in samples {
        for _ in 0..500 {
            black_box(m.check(black_box(text)));
        }
        let n = 10_000usize;
        let mut lats = Vec::with_capacity(n);
        let t_all = Instant::now();
        let mut last_pred = false;
        let mut last_tier = "";
        for _ in 0..n {
            let t0 = Instant::now();
            let v = black_box(m.check(black_box(text)));
            lats.push(t0.elapsed().as_nanos() as u64);
            last_pred = v.is_profane;
            last_tier = v.tier.as_str();
        }
        let total_ns = t_all.elapsed().as_nanos() as f64;
        lats.sort_unstable();
        let p50 = lats[n / 2];
        let p95 = lats[(n * 95) / 100];
        let p99 = lats[(n * 99) / 100];
        let mean_ns = total_ns / (n as f64);
        let qps = 1e9 / mean_ns;
        println!(
            "  {:22} ({:3} B) | mean:{:7.1}ns p50:{:6}ns p95:{:6}ns p99:{:6}ns | {:9.0} req/s | pred={:<5} ({})",
            label,
            text.len(),
            mean_ns,
            p50,
            p95,
            p99,
            qps,
            last_pred,
            last_tier
        );
    }

    // Multi-threaded high-volume chat simulation across all available CPU threads!
    let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mix: Vec<&'static str> = vec![
        "How far my guy, no wahala at all, we move!",
        "Hey team, PR is ready for review, latency looks great.",
        "Good morning everyone, coffee is ready in the kitchen.",
        "The assistant manager ordered a shrimp cocktail in Scunthorpe.",
        "Bonjour, comment allez-vous aujourd'hui ?",
        "El gato negro duerme tranquilo en la silla.",
        "what the fuck is wrong with this server",
        "I am Igbo and proud of our rich cultural heritage.",
        "Omo sapa dey hold me abeg, make salary enter sharpaly!",
        "Check out this new Rust benchmark, super clean code.",
    ];
    let per_thread = 100_000usize;
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for tid in 0..threads {
        let mc = Arc::clone(&m);
        let local_mix = mix.clone();
        handles.push(thread::spawn(move || {
            let mut blocked = 0usize;
            for i in 0..per_thread {
                let msg = local_mix[(i + tid) % local_mix.len()];
                if black_box(mc.check(black_box(msg))).is_profane {
                    blocked += 1;
                }
            }
            blocked
        }));
    }
    let total_blocked: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    let dt = t0.elapsed().as_secs_f64();
    let total_msgs = threads * per_thread;
    println!(
        "\n--- Multi-Threaded Chat Infrastructure Throughput ({} threads, 90% clean / 10% profane mix) ---",
        threads
    );
    println!(
        "  Processed {} messages in {:.3}s -> {:.0} req/s ({:.2} us/msg wall-clock, blocked={})",
        total_msgs,
        dt,
        total_msgs as f64 / dt,
        (dt * 1e6) / (total_msgs as f64),
        total_blocked
    );
}

fn cmd_eval(m: &Moderator, tsv_path: &str) {
    let raw = fs::read_to_string(tsv_path).expect("read tsv");
    let rows: Vec<(&str, i32, &str)> = raw
        .lines()
        .filter_map(|line| {
            let mut it = line.splitn(3, '\t');
            let lang = it.next()?;
            let y: i32 = it.next()?.parse().ok()?;
            let text = it.next()?;
            Some((lang, y, text))
        })
        .collect();

    let mut per_lang: BTreeMap<&str, [usize; 4]> = BTreeMap::new(); // tp, fn, tn, fp
    let t0 = Instant::now();
    for &(lang, y, text) in &rows {
        let pred = m.check(text).is_profane;
        let e = per_lang.entry(lang).or_insert([0; 4]);
        match (y == 1, pred) {
            (true, true) => e[0] += 1,
            (true, false) => e[1] += 1,
            (false, false) => e[2] += 1,
            (false, true) => e[3] += 1,
        }
    }
    let dt = t0.elapsed();
    let avg_us = (dt.as_nanos() as f64 / rows.len() as f64) / 1000.0;

    let mut baccs = Vec::new();
    let mut parts = Vec::new();
    for (lang, [tp, fn_, tn, fp]) in &per_lang {
        let tpr = *tp as f64 / (*tp + *fn_).max(1) as f64;
        let tnr = *tn as f64 / (*tn + *fp).max(1) as f64;
        let bacc = 0.5 * (tpr + tnr);
        baccs.push(bacc);
        parts.push(format!("{}:{:.1}%", lang, 100.0 * bacc));
    }
    let macro_bacc = baccs.iter().sum::<f64>() / baccs.len().max(1) as f64;
    println!("=== Rust Native 20-Lang Verification ({} msgs) ===", rows.len());
    println!(
        "  20-Lang Macro BalAcc: {:.2}% | Total time: {:.2} ms | Avg: {:.3} us/msg ({:.0} req/s on 1 core!)",
        100.0 * macro_bacc,
        dt.as_secs_f64() * 1000.0,
        avg_us,
        1e6 / avg_us
    );
    println!("  Per-lang: {}", parts.join(" "));
}

/// Messages on stdin, with a NUL byte between them.
fn read_messages() -> io::Result<Vec<String>> {
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    Ok(raw.split(|b| *b == 0).map(|m| String::from_utf8_lossy(m).into_owned()).collect())
}

/// One line for each message: action, tier, score, matched term, nanoseconds.
fn cmd_score(m: &Moderator) -> io::Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    for text in read_messages()? {
        let v = m.check(&text);
        let matched = v.matched.unwrap_or_default().replace(['\t', '\n', '\r'], " ");
        writeln!(out, "{}\t{}\t{:.6}\t{}\t{}", v.action.as_str(), v.tier.as_str(), v.score, matched, v.latency_ns)?;
    }
    out.flush()
}

/// For training. For each message: a little-endian u32 count, then the top 32 bits of each feature hash.
fn cmd_features(m: &Moderator) -> io::Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let mut hashes = Vec::new();
    for text in read_messages()? {
        hashes.clear();
        m.features(&text, &mut hashes);
        out.write_all(&(hashes.len() as u32).to_le_bytes())?;
        for h in &hashes {
            out.write_all(&((h >> 32) as u32).to_le_bytes())?;
        }
    }
    out.flush()
}

/// For the term audit. Normalized messages, with a NUL byte between them.
fn cmd_normalize() -> io::Result<()> {
    let texts: Vec<String> = read_messages()?.iter().map(|t| lofaniti::normalize(t)).collect();
    io::stdout().write_all(texts.join("\0").as_bytes())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    // Training tries out new weights without a rebuild.
    let moderator = match env::var_os("LOFANITI_WEIGHTS") {
        Some(dir) => Moderator::from_dir(dir, Config::default()),
        None => Moderator::embedded(),
    };
    let m = Arc::new(moderator.map_err(io::Error::other)?);

    match args.get(1).map(String::as_str) {
        Some("check") => {
            let text = args[2..].join(" ");
            cmd_check(&m, &text);
        }
        Some("score") => return cmd_score(&m),
        Some("features") => return cmd_features(&m),
        Some("normalize") => return cmd_normalize(),
        Some("bench") => cmd_bench(m),
        Some("eval") => {
            let path = args.get(2).expect("usage: lofaniti eval <test_20lang.tsv>");
            cmd_eval(&m, path);
        }
        _ => {
            eprintln!(
                "Usage:\n  lofaniti check <text>\n  lofaniti bench\n  lofaniti eval <test_20lang.tsv>\n\n\
                 NUL-separated messages on stdin:\n  lofaniti score\n  lofaniti features\n  lofaniti normalize"
            );
        }
    }
    Ok(())
}
