# Changelog

All notable changes to `lofaniti` are recorded in this file.

## [0.1.0] - Unreleased

### Added

- **Core Rust moderation engine (`lofaniti`)**: microsecond CPU moderation for Nigerian Pidgin, English, and 18 other languages with embedded 2.1 MB weights (`embed-weights` default feature) or external directory loading (`Moderator::from_dir`).
- **Normalizer and Tier 0 evasion engine**: Unicode confusables, invisible characters, accents, numeric HTML entities, CamelCase hashtags, leetspeak, spaced letters, stretched repeats, masked words, phonetic skeletons, benign context guards, reported-speech flagging, and opaque hex-color/URL-ID exemptions.
- **Tier 1 linear model and language router**: 2.1 million signed-square-root 8-bit weights over words, word pairs, skip-1 bigrams, and char-aligned per-script within-word n-grams, with char-aligned multi-scale sliding windows (192 / 128 / 96 characters) for long messages.
- **Per-tenant policy controls**: `strict`, `balanced`, and `permissive` presets, custom allowlists and blocklists, threshold validation, and optional `serde` serialization support.
- **HTTP server (`lofaniti-server`)**: Axum/Hyper HTTP/1.1 service with `/v1/check`, `/v1/batch`, interactive playground (`/`), `/health`, Prometheus `/metrics`, `/openapi.json`, fail-closed parsing, connection/header/body limits, and cross-platform graceful shutdown.
- **C ABI library (`lofaniti-ffi`)**: static and dynamic library (`liblofaniti`) with `lofaniti.h` supporting presets, custom configs and lists, external weight directories, zero-allocation checks, matched-term retrieval, and panic-safe entrypoints.
- **CLI tool (`lofaniti-cli`)**: single-message JSON check, single- and multi-core latency/throughput benchmarks, and training/evaluation helpers.
- **Reproducible training, benchmark, and release automation**: `scripts/train.py`, `bench/bench.py` (20-language corpus, Jigsaw, SIB-200, AfriSenti, MasakhaNEWS, MASSIVE, HateCheck, Multi-HateCheck, long messages, opaque IDs, and scenarios), CI workflow, and tag-based multi-arch Docker and binary release workflow.
