# Contributing to AudioGuard-Win

A short, reproducible report is most useful. Include the Git commit, Windows build, `rustc -Vv`, the exact command, audio device mode (built-in microphone, VB-CABLE, or offline WAV), expected behavior, and observed output.

Remove personal file paths and identifiers before posting. Keep live microphone recordings, personal transcripts, credentials, and third-party model weights out of issues and pull requests.

Before proposing a code change, run the local checks from the repository root:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked --all-targets
```

For a bug fix, add a test that fails on the previous code. Keep `audio-core` dependency-free (`#![forbid(unsafe_code)]`) and keep heap allocations, blocking locks, file I/O, and model calls out of the WASAPI audio callbacks. Do not make automated tests inject keystrokes into desktop applications.
