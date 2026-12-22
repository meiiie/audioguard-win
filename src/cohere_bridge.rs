//! Persistent RAM-only OS-pipe bridge to `tools/cohere_transcribe.py --serve`.
//! Keeps Cohere Transcribe 2.0 Nano (Apache 2.0, Dec 2026) warm in RAM across F8 turns
//! without writing any microphone audio to disk and without adding external Rust crates.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

#[derive(Debug, Clone)]
pub struct CohereReply {
    pub text: String,
    pub raw_text: String,
    pub blocked_hallucination: bool,
    pub stratum: String,
    pub score: f64,
    pub threshold: f64,
    pub spg_sub: Option<f64>,
    pub wb_top5: f64,
}

pub struct CohereBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pub spg_subspace: bool,
    pub supports_partial: bool,
    pub label: &'static str,
}

fn find_script(name: &str) -> Result<PathBuf> {
    let direct = PathBuf::from("tools").join(name);
    if direct.is_file() {
        return Ok(direct);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join("tools").join(name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!("Missing tools/{name} beside project root")
}

fn spawn_python(script: &Path, lang: Option<&str>, no_guard: bool) -> Result<Child> {
    let mut args = vec![
        "-B".to_owned(),
        script.to_string_lossy().into_owned(),
        "--serve".to_owned(),
    ];
    if let Some(l) = lang {
        args.push("--lang".to_owned());
        args.push(l.to_owned());
    }
    if no_guard {
        args.push("--no-guard".to_owned());
    }
    for exe in ["py", "python"] {
        if let Ok(child) = Command::new(exe)
            .args(&args)
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
        {
            return Ok(child);
        }
    }
    bail!("Python runtime ('py' or 'python') not found for ONNX bridge")
}

impl CohereBridge {
    pub fn spawn(lang: &str, no_guard: bool) -> Result<Self> {
        ensure!(
            lang == "vi" || lang == "en",
            "Cohere Transcribe 2.0 Nano supports --lang vi or en"
        );
        Self::spawn_script("cohere_transcribe.py", Some(lang), no_guard, "Cohere 2.0")
    }

    pub fn spawn_chunkformer(lang: &str, no_guard: bool) -> Result<Self> {
        ensure!(
            lang == "vi",
            "ChunkFormer-RNNT-Large-Vie requires --lang vi"
        );
        Self::spawn_script("phase19_chunkformer.py", None, no_guard, "ChunkFormer-Vi")
    }

    pub fn spawn_auto_vi(lang: &str, no_guard: bool) -> Result<Self> {
        ensure!(lang == "vi", "Auto-Vi-Dur requires --lang vi");
        Self::spawn_script("auto_vi_server.py", None, no_guard, "Auto-Vi")
    }

    fn spawn_script(
        name: &str,
        lang: Option<&str>,
        no_guard: bool,
        label: &'static str,
    ) -> Result<Self> {
        let script = find_script(name)?;
        let mut child = spawn_python(&script, lang, no_guard)?;
        let stdin = child
            .stdin
            .take()
            .context("Missing ONNX bridge stdin pipe")?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .context("Missing ONNX bridge stdout pipe")?,
        );
        let mut bridge = Self {
            child,
            stdin,
            stdout,
            spg_subspace: false,
            supports_partial: false,
            label,
        };
        let mut line = String::new();
        let n = bridge.stdout.read_line(&mut line)?;
        ensure!(n > 0, "{} server exited during startup", bridge.label);
        let ready: Value = serde_json::from_str(&line)
            .with_context(|| format!("Invalid {} startup handshake", bridge.label))?;
        ensure!(
            ready["ready"].as_bool() == Some(true),
            "{} server not ready: {line}",
            bridge.label
        );
        bridge.spg_subspace = ready["spg_subspace"].as_bool().unwrap_or(false);
        bridge.supports_partial = ready["supports_partial"].as_bool().unwrap_or(false);
        Ok(bridge)
    }

    pub fn decode(&mut self, samples_16k: &[f32]) -> Result<CohereReply> {
        ensure!(!samples_16k.is_empty(), "Empty audio buffer");
        let n = u32::try_from(samples_16k.len()).context("Audio buffer exceeds u32")?;
        self.stdin.write_all(&n.to_le_bytes())?;
        let mut bytes = Vec::with_capacity(samples_16k.len() * 4);
        for &s in samples_16k {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.stdin.write_all(&bytes)?;
        self.stdin.flush()?;

        let mut line = String::new();
        let read = self.stdout.read_line(&mut line)?;
        ensure!(read > 0, "{} server closed unexpectedly", self.label);
        let v: Value = serde_json::from_str(&line)
            .with_context(|| format!("Invalid {} JSON response", self.label))?;
        if let Some(err) = v["error"].as_str() {
            bail!("{} error: {err}", self.label);
        }
        let guard = &v["guard"];
        Ok(CohereReply {
            text: v["text"].as_str().unwrap_or("").to_owned(),
            raw_text: v["raw_text"].as_str().unwrap_or("").to_owned(),
            blocked_hallucination: v["blocked_hallucination"].as_bool().unwrap_or(false),
            stratum: guard["stratum"].as_str().unwrap_or("unknown").to_owned(),
            score: guard["score"].as_f64().unwrap_or(0.0),
            threshold: guard["threshold"].as_f64().unwrap_or(0.0),
            spg_sub: guard["spg_sub"].as_f64(),
            wb_top5: v["wb_top5"].as_f64().unwrap_or(0.0),
        })
    }

    /// Ultra-fast (~60 ms) live streaming partial preview while user is still speaking.
    pub fn decode_partial(&mut self, samples_16k: &[f32]) -> Result<String> {
        if !self.supports_partial || samples_16k.is_empty() {
            return Ok(String::new());
        }
        let n = u32::try_from(samples_16k.len()).context("Audio buffer exceeds u32")?;
        let hdr = n | 0x8000_0000;
        self.stdin.write_all(&hdr.to_le_bytes())?;
        let mut bytes = Vec::with_capacity(samples_16k.len() * 4);
        for &s in samples_16k {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        self.stdin.write_all(&bytes)?;
        self.stdin.flush()?;

        let mut line = String::new();
        let read = self.stdout.read_line(&mut line)?;
        ensure!(read > 0, "{} server closed unexpectedly", self.label);
        let v: Value = serde_json::from_str(&line)
            .with_context(|| format!("Invalid {} partial JSON response", self.label))?;
        if let Some(err) = v["error"].as_str() {
            bail!("{} partial error: {err}", self.label);
        }
        Ok(v["text"].as_str().unwrap_or("").to_owned())
    }
}

impl Drop for CohereBridge {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&0u32.to_le_bytes());
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}
