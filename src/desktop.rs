//! Win32 shell and keyboard adapter. No global keyboard hook or clipboard.
use anyhow::{Result, ensure};
use std::ptr::null_mut;
use windows_sys::{
    Win32::UI::{Input::KeyboardAndMouse::*, Shell::*, WindowsAndMessaging::*},
    core::w,
};

const TRAY: u32 = WM_APP + 18;

pub struct Tray(NOTIFYICONDATAW);
impl Tray {
    pub fn new(label: &str) -> Result<Self> {
        // SAFETY: STATIC is a system class. The message-only window is owned
        // and destroyed by this thread, and no borrowed creation data escapes.
        let window = unsafe {
            CreateWindowExW(
                0,
                w!("STATIC"),
                w!("AudioGuard"),
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                null_mut(),
                null_mut(),
                std::ptr::null(),
            )
        };
        ensure!(!window.is_null(), "Failed to create tray window");
        let mut tray = Self(NOTIFYICONDATAW {
            cbSize: size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: window,
            uID: 1,
            uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
            uCallbackMessage: TRAY,
            // SAFETY: standard shared icon, no ownership transfer.
            hIcon: unsafe { LoadIconW(null_mut(), IDI_APPLICATION) },
            ..Default::default()
        });
        tray.update(label, NIM_ADD)?;
        Ok(tray)
    }
    fn update(&mut self, label: &str, op: u32) -> Result<()> {
        self.0.szTip.fill(0);
        for (dst, ch) in self.0.szTip.iter_mut().take(127).zip(label.encode_utf16()) {
            *dst = ch;
        }
        // SAFETY: structure has correct size, a live HWND and terminated tip.
        let notified = unsafe { Shell_NotifyIconW(op, &self.0) };
        ensure!(notified != 0, "Tray unavailable");
        Ok(())
    }
    pub fn poll_exit(&self) -> bool {
        let mut msg = MSG::default();
        // SAFETY: the window belongs to this thread and the MSG is writable.
        unsafe {
            while PeekMessageW(&mut msg, self.0.hWnd, 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT
                    || (msg.message == TRAY && msg.lParam as u32 == WM_RBUTTONUP)
                {
                    return true;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        false
    }
}
impl Drop for Tray {
    fn drop(&mut self) {
        // SAFETY: this non-Send owner is the creator and sole destroyer.
        unsafe {
            Shell_NotifyIconW(NIM_DELETE, &self.0);
            DestroyWindow(self.0.hWnd);
        }
    }
}

fn pressed(vk: u16) -> bool {
    // SAFETY: querying one documented key code has no pointer arguments.
    unsafe { GetAsyncKeyState(vk as i32) < 0 }
}

pub fn focused() -> usize {
    let mut info = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: thread zero means foreground, and info is writable.
    if unsafe { GetGUIThreadInfo(0, &mut info) } != 0 {
        if !info.hwndFocus.is_null() {
            return info.hwndFocus as usize;
        }
        if !info.hwndActive.is_null() {
            return info.hwndActive as usize;
        }
    }
    // SAFETY: querying the foreground window handle requires no pointers.
    unsafe { GetForegroundWindow() as usize }
}

fn keystrokes(text: &str) -> Vec<INPUT> {
    let clean: String = text
        .chars()
        .filter(|c| !c.is_control())
        .take(2048)
        .collect();
    clean
        .encode_utf16()
        .flat_map(|unit| {
            [0, KEYEVENTF_KEYUP].map(|flag| INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wScan: unit,
                        dwFlags: KEYEVENTF_UNICODE | flag,
                        ..Default::default()
                    },
                },
            })
        })
        .collect()
}

pub(crate) struct PreparedTurn {
    pub text: String,
    pub events: Vec<INPUT>,
}

pub(crate) fn prepare_turn(speech: &Speech, input: &[f32]) -> Result<PreparedTurn> {
    let samples = resample(input, RATE, SR);
    let text = speech.decode(&samples)?;
    let events = keystrokes(&text);
    Ok(PreparedTurn { text, events })
}

pub(crate) fn prepare_turn_from_gate(
    speech: &Speech,
    provider: Provider,
    input: &[f32],
    gate_out: crate::streaming_gate::GateOutcome,
    aci_tau_floor: Option<f64>,
) -> Result<(PreparedTurn, SmartDecodeOutcome)> {
    let smart = decode_with_conformal_guard(speech, provider, input, gate_out, aci_tau_floor)?;
    let events = keystrokes(&smart.text);
    let prepared = PreparedTurn {
        text: smart.text.clone(),
        events,
    };
    Ok((prepared, smart))
}

fn type_text(target: usize, events: &[INPUT]) -> Result<bool> {
    if events.is_empty()
        || target == 0
        || [VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN, VK_SHIFT, VK_F8]
            .into_iter()
            .any(pressed)
        || target != focused()
    {
        return Ok(false);
    }
    // SAFETY: the complete UTF-16 input array lives through the synchronous call.
    let sent = unsafe {
        SendInput(
            events.len() as u32,
            events.as_ptr(),
            size_of::<INPUT>() as i32,
        )
    };
    ensure!(
        sent as usize == events.len(),
        "SendInput blocked or partial. Check target process privilege."
    );
    Ok(true)
}

use crate::{
    audio,
    cohere_bridge::CohereBridge,
    eval,
    live::StopOnDrop,
    overlay::{CaptionOverlay, HudTone},
    speech::{MAX_SEC, Provider, SR, Speech},
    streaming_gate::{SmartDecodeOutcome, StreamingCausalGate, decode_with_conformal_guard},
};
use audio_core::{
    DictateAction, GestureMode, HOP, RATE, SmartDictateFsm,
    conformal::{OnlineAciTracker, format_dictation_text},
    resample,
};
use std::{
    io::{Write, stderr},
    sync::atomic::AtomicBool,
    thread,
    time::{Duration, Instant},
};

pub enum DictationEngine {
    Local(Speech, Provider),
    Cohere(CohereBridge),
}

fn frame_energy(samples: &[f32]) -> (f32, f32) {
    let rms = (samples.iter().map(|&s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt();
    let db = if rms > 1e-5 {
        20.0 * rms.log10()
    } else {
        -80.0
    };
    let level = ((db + 55.0) / 50.0).clamp(0.0, 1.0);
    (rms, level)
}

fn decode_live_partial(engine: &mut DictationEngine, turn: &[f32]) -> Result<String> {
    let win = (5 * RATE).min(turn.len());
    let tail = &turn[turn.len() - win..];
    let samples = resample(tail, RATE, SR);
    match engine {
        DictationEngine::Cohere(b) if b.supports_partial => b.decode_partial(&samples),
        DictationEngine::Local(speech, Provider::ZipformerVi | Provider::NghiAsr) => {
            Ok(format_dictation_text(&speech.recognize(&samples)?))
        }
        _ => Ok(String::new()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn dictate(
    mut engine: DictationEngine,
    input: Option<&str>,
    preview: bool,
    mut retry: Option<crate::filter::Filter>,
    mut smart_gate: Option<StreamingCausalGate>,
    gesture_mode: GestureMode,
    show_hud: bool,
) -> Result<serde_json::Value> {
    ensure!(preview || retry.is_none(), "Mixed retry is preview-only");
    let bridge_label = match &engine {
        DictationEngine::Cohere(b) => Some(b.label),
        DictationEngine::Local(_, _) => None,
    };
    let mode_tip = match (bridge_label, smart_gate.is_some()) {
        (Some("Auto-Vi"), true) => {
            "AudioGuard Auto-Vi v2 • Bấm 1 lần hoặc giữ F8 để nói • Chuột phải để thoát"
        }
        (Some("ChunkFormer-Vi"), true) => {
            "AudioGuard ChunkFormer-Vi • Bấm/giữ F8 để nói • Chuột phải để thoát"
        }
        (Some(_), true) => "AudioGuard Cohere 2.0 • Bấm/giữ F8 để nói • Chuột phải để thoát",
        (_, true) => "AudioGuard Smart • Bấm/giữ F8 để nói • Chuột phải để thoát",
        _ => "AudioGuard • Bấm/giữ F8 để nói • Chuột phải để thoát",
    };
    let mut tray = Tray::new(mode_tip)?;
    let hud = show_hud.then(CaptionOverlay::spawn);
    let stop = AtomicBool::new(false);
    // 128 hops (1.28 s) cushion prevents any mic drops during ~60 ms live partial captions.
    let (tx, mut rx) = rtrb::RingBuffer::new(128);
    let wake = thread::current();
    let mut aci = OnlineAciTracker::zipformer_vi();
    let auto_pause = match gesture_mode {
        GestureMode::Hold => 0,
        GestureMode::Hybrid | GestureMode::Toggle => SmartDictateFsm::DEFAULT_AUTO_PAUSE_HOPS,
    };

    thread::scope(|scope| -> Result<_> {
        let recorder = scope.spawn(|| audio::capture(input, tx, wake, &stop, false, 0));
        let guard = StopOnDrop(&stop);
        let mut turn = Vec::with_capacity(MAX_SEC * RATE);
        let mut state = SmartDictateFsm::new(gesture_mode, auto_pause);
        let mut target = 0usize;
        let mut turns = 0u32;
        let mut retries = 0u32;
        let mut causal_rescues = 0u32;
        let mut guard_blocked = 0u32;
        let mut gated_silent = 0u32;
        let mut release_ms = Vec::new();
        let mut last = None;
        let mut noise_ema = 0.004f32;
        let mut hops_since_partial = 0u16;
        let mut speech_since_partial = false;
        let mut live_caption = String::new();
        let mut last_hud_draw = Instant::now();
        let mut hide_hud_at: Option<Instant> = if let Some(h) = &hud {
            h.update(
                HudTone::Committed,
                "✓ Gõ F8 sẵn sàng · Bấm hoặc giữ F8 tại ô nhập chữ để nói",
                "",
                0.0,
            );
            Some(Instant::now() + Duration::from_millis(3500))
        } else {
            None
        };

        while !tray.poll_exit() && !recorder.is_finished() {
            if let Some(deadline) = hide_hud_at
                && !state.is_recording()
                && Instant::now() >= deadline
            {
                if let Some(h) = &hud {
                    h.hide();
                }
                hide_hud_at = None;
            }
            let Ok(packet) = rx.pop() else {
                thread::park_timeout(Duration::from_millis(20));
                continue;
            };
            let focus = focused();
            let lost = last.is_some_and(|seq| packet.sequence != seq + 1);
            last = Some(packet.sequence);

            let (rms, vu_level) = frame_energy(&packet.samples);
            if !state.is_recording() {
                noise_ema = 0.96 * noise_ema + 0.04 * rms.min(0.03);
            } else if rms < noise_ema * 1.4 {
                noise_ema = 0.99 * noise_ema + 0.01 * rms;
            }
            let speech_active = rms > (noise_ema * 2.6).max(0.007);
            if state.is_recording() && speech_active {
                speech_since_partial = true;
            }

            let action = state.step(
                pressed(VK_F8),
                pressed(VK_ESCAPE),
                focus,
                speech_active,
                lost || turn.len() + HOP > MAX_SEC * RATE,
            );

            match action {
                DictateAction::Start => {
                    target = focus;
                    turn.clear();
                    live_caption.clear();
                    hops_since_partial = 0;
                    speech_since_partial = false;
                    hide_hud_at = None;
                    if let Some(gate) = &mut smart_gate {
                        gate.reset()?;
                    }
                    let status = if state.is_hands_free() {
                        "● RẢNH TAY · Nói liên tục (F8 dừng · Esc hủy)"
                    } else {
                        "● ĐANG NGHE · Thả nhanh F8 để rảnh tay hoặc giữ để nói"
                    };
                    if let Some(h) = &hud {
                        h.update(
                            if state.is_hands_free() {
                                HudTone::HandsFree
                            } else {
                                HudTone::Listening
                            },
                            status,
                            "",
                            vu_level,
                        );
                    }
                    tray.update(
                        "AudioGuard • Đang nghe • F8 để chốt / Esc để hủy",
                        NIM_MODIFY,
                    )?;
                }
                DictateAction::Cancel => {
                    turn.clear();
                    live_caption.clear();
                    hide_hud_at = None;
                    if let Some(h) = &hud {
                        h.hide();
                    }
                    if preview {
                        eprintln!("\r[Đã hủy lượt nói]                                        ");
                    }
                    tray.update("AudioGuard • Đã hủy • Bấm/giữ F8 để nói", NIM_MODIFY)?;
                }
                DictateAction::Finish | DictateAction::CommitContinue => {
                    let keep_listening = action == DictateAction::CommitContinue;
                    if let Some(h) = &hud {
                        h.update(
                            HudTone::Decoding,
                            "⏳ Đang chốt dấu câu & kiểm tra ảo giác...",
                            &live_caption,
                            0.0,
                        );
                    }
                    tray.update("AudioGuard • Đang nhận dạng trên máy", NIM_MODIFY)?;
                    let t_rel = Instant::now();
                    let mut prefix = "";
                    let (mut text, _) = match (&mut engine, &mut smart_gate) {
                        (DictationEngine::Cohere(cohere), gate_opt) => {
                            let gate_out = if let Some(gate) = gate_opt {
                                Some(gate.finish()?)
                            } else {
                                None
                            };
                            if let Some(g) = gate_out {
                                if g.causal_rescued {
                                    causal_rescues += 1;
                                }
                                if !g.admitted {
                                    gated_silent += 1;
                                    aci.observe_non_speech(-1e9);
                                }
                            }
                            let admitted = gate_out.is_none_or(|g| g.admitted);
                            if !admitted || turn.is_empty() {
                                (String::new(), Vec::new())
                            } else {
                                let samples = resample(&turn, RATE, SR);
                                let rep = cohere.decode(&samples)?;
                                if rep.blocked_hallucination {
                                    guard_blocked += 1;
                                    aci.observe_non_speech(rep.score);
                                    if preview {
                                        let sub = rep
                                            .spg_sub
                                            .map(|v| format!(" spg={v:.2}"))
                                            .unwrap_or_default();
                                        eprintln!(
                                            "\r[Chặn ảo giác | {} score={:.2} <= {:.2}{} wb={:.2} | ACI α={:.2}] (nháp: {})",
                                            rep.stratum,
                                            rep.score,
                                            rep.threshold,
                                            sub,
                                            rep.wb_top5,
                                            aci.alpha(),
                                            rep.raw_text
                                        );
                                    }
                                    (String::new(), Vec::new())
                                } else {
                                    if gate_out.is_some_and(|g| g.causal_rescued) {
                                        prefix = "[Cứu mic êm/nhiễu] ";
                                    }
                                    (rep.text, Vec::new())
                                }
                            }
                        }
                        (DictationEngine::Local(speech, provider), Some(gate)) => {
                            let gate_out = gate.finish()?;
                            if gate_out.causal_rescued {
                                causal_rescues += 1;
                            }
                            if !gate_out.admitted {
                                gated_silent += 1;
                                aci.observe_non_speech(-1e9);
                                (String::new(), Vec::new())
                            } else {
                                let aci_floor =
                                    matches!(*provider, Provider::ZipformerVi | Provider::NghiAsr)
                                        .then(|| aci.threshold());
                                let (prep, smart) = prepare_turn_from_gate(
                                    speech, *provider, &turn, gate_out, aci_floor,
                                )?;
                                if smart.blocked_hallucination {
                                    guard_blocked += 1;
                                    if let Some(v) = smart.verdict {
                                        aci.observe_non_speech(v.score);
                                        if preview {
                                            eprintln!(
                                                "\r[Chặn ảo giác | {} conf={:.2} <= {:.2} | ACI α={:.2}] (nháp: {})",
                                                v.stratum,
                                                v.score,
                                                v.threshold,
                                                aci.alpha(),
                                                smart.raw_text
                                            );
                                        }
                                    }
                                } else if smart.gate.causal_rescued {
                                    prefix = "[Cứu mic êm/nhiễu] ";
                                }
                                (prep.text, prep.events)
                            }
                        }
                        (DictationEngine::Local(speech, _), None) => {
                            let PreparedTurn { text, .. } = prepare_turn(speech, &turn)?;
                            let formatted = format_dictation_text(&text);
                            (formatted, Vec::new())
                        }
                    };
                    if text.is_empty()
                        && let (DictationEngine::Local(speech, _), Some(filter)) =
                            (&engine, &mut retry)
                    {
                        tray.update("AudioGuard • Đang thử lại sau lọc", NIM_MODIFY)?;
                        retries += 1;
                        text = format_dictation_text(&speech.retry_mixed(filter, &turn)?);
                        prefix = "[Thử lại] ";
                    }
                    release_ms.push(t_rel.elapsed().as_secs_f64() * 1000.0);
                    turn.clear();
                    live_caption.clear();
                    hops_since_partial = 0;
                    speech_since_partial = false;
                    if tray.poll_exit() {
                        break;
                    }
                    if !text.is_empty() {
                        if preview {
                            eprintln!("\r{prefix}{text}                                        ");
                            turns += 1;
                        } else {
                            // Wait briefly if user tapped F8 to stop so VK_F8 is released before SendInput.
                            let tw = Instant::now();
                            while pressed(VK_F8) && tw.elapsed() < Duration::from_millis(350) {
                                thread::sleep(Duration::from_millis(5));
                            }
                            let typed = if keep_listening {
                                format!("{text} ")
                            } else {
                                text.clone()
                            };
                            let events = keystrokes(&typed);
                            if type_text(target, &events)? {
                                turns += 1;
                            }
                        }
                        if let Some(h) = &hud {
                            let st = if keep_listening {
                                "✓ Đã gõ · RẢNH TAY tiếp tục nói (F8 dừng · Esc hủy)"
                            } else {
                                "✓ Đã gõ xong"
                            };
                            h.update(HudTone::Committed, st, &text, 0.0);
                        }
                        if !keep_listening {
                            hide_hud_at = Some(Instant::now() + Duration::from_millis(1200));
                        }
                    } else if let Some(h) = &hud {
                        if keep_listening {
                            h.update(
                                HudTone::HandsFree,
                                "● RẢNH TAY · Đang nghe (F8 dừng · Esc hủy)",
                                "",
                                0.0,
                            );
                        } else {
                            h.hide();
                        }
                    }
                    if keep_listening {
                        if let Some(gate) = &mut smart_gate {
                            gate.reset()?;
                        }
                    } else {
                        while rx.pop().is_ok() {}
                        last = None;
                        tray.update(mode_tip, NIM_MODIFY)?;
                    }
                }
                DictateAction::Idle => {}
            }

            if state.is_recording() {
                turn.extend_from_slice(&packet.samples);
                if let Some(gate) = &mut smart_gate {
                    let _ = gate.push_hop(&packet.samples)?;
                }
                hops_since_partial = hops_since_partial.saturating_add(1);
                if hops_since_partial >= 45 && speech_since_partial && turn.len() >= RATE {
                    hops_since_partial = 0;
                    speech_since_partial = false;
                    if let Ok(part) = decode_live_partial(&mut engine, &turn)
                        && !part.is_empty()
                    {
                        live_caption = part;
                        if preview {
                            let _ = write!(stderr(), "\r[Đang nghe] {live_caption}   ");
                            let _ = stderr().flush();
                        }
                    }
                }
                if last_hud_draw.elapsed() >= Duration::from_millis(65) {
                    last_hud_draw = Instant::now();
                    if let Some(h) = &hud {
                        let (tone, st) = if state.is_hands_free() {
                            (
                                HudTone::HandsFree,
                                "● RẢNH TAY · Nói liên tục (ngắt hơi tự gõ · F8 dừng · Esc hủy)",
                            )
                        } else {
                            (HudTone::Listening, "● ĐANG GIỮ F8 · Thả để gõ")
                        };
                        h.update(tone, st, &live_caption, vu_level);
                    }
                }
            }
        }
        drop(guard);
        let capture = recorder.join().expect("Capture thread panicked")?;
        let post_release = if release_ms.is_empty() {
            serde_json::Value::Null
        } else {
            eval::stats(&release_ms)
        };
        Ok(serde_json::json!({
            "capture": capture,
            "cohere_nano": bridge_label == Some("Cohere 2.0"),
            "bridge_provider": bridge_label,
            "smart_gate": smart_gate.is_some(),
            "gesture_mode": format!("{gesture_mode:?}"),
            "aci_alpha": aci.alpha(),
            "aci_tau": aci.threshold(),
            "turns": turns,
            "causal_rescues": causal_rescues,
            "guard_blocked": guard_blocked,
            "gated_silent": gated_silent,
            "mix_retries": retries,
            "post_release_ms": post_release
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unicode_pairs_do_not_inject_control_keys() {
        let input = keystrokes("Việt\n\r\t🙂");
        let expected = "Việt🙂".encode_utf16().collect::<Vec<_>>();
        assert_eq!(input.len(), expected.len() * 2);
        for (pair, unit) in input.chunks_exact(2).zip(expected) {
            for (event, flag) in pair.iter().zip([0, KEYEVENTF_KEYUP]) {
                assert_eq!(event.r#type, INPUT_KEYBOARD);
                // SAFETY: keyboard tag asserted and constructed as ki above.
                let key = unsafe { event.Anonymous.ki };
                assert_eq!(key.wScan, unit);
                assert_eq!(key.dwFlags, KEYEVENTF_UNICODE | flag);
            }
        }
        assert!(!type_text(0, &keystrokes("never")).unwrap());
    }
}
