//! Pure deterministic residency policy and lazy-load / tray-release store for preview
//! (`P47_C1`/`DFN3-LL`) and `CAM++ 192D` sidecar models in `audioguard_deck.exe`.
//!
//! Keeps tray/idle RAM minimal (~15-25 MB) without interrupting live `audiodg.exe` filtering or
//! active `Voice Lock` (`sidecar_only` mode).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::live_mic::LiveMicSnapshot;
use crate::domain::{LiveControlState, MODEL_SLOT_STOCK};
use crate::dsp::DenoiserBackend;
use crate::infra::campp_sidecar::{CamppRollingScorer, CamppSidecar, load_campp_embedding};
use crate::infra::ipc_store::read_voiceprint;
use crate::infra::model_paths::{
    discover_models_dir_for_slot, load_backend_for_slot, probe_model_inventory,
};
use crate::infra::win_window::trim_process_working_set;

const TRAY_RELEASE_GRACE: Duration = Duration::from_millis(1_500);
const VISIBLE_IDLE_ENGINE_GRACE: Duration = Duration::from_secs(8);
const CAMPP_RELEASE_GRACE: Duration = Duration::from_millis(1_500);

#[derive(Debug, Clone, Copy)]
pub struct ResidencyInputs {
    pub window_visible: bool,
    pub want_local_preview: bool,
    pub voice_lock_enabled: bool,
    pub has_campp_target: bool,
    pub audition_busy: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResidencyAction {
    pub need_engine: bool,
    pub release_engine: bool,
    pub release_saved_take: bool,
    pub need_campp: bool,
    pub release_campp: bool,
}

#[derive(Debug, Default)]
pub struct ModelResidencyPolicy {
    engine_idle_since: Option<Instant>,
    campp_idle_since: Option<Instant>,
    hidden_since: Option<Instant>,
}

impl ModelResidencyPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn evaluate(&mut self, inp: ResidencyInputs, now: Instant) -> ResidencyAction {
        let need_engine = inp.want_local_preview || inp.audition_busy;
        let need_campp = inp.voice_lock_enabled && inp.has_campp_target;

        if inp.window_visible || inp.audition_busy {
            self.hidden_since = None;
        } else if self.hidden_since.is_none() {
            self.hidden_since = Some(now);
        }
        let release_saved_take = !inp.window_visible
            && !inp.audition_busy
            && self
                .hidden_since
                .is_some_and(|t| now.saturating_duration_since(t) >= TRAY_RELEASE_GRACE);

        if need_engine {
            self.engine_idle_since = None;
        } else if self.engine_idle_since.is_none() {
            self.engine_idle_since = Some(now);
        }
        let engine_grace = if inp.window_visible {
            VISIBLE_IDLE_ENGINE_GRACE
        } else {
            TRAY_RELEASE_GRACE
        };
        let release_engine = !need_engine
            && self
                .engine_idle_since
                .is_some_and(|t| now.saturating_duration_since(t) >= engine_grace);

        if need_campp {
            self.campp_idle_since = None;
        } else if self.campp_idle_since.is_none() {
            self.campp_idle_since = Some(now);
        }
        let release_campp = !need_campp
            && !inp.audition_busy
            && self
                .campp_idle_since
                .is_some_and(|t| now.saturating_duration_since(t) >= CAMPP_RELEASE_GRACE);

        ResidencyAction {
            need_engine,
            release_engine,
            release_saved_take,
            need_campp,
            release_campp,
        }
    }
}

/// Owns lazy-loaded preview denoiser + `CAM++ 192D` sidecar models and releases them when idle.
pub struct LazyModelStore {
    pub app_dir: PathBuf,
    pub ipc_dir: PathBuf,
    pub engine: Option<DenoiserBackend>,
    pub campp: Option<CamppSidecar>,
    pub campp_target: Option<Vec<f32>>,
    pub campp_scorer: CamppRollingScorer,
    pub loaded_slot: u8,
    pub loaded_vp_seq: u8,
    residency: ModelResidencyPolicy,
    last_probe: Option<Instant>,
    last_campp_probe: Option<Instant>,
}

impl LazyModelStore {
    pub fn new(app_dir: PathBuf, ipc_dir: PathBuf, init_ctrl: LiveControlState) -> Self {
        let campp_target = load_campp_embedding(&ipc_dir);
        Self {
            app_dir,
            ipc_dir,
            engine: None,
            campp: None,
            campp_target,
            campp_scorer: CamppRollingScorer::new(),
            loaded_slot: init_ctrl.model_slot,
            loaded_vp_seq: init_ctrl.vp_seq,
            residency: ModelResidencyPolicy::new(),
            last_probe: None,
            last_campp_probe: None,
        }
    }

    pub fn ensure_engine(&mut self, ctrl: LiveControlState, snap: &Mutex<LiveMicSnapshot>) {
        let retry_ok = self
            .last_probe
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(3));
        let should_reload = (self.engine.is_none() && retry_ok)
            || (self.engine.is_some() && ctrl.model_slot != self.loaded_slot);
        if !should_reload {
            return;
        }
        self.last_probe = Some(Instant::now());
        if let Some(mut new_eng) = load_backend_for_slot(ctrl.model_slot, Some(&self.app_dir)) {
            new_eng.set_voiceprint(read_voiceprint(&self.ipc_dir));
            self.loaded_slot = new_eng.slot();
            self.engine = Some(new_eng);
        }
        let inv = probe_model_inventory(Some(&self.app_dir));
        let has_disk =
            discover_models_dir_for_slot(MODEL_SLOT_STOCK, Some(&self.app_dir)).is_some();
        if let Ok(mut g) = snap.lock() {
            g.has_engine = self.engine.is_some() || has_disk;
            g.active_slot = self.loaded_slot;
            g.has_h4_models = inv.has_h4;
            g.has_p47_c1 = inv.has_p47_c1;
            g.has_p47_b1 = inv.has_p47_b1;
            g.has_voiceprint = read_voiceprint(&self.ipc_dir).is_some();
        }
    }

    pub fn ensure_campp(&mut self, snap: &Mutex<LiveMicSnapshot>) {
        if self.campp.is_some() {
            return;
        }
        if self
            .last_campp_probe
            .is_some_and(|t| t.elapsed() < Duration::from_secs(3))
        {
            return;
        }
        self.last_campp_probe = Some(Instant::now());
        self.campp = CamppSidecar::try_load(&self.app_dir);
        let avail = self.campp.is_some() || CamppSidecar::is_available(&self.app_dir);
        if let Ok(mut g) = snap.lock() {
            g.has_campp = avail;
        }
    }

    pub fn sync_voiceprint(&mut self, ctrl: LiveControlState, snap: &Mutex<LiveMicSnapshot>) {
        if self.engine.is_none() && ctrl.model_slot != self.loaded_slot {
            self.loaded_slot = ctrl.model_slot;
            if let Ok(mut g) = snap.lock() {
                g.active_slot = ctrl.model_slot;
            }
        }
        if ctrl.vp_seq != self.loaded_vp_seq {
            self.loaded_vp_seq = ctrl.vp_seq;
            let vp = read_voiceprint(&self.ipc_dir);
            self.campp_target = load_campp_embedding(&self.ipc_dir);
            self.campp_scorer.reset();
            if let Some(eng) = self.engine.as_mut() {
                eng.set_voiceprint(vp);
            }
            if let Ok(mut g) = snap.lock() {
                g.has_voiceprint = vp.is_some();
            }
        }
    }

    /// Evaluate lazy residency, load needed models, release idle models, and return `(released_take, trimmed)`.
    pub fn apply(
        &mut self,
        snap: &Mutex<LiveMicSnapshot>,
        ctrl: LiveControlState,
        active: bool,
        sidecar_only: bool,
        visible: bool,
    ) -> bool {
        let act = self.residency.evaluate(
            ResidencyInputs {
                window_visible: visible,
                want_local_preview: active && !sidecar_only,
                voice_lock_enabled: ctrl.voice_lock,
                has_campp_target: self.campp_target.is_some(),
                audition_busy: false,
            },
            Instant::now(),
        );
        if act.need_engine {
            self.ensure_engine(ctrl, snap);
        }
        if act.need_campp {
            self.ensure_campp(snap);
        }
        let mut released = false;
        if act.release_engine && self.engine.take().is_some() {
            self.last_probe = None;
            released = true;
        }
        if act.release_campp && self.campp.take().is_some() {
            self.last_campp_probe = None;
            self.campp_scorer.reset();
            released = true;
        }
        if released {
            trim_process_working_set();
        }
        act.release_saved_take
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_minimized_with_voicelock_off_never_loads_models() {
        let mut pol = ModelResidencyPolicy::new();
        let t0 = Instant::now();
        let act = pol.evaluate(
            ResidencyInputs {
                window_visible: false,
                want_local_preview: false,
                voice_lock_enabled: false,
                has_campp_target: true,
                audition_busy: false,
            },
            t0,
        );
        assert!(!act.need_engine);
        assert!(!act.need_campp);
    }

    #[test]
    fn hide_to_tray_releases_engine_and_saved_take_after_grace() {
        let mut pol = ModelResidencyPolicy::new();
        let t0 = Instant::now();
        let vis = pol.evaluate(
            ResidencyInputs {
                window_visible: true,
                want_local_preview: true,
                voice_lock_enabled: false,
                has_campp_target: true,
                audition_busy: false,
            },
            t0,
        );
        assert!(vis.need_engine && !vis.need_campp && !vis.release_engine);

        let hidden_t1 = pol.evaluate(
            ResidencyInputs {
                window_visible: false,
                want_local_preview: false,
                voice_lock_enabled: false,
                has_campp_target: true,
                audition_busy: false,
            },
            t0 + Duration::from_millis(200),
        );
        assert!(!hidden_t1.release_engine && !hidden_t1.release_saved_take);

        let hidden_t2 = pol.evaluate(
            ResidencyInputs {
                window_visible: false,
                want_local_preview: false,
                voice_lock_enabled: false,
                has_campp_target: true,
                audition_busy: false,
            },
            t0 + Duration::from_millis(1_800),
        );
        assert!(hidden_t2.release_engine);
        assert!(hidden_t2.release_saved_take);
        assert!(hidden_t2.release_campp);
    }

    #[test]
    fn voicelock_on_in_tray_keeps_campp_while_releasing_preview_engine() {
        let mut pol = ModelResidencyPolicy::new();
        let t0 = Instant::now();
        let _ = pol.evaluate(
            ResidencyInputs {
                window_visible: false,
                want_local_preview: false,
                voice_lock_enabled: true,
                has_campp_target: true,
                audition_busy: false,
            },
            t0,
        );
        let after = pol.evaluate(
            ResidencyInputs {
                window_visible: false,
                want_local_preview: false,
                voice_lock_enabled: true,
                has_campp_target: true,
                audition_busy: false,
            },
            t0 + Duration::from_secs(3),
        );
        assert!(after.need_campp && !after.release_campp);
        assert!(!after.need_engine && after.release_engine && after.release_saved_take);
    }

    #[test]
    fn visible_window_keeps_saved_take_even_when_engine_goes_idle() {
        let mut pol = ModelResidencyPolicy::new();
        let t0 = Instant::now();
        let _ = pol.evaluate(
            ResidencyInputs {
                window_visible: true,
                want_local_preview: false,
                voice_lock_enabled: false,
                has_campp_target: false,
                audition_busy: false,
            },
            t0,
        );
        let after = pol.evaluate(
            ResidencyInputs {
                window_visible: true,
                want_local_preview: false,
                voice_lock_enabled: false,
                has_campp_target: false,
                audition_busy: false,
            },
            t0 + Duration::from_secs(10),
        );
        assert!(after.release_engine);
        assert!(!after.release_saved_take);
    }
}
