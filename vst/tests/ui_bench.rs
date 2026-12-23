use audioguard_vst::domain::{Lang, LiveControlState, ThemePref};
use audioguard_vst::ui::color::Rgb;
use audioguard_vst::ui::deck_view::{
    BASE_H, BASE_W, HitTarget, TextAlign, TextSink, TextStyle, paint_deck, scale_px,
};
use audioguard_vst::ui::state::{DeckModel, SystemStatus, View};
use audioguard_vst::ui::surface::Surface;
use std::time::Instant;

struct NullSink;
impl TextSink for NullSink {
    fn draw_text(
        &mut self,
        _: &str,
        _: audioguard_vst::ui::surface::RectI,
        _: TextStyle,
        _: Rgb,
        _: TextAlign,
        _: bool,
    ) {
    }
}

#[test]
fn measure_ui_frame_times_at_125_dpi() {
    let dpi = 120u32;
    let w = scale_px(BASE_W, dpi);
    let h = scale_px(BASE_H, dpi);
    let mut px = vec![0u32; (w * h) as usize];
    let mut hits: Vec<HitTarget> = Vec::with_capacity(24);
    let mut sink = NullSink;

    for (name, view, theme) in [
        ("Welcome_Dark", View::Welcome, ThemePref::Dark),
        ("Welcome_Light", View::Welcome, ThemePref::Light),
        ("Control_Dark", View::Control, ThemePref::Dark),
        ("Control_Light", View::Control, ThemePref::Light),
        ("Setup_Dark", View::Setup, ThemePref::Dark),
        ("Settings_Dark", View::Settings, ThemePref::Dark),
    ] {
        let mut m = DeckModel::new(
            view,
            Lang::Vi,
            theme,
            false,
            LiveControlState::default(),
            SystemStatus::default(),
        );
        m.vst_live = true;
        m.wave.voice_amp = 0.78;
        m.wave.noise_amp = 0.42;
        m.meter.step_gr(16.5, true, false, 0.033, false);
        let iters = 40;
        let t0 = Instant::now();
        for i in 0..iters {
            m.orb_phase = 0.5 + i as f32 * 0.05;
            m.wave.phase = 0.7 + i as f32 * 0.08;
            let mut surf = Surface { w, h, px: &mut px };
            paint_deck(&m, &mut surf, &mut sink, &mut hits, dpi);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        println!("UI_BENCH {name:<15} {w}x{h}: {ms:.3} ms/frame");
        assert!(
            px.iter().any(|&c| c != 0),
            "UI rendered empty buffer for {name}"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            ms < 16.0,
            "Release UI frame exceeded 60 fps budget for {name}: {ms:.3}"
        );
    }
}
