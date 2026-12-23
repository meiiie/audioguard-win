//! Bilingual Vietnamese (`VI`) and English (`EN`) copy catalog for AudioGuard Desktop & Setup.
//!
//! Crafted with natural, idiomatic studio terminology — zero robotic translations and zero
//! internal engineering jargon ("DFN3-LL", "VST2", "Shield v6") in user-facing surfaces.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    #[default]
    Vi,
    En,
}

impl Lang {
    pub const fn toggle(self) -> Self {
        match self {
            Self::Vi => Self::En,
            Self::En => Self::Vi,
        }
    }

    pub const fn code(self) -> &'static str {
        match self {
            Self::Vi => "VI",
            Self::En => "EN",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vi" | "vn" | "vi-vn" | "vietnamese" => Some(Self::Vi),
            "en" | "en-us" | "en-gb" | "english" => Some(Self::En),
            _ => None,
        }
    }

    /// Detect Vietnamese from Windows `LANGID` primary language ID (`0x2A` = Vietnamese).
    pub const fn from_win32_langid(lang_id: u16) -> Self {
        if (lang_id & 0x03FF) == 0x002A {
            Self::Vi
        } else {
            Self::En
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DeckStrings {
    // Header & common
    pub app_name: &'static str,
    pub toggle_theme_tip: &'static str,
    pub toggle_lang_tip: &'static str,
    pub finish_setup_badge: &'static str,
    pub setup_link: &'static str,
    pub settings_link: &'static str,

    // Welcome screen
    pub welcome_title: &'static str,
    pub welcome_body: &'static str,
    pub welcome_cta: &'static str,
    pub welcome_skip: &'static str,

    // Guided setup checklist
    pub back: &'static str,
    pub setup_title: &'static str,
    pub setup_sub: &'static str,
    pub row_model_title: &'static str,
    pub row_model_ok: &'static str,
    pub row_model_need: &'static str,
    pub row_driver_title: &'static str,
    pub row_driver_ok: &'static str,
    pub row_driver_need_mic: &'static str,
    pub row_driver_need: &'static str,
    pub row_plugin_title: &'static str,
    pub row_plugin_ok: &'static str,
    pub row_plugin_obs: &'static str,
    pub row_plugin_need: &'static str,
    pub badge_ready: &'static str,
    pub badge_install: &'static str,
    pub badge_download: &'static str,
    pub badge_connect: &'static str,
    pub badge_connected: &'static str,
    pub badge_obs_ready: &'static str,
    pub badge_configure: &'static str,
    pub badge_hook_mic: &'static str,
    pub badge_working: &'static str,
    pub setup_auto_cta: &'static str,
    pub setup_auto_busy: &'static str,
    pub setup_done_ready: &'static str,
    pub setup_done_later: &'static str,

    // Control status & badges
    pub status_muted: &'static str,
    pub status_paused: &'static str,
    pub status_active: &'static str,
    pub status_voice: &'static str,
    pub status_balanced: &'static str,
    pub status_singing: &'static str,
    pub status_singing_v7: &'static str,
    pub sub_muted: &'static str,
    pub sub_paused: &'static str,
    pub sub_active_live: &'static str,
    pub sub_active_wait: &'static str,
    pub act_test_mic: &'static str,
    pub act_done_rec: &'static str,
    pub act_play_raw: &'static str,
    pub act_play_clean: &'static str,
    pub act_re_record: &'static str,
    pub act_stop_test: &'static str,
    pub audition_rec_title: &'static str,
    pub audition_ready_title: &'static str,
    pub audition_raw_title: &'static str,
    pub audition_clean_title: &'static str,
    pub audition_raw_sub: &'static str,
    pub audition_clean_sub: &'static str,
    pub audition_no_model_title: &'static str,
    pub audition_no_model_sub: &'static str,
    pub hint_test_mic: &'static str,
    pub hint_play_raw: &'static str,
    pub hint_play_clean: &'static str,

    // Primary action triad
    pub act_mute: &'static str,
    pub act_unmute: &'static str,
    pub act_pause_filter: &'static str,
    pub act_resume_filter: &'static str,
    pub act_dictate_on: &'static str,
    pub act_dictate_off: &'static str,
    pub act_hide_tray: &'static str,

    // Segmented controls
    pub sec_mode: &'static str,
    pub mode_voice: &'static str,
    pub mode_balanced: &'static str,
    pub mode_singing: &'static str,
    pub mode_singing_v7: &'static str,

    pub sec_cut: &'static str,
    pub cut_max: &'static str,
    pub cut_natural: &'static str,
    pub cut_light: &'static str,

    // Footer hints & quit
    pub hint_default: &'static str,
    pub hint_filter: &'static str,
    pub hint_mute: &'static str,
    pub hint_hide: &'static str,
    pub hint_mode: &'static str,
    pub hint_cut: &'static str,
    pub hint_setup: &'static str,
    pub hint_settings: &'static str,
    pub hint_dictate: &'static str,
    pub hint_cough_guard: &'static str,
    pub quit: &'static str,

    // Floating HUD & Tray
    pub hud_muted: &'static str,
    pub hud_paused: &'static str,
    pub tray_open: &'static str,
    pub tray_setup: &'static str,
    pub tray_toggle_filter: &'static str,
    pub tray_toggle_mute: &'static str,
    pub tray_theme_switch: &'static str,
    pub tray_lang_switch: &'static str,
    pub tray_quit: &'static str,
    pub tray_tip_muted: &'static str,
    pub tray_tip_paused: &'static str,
    pub tray_tip_active: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct SetupStrings {
    pub brand: &'static str,
    pub maint_title: &'static str,
    pub preparing: &'static str,
    pub downloading: &'static str,
    pub extracting: &'static str,
    pub extracting_verified: &'static str,
    pub downloading_models: &'static str,
    pub downloading_models_sub: &'static str,
    pub verifying_model: &'static str,
    pub verifying_checksums: &'static str,
    pub installing: &'static str,
    pub finishing: &'static str,
    pub ready_title: &'static str,
    pub ready_sub: &'static str,
    pub removing_title: &'static str,
    pub restoring_audio: &'static str,
    pub cleaning_shortcuts: &'static str,
    pub removed_title: &'static str,
    pub removed_sub: &'static str,
    pub failed_title: &'static str,
    pub preview_err_sub: &'static str,
    pub btn_launch: &'static str,
    pub btn_repair: &'static str,
    pub btn_finish: &'static str,
    pub btn_uninstall: &'static str,
    pub btn_retry: &'static str,
    pub btn_close: &'static str,
    pub btn_open_log: &'static str,
}

pub const fn deck_strings(lang: Lang) -> DeckStrings {
    match lang {
        Lang::Vi => DeckStrings {
            app_name: "AudioGuard",
            toggle_theme_tip: "Chuyển giao diện Sáng / Tối",
            toggle_lang_tip: "Đổi ngôn ngữ Tiếng Việt / English",
            finish_setup_badge: "Hoàn tất cài đặt",
            setup_link: "Thiết lập",
            settings_link: "Cài đặt",

            welcome_title: "Lọc sạch mic ngay trên CPU",
            welcome_body: "Khử tiếng ồn nền trực tiếp trên micro Windows mà vẫn giữ giọng nói và tiếng hát tự nhiên.",
            welcome_cta: "Thiết lập micro",
            welcome_skip: "Vào bảng điều khiển",

            back: "Quay lại",
            setup_title: "Thiết lập micro",
            setup_sub: "Chỉ cần nhấn 1 nút bên dưới — AudioGuard tự tải, xác thực và cài trọn gói.",
            row_model_title: "Mô hình lọc nhiễu",
            row_model_ok: "Đã xác thực sẵn trên máy",
            row_model_need: "Tự động tải & đối chiếu SHA-256",
            row_driver_title: "Kết nối micro hệ thống",
            row_driver_ok: "Đã gắn micro mặc định · Nhấn để đổi mic",
            row_driver_need_mic: "Đã cài Equalizer APO · Chưa gắn micro mặc định",
            row_driver_need: "Tự cài Equalizer APO 1.4.2 & gắn micro mặc định",
            row_plugin_title: "Bộ lọc micro AudioGuard",
            row_plugin_ok: "Đang gắn vào luồng thu âm",
            row_plugin_obs: "Đã sẵn sàng cho OBS Studio",
            row_plugin_need: "Tự động nối bộ lọc vào micro vật lý",
            badge_ready: "Sẵn sàng",
            badge_install: "Tự cài",
            badge_download: "Tự cài",
            badge_connect: "Tự cài",
            badge_connected: "Đã nối",
            badge_obs_ready: "Sẵn OBS",
            badge_configure: "Đổi mic",
            badge_hook_mic: "Tự gắn",
            badge_working: "Đang chạy",
            setup_auto_cta: "Tự động cài & kích hoạt",
            setup_auto_busy: "Đang tự động cài đặt...",
            setup_done_ready: "Mở bảng điều khiển",
            setup_done_later: "Vào bảng điều khiển ngay",

            status_muted: "Mic đang tắt tiếng",
            status_paused: "Đã tạm dừng lọc",
            status_active: "Đang lọc tạp âm",
            status_voice: "Giọng nói",
            status_balanced: "Đa dụng",
            status_singing: "Hát v6",
            status_singing_v7: "Hát v7",
            sub_muted: "Nhấn Ctrl+Alt+M để mở lại micro",
            sub_paused: "Âm gốc đi thẳng · Nhấn Ctrl+Alt+N để bật lại",
            sub_active_live: "Đang lọc trực tiếp qua Equalizer APO / OBS",
            sub_active_wait: "Đang chờ micro hệ thống hoạt động",
            act_test_mic: "Thử mic",
            act_done_rec: "Xong",
            act_play_raw: "Gốc",
            act_play_clean: "Đã lọc",
            act_re_record: "Thu lại",
            act_stop_test: "Dừng",
            audition_rec_title: "Đang ghi âm thử...",
            audition_ready_title: "Đã thu mẫu thử",
            audition_raw_title: "Đang phát: Âm gốc (chưa lọc)",
            audition_clean_title: "Đang phát: Bản đã lọc",
            audition_raw_sub: "Micro gốc chưa qua AudioGuard · Bấm 'Đã lọc' để so sánh",
            audition_clean_sub: "Đã lọc theo chế độ đang chọn (đổi chế độ rồi bấm lại để thử)",
            audition_no_model_title: "Chưa tải được mô hình lọc",
            audition_no_model_sub: "Vào mục Thiết lập để kiểm tra & tải lại mô hình lọc ồn",
            hint_test_mic: "Thu tối đa 15 giây trong RAM, nghe so sánh Gốc ↔ Đã lọc",
            hint_play_raw: "Nghe lại bản ghi gốc chưa lọc từ micro (chỉ lưu trong RAM)",
            hint_play_clean: "Nghe bản đã lọc bằng chế độ & mức khử ồn hiện tại",

            act_mute: "Tắt mic",
            act_unmute: "Mở mic",
            act_pause_filter: "Tạm dừng",
            act_resume_filter: "Bật lọc",
            act_dictate_on: "Đang bật F8",
            act_dictate_off: "Gõ F8",
            act_hide_tray: "Thu khay",

            sec_mode: "Chế độ lọc",
            mode_voice: "Nói",
            mode_balanced: "Nói+Hát",
            mode_singing: "Hát v6",
            mode_singing_v7: "Hát v7",

            sec_cut: "Mức khử ồn",
            cut_max: "Tối đa",
            cut_natural: "Tự nhiên",
            cut_light: "Nhẹ",

            hint_default: "Phím tắt: Ctrl+Alt+N lọc, M tắt mic, S đổi chế độ",
            hint_filter: "Bật hoặc tạm dừng bộ lọc êm không tạp tiếng (Ctrl+Alt+N)",
            hint_mute: "Ngắt tiếng micro ngay lập tức (Ctrl+Alt+M)",
            hint_hide: "Thu nhỏ xuống khay hệ thống, phím tắt vẫn hoạt động",
            hint_mode: "Đổi giữa Nói, Nói+Hát, Hát v6 và Hát v7 MR-TSRC",
            hint_cut: "Chỉnh độ sâu khử ồn nền",
            hint_setup: "Kiểm tra mô hình, Equalizer APO và trạng thái micro",
            hint_settings: "Đổi phím tắt, cấu hình gõ giọng nói F8, chặn ho và mô hình",
            hint_dictate: "Bật/tắt gõ bàn phím bằng giọng nói (bấm hoặc giữ F8 để nói)",
            hint_cough_guard: "Bật/tắt cổng chặn tiếng ho & hắt hơi 0 ms (0 dB tổn hao giọng)",
            quit: "Thoát",

            hud_muted: "Mic đã tắt",
            hud_paused: "Tạm dừng lọc",
            tray_open: "Mở AudioGuard",
            tray_setup: "Thiết lập micro...",
            tray_toggle_filter: "Lọc tạp âm (Ctrl+Alt+N)",
            tray_toggle_mute: "Tắt tiếng mic (Ctrl+Alt+M)",
            tray_theme_switch: "Đổi chế độ Sáng / Tối",
            tray_lang_switch: "Chuyển sang English",
            tray_quit: "Thoát AudioGuard",
            tray_tip_muted: "AudioGuard: Mic đang tắt tiếng (Ctrl+Alt+M)",
            tray_tip_paused: "AudioGuard: Tạm dừng lọc (Ctrl+Alt+N)",
            tray_tip_active: "AudioGuard: Đang lọc tạp âm",
        },
        Lang::En => DeckStrings {
            app_name: "AudioGuard",
            toggle_theme_tip: "Switch Light / Dark appearance",
            toggle_lang_tip: "Switch Vietnamese / English",
            finish_setup_badge: "Finish setup",
            setup_link: "Setup",
            settings_link: "Settings",

            welcome_title: "Clear microphone on CPU",
            welcome_body: "Removes room noise directly on your Windows microphone while keeping speech and singing natural.",
            welcome_cta: "Set up microphone",
            welcome_skip: "Skip to controls",

            back: "Back",
            setup_title: "Set up microphone",
            setup_sub: "Click one button below — AudioGuard downloads, verifies, and installs automatically.",
            row_model_title: "Noise suppression model",
            row_model_ok: "Verified locally",
            row_model_need: "Auto-download and verify SHA-256",
            row_driver_title: "System microphone hook",
            row_driver_ok: "Default mic hooked · Click to switch mic",
            row_driver_need_mic: "Equalizer APO installed · Default mic not hooked yet",
            row_driver_need: "Auto-install Equalizer APO 1.4.2 & hook default mic",
            row_plugin_title: "AudioGuard mic filter",
            row_plugin_ok: "Connected to capture stage",
            row_plugin_obs: "Ready in OBS Studio",
            row_plugin_need: "Auto-connect filter to your physical mic",
            badge_ready: "Ready",
            badge_install: "Auto",
            badge_download: "Auto",
            badge_connect: "Auto",
            badge_connected: "Connected",
            badge_obs_ready: "OBS ready",
            badge_configure: "Switch mic",
            badge_hook_mic: "Auto-hook",
            badge_working: "Working",
            setup_auto_cta: "Auto-install & enable",
            setup_auto_busy: "Installing automatically...",
            setup_done_ready: "Open controls",
            setup_done_later: "Skip to controls",

            status_muted: "Microphone muted",
            status_paused: "Filter paused",
            status_active: "Noise removal active",
            status_voice: "Voice",
            status_balanced: "Balanced",
            status_singing: "Singing v6",
            status_singing_v7: "Singing v7",
            sub_muted: "Press Ctrl+Alt+M to unmute microphone",
            sub_paused: "Raw mic audio passing through (Ctrl+Alt+N)",
            sub_active_live: "Filtering live via Equalizer APO / OBS",
            sub_active_wait: "Waiting for microphone capture",
            act_test_mic: "Test mic",
            act_done_rec: "Done",
            act_play_raw: "Raw",
            act_play_clean: "Filtered",
            act_re_record: "Retake",
            act_stop_test: "Stop",
            audition_rec_title: "Recording sample...",
            audition_ready_title: "Sample recorded",
            audition_raw_title: "Playing: Raw (unfiltered)",
            audition_clean_title: "Playing: Filtered",
            audition_raw_sub: "Original unprocessed mic audio · Click 'Filtered' to compare",
            audition_clean_sub: "Denoised with active mode (switch mode & replay to compare)",
            audition_no_model_title: "Denoising model unavailable",
            audition_no_model_sub: "Open Setup to verify or download the denoising model",
            hint_test_mic: "Record up to 15 s in RAM and replay Raw vs Filtered",
            hint_play_raw: "Replay original unprocessed microphone recording",
            hint_play_clean: "Replay denoised audio with your active Mode & Cut",

            act_mute: "Mute",
            act_unmute: "Unmute",
            act_pause_filter: "Pause",
            act_resume_filter: "Resume",
            act_dictate_on: "F8 Active",
            act_dictate_off: "Voice F8",
            act_hide_tray: "Tray",

            sec_mode: "Mode",
            mode_voice: "Voice",
            mode_balanced: "Balanced",
            mode_singing: "Sing v6",
            mode_singing_v7: "Sing v7",

            sec_cut: "Noise cut",
            cut_max: "Max",
            cut_natural: "Natural",
            cut_light: "Light",

            hint_default: "Shortcuts: Ctrl+Alt+N filter, M mute, S mode",
            hint_filter: "Smooth click-free filter toggle (Ctrl+Alt+N)",
            hint_mute: "Instant streamer mic mute (Ctrl+Alt+M)",
            hint_hide: "Keep running quietly in the system tray",
            hint_mode: "Switch Voice, Balanced, Sing v6, and Sing v7 MR-TSRC",
            hint_cut: "Adjust background noise attenuation",
            hint_setup: "Verify model weights and microphone connection",
            hint_settings: "Customize shortcuts, F8 voice typing, cough guard, and weights",
            hint_dictate: "Toggle voice-to-keyboard dictation (tap or hold F8 to speak)",
            hint_cough_guard: "Toggle 0 ms cough & sneeze burst guard (0 dB voice loss)",
            quit: "Quit",

            hud_muted: "Mic muted",
            hud_paused: "Filter paused",
            tray_open: "Open AudioGuard",
            tray_setup: "Set up microphone...",
            tray_toggle_filter: "Noise filter (Ctrl+Alt+N)",
            tray_toggle_mute: "Mute microphone (Ctrl+Alt+M)",
            tray_theme_switch: "Switch Light / Dark mode",
            tray_lang_switch: "Chuyển sang Tiếng Việt",
            tray_quit: "Quit AudioGuard",
            tray_tip_muted: "AudioGuard: Microphone muted (Ctrl+Alt+M)",
            tray_tip_paused: "AudioGuard: Filter paused (Ctrl+Alt+N)",
            tray_tip_active: "AudioGuard: Noise removal active",
        },
    }
}

pub const fn setup_strings(lang: Lang) -> SetupStrings {
    match lang {
        Lang::Vi => SetupStrings {
            brand: "Cài đặt AudioGuard",
            maint_title: "AudioGuard đã cài đặt",
            preparing: "Đang chuẩn bị cài đặt",
            downloading: "Đang tải AudioGuard",
            extracting: "Đang giải nén gói cài đặt",
            extracting_verified: "Đã xác thực chữ ký SHA-256",
            downloading_models: "Đang tải mô hình lọc ồn",
            downloading_models_sub: "Tải 9 MB trọng số MIT và kiểm tra chữ ký SHA-256",
            verifying_model: "Đang kiểm tra mô hình lọc ồn",
            verifying_checksums: "Đối chiếu mã băm toàn vẹn",
            installing: "Đang cài đặt AudioGuard",
            finishing: "Đang hoàn tất thiết lập",
            ready_title: "Hoàn tất",
            ready_sub: "AudioGuard đã sẵn sàng sử dụng.",
            removing_title: "Đang gỡ AudioGuard",
            restoring_audio: "Khôi phục cấu hình âm thanh gốc",
            cleaning_shortcuts: "Dọn dẹp lối tắt và cấu hình",
            removed_title: "Đã gỡ AudioGuard",
            removed_sub: "Mọi cấu hình âm thanh đã được khôi phục.",
            failed_title: "Không thể hoàn tất cài đặt",
            preview_err_sub: "Không thể kết nối GitHub Releases. Vui lòng kiểm tra mạng.",
            btn_launch: "Mở AudioGuard",
            btn_repair: "Cập nhật / Sửa",
            btn_finish: "Hoàn tất cài",
            btn_uninstall: "Gỡ cài đặt",
            btn_retry: "Thử lại",
            btn_close: "Đóng",
            btn_open_log: "Xem nhật ký",
        },
        Lang::En => SetupStrings {
            brand: "AudioGuard Setup",
            maint_title: "AudioGuard is installed",
            preparing: "Preparing AudioGuard",
            downloading: "Downloading AudioGuard",
            extracting: "Extracting AudioGuard",
            extracting_verified: "SHA-256 signature verified",
            downloading_models: "Downloading noise model",
            downloading_models_sub: "Fetching 9 MB MIT weights and verifying SHA-256",
            verifying_model: "Verifying noise suppression model",
            verifying_checksums: "Checking integrity digests",
            installing: "Installing AudioGuard",
            finishing: "Finishing setup",
            ready_title: "Ready",
            ready_sub: "AudioGuard has been installed.",
            removing_title: "Removing AudioGuard",
            restoring_audio: "Restoring original audio configuration",
            cleaning_shortcuts: "Cleaning up shortcuts and registry",
            removed_title: "AudioGuard removed",
            removed_sub: "Original audio settings have been restored.",
            failed_title: "Installation failed",
            preview_err_sub: "Could not reach GitHub Releases. Check your network connection.",
            btn_launch: "Open AudioGuard",
            btn_repair: "Repair / Update",
            btn_finish: "Finish setup",
            btn_uninstall: "Uninstall",
            btn_retry: "Retry",
            btn_close: "Close",
            btn_open_log: "Open log",
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_languages_have_non_empty_strings() {
        for lang in [Lang::Vi, Lang::En] {
            let d = deck_strings(lang);
            assert!(!d.welcome_title.is_empty());
            assert!(!d.welcome_body.is_empty());
            assert!(!d.act_mute.is_empty());
            assert!(!d.mode_voice.is_empty());
            assert!(!d.cut_natural.is_empty());
            let s = setup_strings(lang);
            assert!(!s.brand.is_empty());
            assert!(!s.ready_title.is_empty());
            assert!(!s.btn_close.is_empty());
        }
        assert_eq!(Lang::from_win32_langid(0x042A), Lang::Vi);
        assert_eq!(Lang::from_win32_langid(0x0409), Lang::En);
    }
}
