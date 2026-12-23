//! Perceptual OKLCH color engine harmonized with The Wiii Lab Warm Atelier palette.
//!
//! Bridges The Wiii Lab's canonical Milk (#F5F0E6) / Mist (#E7E3DE) / Cocoa (#2A2928) /
//! Charcoal (#1E1D1C) / Sky (#BBDDF2) material identity with optical Cobalt & Glacial Teal
//! acoustic signal pigments. Every text/surface contrast pair is verified against WCAG 2.1.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

impl Rgb {
    pub const fn to_colorref(self) -> u32 {
        (self.0 as u32) | ((self.1 as u32) << 8) | ((self.2 as u32) << 16)
    }

    pub const fn pack_bgra(self, a: u8) -> u32 {
        ((a as u32) << 24) | ((self.0 as u32) << 16) | ((self.1 as u32) << 8) | (self.2 as u32)
    }

    #[inline]
    pub fn lerp_srgb(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let inv = 1.0 - t;
        Self(
            (self.0 as f32 * inv + other.0 as f32 * t).round() as u8,
            (self.1 as f32 * inv + other.1 as f32 * t).round() as u8,
            (self.2 as f32 * inv + other.2 as f32 * t).round() as u8,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oklch {
    pub l: f32,
    pub c: f32,
    pub h_deg: f32,
}

impl Oklch {
    pub const fn new(l: f32, c: f32, h_deg: f32) -> Self {
        Self { l, c, h_deg }
    }

    pub fn to_oklab(self) -> Oklab {
        let rad = self.h_deg.to_radians();
        Oklab {
            l: self.l,
            a: self.c * rad.cos(),
            b: self.c * rad.sin(),
        }
    }

    pub fn to_rgb(self) -> Rgb {
        oklab_to_rgb(self.to_oklab())
    }
}

fn linear_to_srgb_channel(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_to_linear_channel(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.040_45 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

pub fn oklab_to_rgb(lab: Oklab) -> Rgb {
    let l_ = lab.l + 0.396_337_78 * lab.a + 0.215_803_76 * lab.b;
    let m_ = lab.l - 0.105_561_35 * lab.a - 0.063_854_17 * lab.b;
    let s_ = lab.l - 0.089_484_18 * lab.a - 1.291_485_5 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s;
    let b = -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s;

    Rgb(
        linear_to_srgb_channel(r),
        linear_to_srgb_channel(g),
        linear_to_srgb_channel(b),
    )
}

pub fn rgb_to_oklab(c: Rgb) -> Oklab {
    let r = srgb_to_linear_channel(c.0);
    let g = srgb_to_linear_channel(c.1);
    let b = srgb_to_linear_channel(c.2);

    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();

    Oklab {
        l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    }
}

pub fn lerp_oklab(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.001 {
        return a;
    }
    if t >= 0.999 {
        return b;
    }
    let la = rgb_to_oklab(a);
    let lb = rgb_to_oklab(b);
    let inv = 1.0 - t;
    oklab_to_rgb(Oklab {
        l: la.l * inv + lb.l * t,
        a: la.a * inv + lb.a * t,
        b: la.b * inv + lb.b * t,
    })
}

pub fn relative_luminance(c: Rgb) -> f32 {
    0.2126 * srgb_to_linear_channel(c.0)
        + 0.7152 * srgb_to_linear_channel(c.1)
        + 0.0722 * srgb_to_linear_channel(c.2)
}

pub fn contrast_ratio(a: Rgb, b: Rgb) -> f32 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemePref {
    Auto,
    Dark,
    Light,
}

impl ThemePref {
    pub fn resolve_is_light(self, os_light: bool) -> bool {
        match self {
            Self::Auto => os_light,
            Self::Dark => false,
            Self::Light => true,
        }
    }

    pub fn toggle_from(self, os_light: bool) -> Self {
        if self.resolve_is_light(os_light) {
            Self::Dark
        } else {
            Self::Light
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "system" => Some(Self::Auto),
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }
}

/// Complete semantic token set for Dark ("Wiii Charcoal Atelier") & Light ("Wiii Milk Porcelain").
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub light_factor: f32,
    pub bg_canvas: Rgb,
    pub bg_surface: Rgb,
    pub bg_track: Rgb,
    pub bg_hover: Rgb,
    pub bg_selected: Rgb,
    pub border_subtle: Rgb,
    pub border_strong: Rgb,
    pub specular_edge: Rgb,
    pub shadow_rgb: Rgb,

    pub ink_primary: Rgb,
    pub ink_secondary: Rgb,
    pub ink_muted: Rgb,
    pub ink_on_accent: Rgb,

    pub accent_fill: Rgb,
    pub accent_hover: Rgb,
    pub accent_soft: Rgb,
    pub focus_ring: Rgb,

    pub wave_cobalt: Rgb,
    pub wave_indigo: Rgb,
    pub wave_teal: Rgb,
    pub wave_highlight: Rgb,
    pub wave_horizon: Rgb,

    pub ok_accent: Rgb,
    pub ok_fill: Rgb,
    pub ok_ink: Rgb,

    pub warn_accent: Rgb,
    pub warn_fill: Rgb,
    pub warn_ink: Rgb,

    pub danger_fill: Rgb,
    pub danger_hover: Rgb,
    pub danger_soft: Rgb,
    pub danger_accent: Rgb,
    pub danger_ink: Rgb,
}

impl Palette {
    /// Dark — "Wiii Charcoal Atelier": warm carbon-charcoal chassis (#171615 / #21201E),
    /// Milk ivory typography (#F5F0E6), and luminous Sky-Cobalt-Teal acoustic optics.
    pub fn dark() -> Self {
        Self {
            light_factor: 0.0,
            bg_canvas: Oklch::new(0.190, 0.004, 72.0).to_rgb(),
            bg_surface: Oklch::new(0.238, 0.005, 72.0).to_rgb(),
            bg_track: Oklch::new(0.214, 0.005, 72.0).to_rgb(),
            bg_hover: Oklch::new(0.278, 0.006, 72.0).to_rgb(),
            bg_selected: Oklch::new(0.308, 0.008, 72.0).to_rgb(),
            border_subtle: Oklch::new(0.305, 0.006, 72.0).to_rgb(),
            border_strong: Oklch::new(0.390, 0.008, 72.0).to_rgb(),
            specular_edge: Rgb(0xF5, 0xF0, 0xE6),
            shadow_rgb: Rgb(6, 5, 4),

            ink_primary: Rgb(0xF5, 0xF0, 0xE6), // Canonical Wiii Milk
            ink_secondary: Oklch::new(0.805, 0.010, 75.0).to_rgb(),
            ink_muted: Oklch::new(0.665, 0.010, 74.0).to_rgb(),
            ink_on_accent: Rgb(252, 251, 248),

            accent_fill: Oklch::new(0.560, 0.178, 256.0).to_rgb(),
            accent_hover: Oklch::new(0.612, 0.172, 254.0).to_rgb(),
            accent_soft: Oklch::new(0.295, 0.044, 250.0).to_rgb(),
            focus_ring: Rgb(0xBB, 0xDD, 0xF2), // Canonical Wiii Sky

            wave_cobalt: Oklch::new(0.685, 0.165, 248.0).to_rgb(),
            wave_indigo: Oklch::new(0.665, 0.145, 272.0).to_rgb(),
            wave_teal: Oklch::new(0.790, 0.120, 184.0).to_rgb(),
            wave_highlight: Rgb(0xE8, 0xF4, 0xFC),
            wave_horizon: Oklch::new(0.560, 0.032, 242.0).to_rgb(),

            ok_accent: Oklch::new(0.770, 0.142, 162.0).to_rgb(),
            ok_fill: Oklch::new(0.275, 0.044, 164.0).to_rgb(),
            ok_ink: Oklch::new(0.845, 0.122, 162.0).to_rgb(),

            warn_accent: Oklch::new(0.815, 0.145, 78.0).to_rgb(),
            warn_fill: Oklch::new(0.285, 0.048, 76.0).to_rgb(),
            warn_ink: Oklch::new(0.880, 0.125, 80.0).to_rgb(),

            danger_fill: Oklch::new(0.550, 0.195, 22.0).to_rgb(),
            danger_hover: Oklch::new(0.605, 0.190, 22.0).to_rgb(),
            danger_soft: Oklch::new(0.275, 0.060, 20.0).to_rgb(),
            danger_accent: Oklch::new(0.715, 0.172, 22.0).to_rgb(),
            danger_ink: Oklch::new(0.815, 0.135, 22.0).to_rgb(),
        }
    }

    /// Light — "Wiii Milk & Mist Porcelain": warm Mist gallery paper (#F1EEE8), Milk cards
    /// (#FAF8F4), Cocoa ink (#2A2928), and rich optical Sapphire-Indigo-Teal acoustic ink.
    pub fn light() -> Self {
        Self {
            light_factor: 1.0,
            bg_canvas: Oklch::new(0.948, 0.008, 82.0).to_rgb(),
            bg_surface: Oklch::new(0.985, 0.005, 84.0).to_rgb(),
            bg_track: Oklch::new(0.912, 0.010, 80.0).to_rgb(),
            bg_hover: Oklch::new(0.888, 0.011, 80.0).to_rgb(),
            bg_selected: Oklch::new(0.988, 0.004, 84.0).to_rgb(),
            border_subtle: Oklch::new(0.865, 0.011, 80.0).to_rgb(),
            border_strong: Oklch::new(0.772, 0.014, 78.0).to_rgb(),
            specular_edge: Rgb(255, 254, 251),
            shadow_rgb: Rgb(42, 39, 36),

            ink_primary: Rgb(0x2A, 0x29, 0x28), // Canonical Wiii Cocoa
            ink_secondary: Oklch::new(0.450, 0.010, 74.0).to_rgb(),
            ink_muted: Oklch::new(0.510, 0.010, 74.0).to_rgb(),
            ink_on_accent: Rgb(253, 252, 250),

            accent_fill: Oklch::new(0.505, 0.185, 258.0).to_rgb(),
            accent_hover: Oklch::new(0.455, 0.190, 258.0).to_rgb(),
            accent_soft: Oklch::new(0.915, 0.032, 244.0).to_rgb(),
            focus_ring: Oklch::new(0.540, 0.175, 256.0).to_rgb(),

            wave_cobalt: Oklch::new(0.495, 0.185, 256.0).to_rgb(),
            wave_indigo: Oklch::new(0.490, 0.165, 274.0).to_rgb(),
            wave_teal: Oklch::new(0.555, 0.120, 184.0).to_rgb(),
            wave_highlight: Rgb(0xBB, 0xDD, 0xF2),
            wave_horizon: Oklch::new(0.715, 0.025, 80.0).to_rgb(),

            ok_accent: Oklch::new(0.545, 0.138, 162.0).to_rgb(),
            ok_fill: Oklch::new(0.922, 0.034, 162.0).to_rgb(),
            ok_ink: Oklch::new(0.415, 0.118, 162.0).to_rgb(),

            warn_accent: Oklch::new(0.625, 0.155, 74.0).to_rgb(),
            warn_fill: Oklch::new(0.935, 0.042, 82.0).to_rgb(),
            warn_ink: Oklch::new(0.460, 0.125, 70.0).to_rgb(),

            danger_fill: Oklch::new(0.525, 0.200, 22.0).to_rgb(),
            danger_hover: Oklch::new(0.475, 0.200, 22.0).to_rgb(),
            danger_soft: Oklch::new(0.932, 0.036, 20.0).to_rgb(),
            danger_accent: Oklch::new(0.540, 0.195, 22.0).to_rgb(),
            danger_ink: Oklch::new(0.465, 0.178, 22.0).to_rgb(),
        }
    }

    pub fn blended(light_t: f32) -> Self {
        let t = light_t.clamp(0.0, 1.0);
        if t <= 0.002 {
            return Self::dark();
        }
        if t >= 0.998 {
            return Self::light();
        }
        let d = Self::dark();
        let l = Self::light();
        let m = |a, b| lerp_oklab(a, b, t);
        Self {
            light_factor: t,
            bg_canvas: m(d.bg_canvas, l.bg_canvas),
            bg_surface: m(d.bg_surface, l.bg_surface),
            bg_track: m(d.bg_track, l.bg_track),
            bg_hover: m(d.bg_hover, l.bg_hover),
            bg_selected: m(d.bg_selected, l.bg_selected),
            border_subtle: m(d.border_subtle, l.border_subtle),
            border_strong: m(d.border_strong, l.border_strong),
            specular_edge: m(d.specular_edge, l.specular_edge),
            shadow_rgb: m(d.shadow_rgb, l.shadow_rgb),
            ink_primary: m(d.ink_primary, l.ink_primary),
            ink_secondary: m(d.ink_secondary, l.ink_secondary),
            ink_muted: m(d.ink_muted, l.ink_muted),
            ink_on_accent: m(d.ink_on_accent, l.ink_on_accent),
            accent_fill: m(d.accent_fill, l.accent_fill),
            accent_hover: m(d.accent_hover, l.accent_hover),
            accent_soft: m(d.accent_soft, l.accent_soft),
            focus_ring: m(d.focus_ring, l.focus_ring),
            wave_cobalt: m(d.wave_cobalt, l.wave_cobalt),
            wave_indigo: m(d.wave_indigo, l.wave_indigo),
            wave_teal: m(d.wave_teal, l.wave_teal),
            wave_highlight: m(d.wave_highlight, l.wave_highlight),
            wave_horizon: m(d.wave_horizon, l.wave_horizon),
            ok_accent: m(d.ok_accent, l.ok_accent),
            ok_fill: m(d.ok_fill, l.ok_fill),
            ok_ink: m(d.ok_ink, l.ok_ink),
            warn_accent: m(d.warn_accent, l.warn_accent),
            warn_fill: m(d.warn_fill, l.warn_fill),
            warn_ink: m(d.warn_ink, l.warn_ink),
            danger_fill: m(d.danger_fill, l.danger_fill),
            danger_hover: m(d.danger_hover, l.danger_hover),
            danger_soft: m(d.danger_soft, l.danger_soft),
            danger_accent: m(d.danger_accent, l.danger_accent),
            danger_ink: m(d.danger_ink, l.danger_ink),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_and_light_palettes_pass_wcag_aa_contrast() {
        for pal in [Palette::dark(), Palette::light()] {
            assert!(
                contrast_ratio(pal.ink_primary, pal.bg_canvas) >= 12.0,
                "primary text contrast too low: {}",
                contrast_ratio(pal.ink_primary, pal.bg_canvas)
            );
            assert!(
                contrast_ratio(pal.ink_secondary, pal.bg_canvas) >= 6.0,
                "secondary text contrast too low: {}",
                contrast_ratio(pal.ink_secondary, pal.bg_canvas)
            );
            assert!(
                contrast_ratio(pal.ink_muted, pal.bg_canvas) >= 4.5,
                "muted text contrast below WCAG AA: {}",
                contrast_ratio(pal.ink_muted, pal.bg_canvas)
            );
            assert!(contrast_ratio(pal.ink_on_accent, pal.accent_fill) >= 4.5);
            assert!(contrast_ratio(pal.ink_on_accent, pal.danger_fill) >= 4.5);
            assert!(contrast_ratio(pal.ok_ink, pal.ok_fill) >= 4.5);
            assert!(contrast_ratio(pal.warn_ink, pal.warn_fill) >= 4.5);
            assert!(contrast_ratio(pal.danger_ink, pal.danger_soft) >= 4.5);
        }
    }

    #[test]
    fn oklab_interpolation_is_smooth_and_exact_at_endpoints() {
        let a = Rgb(24, 23, 22);
        let b = Rgb(245, 240, 230);
        assert_eq!(lerp_oklab(a, b, 0.0), a);
        assert_eq!(lerp_oklab(a, b, 1.0), b);
        let mid = lerp_oklab(a, b, 0.5);
        assert!(mid.0 > a.0 && mid.0 < b.0);
    }
}
