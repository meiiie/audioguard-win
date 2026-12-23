use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    #[cfg(target_env = "msvc")]
    {
        let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        println!("cargo:rerun-if-changed=audioguard_vst.def");
        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rustc-cdylib-link-arg=/DEF:{manifest_dir}\\audioguard_vst.def");

        // Procedurally generate 8-resolution AudioGuard x The Wiii Lab Neko Peek icon
        // (16, 20, 24, 32, 48, 64, 128 px DIB + 256 px PNG) inside OUT_DIR — zero binary files in Git.
        let ico_path = out_dir.join("audioguard.ico");
        fs::write(&ico_path, build_audioguard_ico()).expect("write audioguard.ico");

        let manifest_path = out_dir.join("audioguard.manifest");
        fs::write(&manifest_path, WINDOWS_MANIFEST).expect("write audioguard.manifest");

        if let Some(rc_exe) = find_rc_exe() {
            compile_res(
                &rc_exe,
                &out_dir,
                "audioguard_deck",
                "AudioGuard",
                "AudioGuard Real-Time Microphone Denoiser",
                "audioguard_deck.exe",
            );
            compile_res(
                &rc_exe,
                &out_dir,
                "AudioGuardSetup",
                "AudioGuard Setup",
                "AudioGuard 1-Click Installer",
                "AudioGuardSetup.exe",
            );
        } else {
            println!(
                "cargo:warning=Windows SDK rc.exe not found; skipping PE icon/version resources"
            );
        }
    }
}

#[cfg(target_env = "msvc")]
const WINDOWS_MANIFEST: &str = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity version="0.1.0.0" processorArchitecture="amd64" name="TheWiiiLab.AudioGuard" type="win32"/>
  <description>AudioGuard Real-Time Microphone Denoiser</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
    </windowsSettings>
  </application>
</assembly>
"#;

#[cfg(target_env = "msvc")]
fn compile_res(
    rc_exe: &Path,
    out_dir: &Path,
    bin_name: &str,
    product_name: &str,
    file_desc: &str,
    orig_name: &str,
) {
    let rc_path = out_dir.join(format!("{bin_name}.rc"));
    let res_path = out_dir.join(format!("{bin_name}.res"));
    let rc_content = format!(
        r#"1 ICON "audioguard.ico"
1 24 "audioguard.manifest"
1 VERSIONINFO
FILEVERSION 0,1,0,0
PRODUCTVERSION 0,1,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "The Wiii Lab\0"
            VALUE "FileDescription", "{file_desc}\0"
            VALUE "FileVersion", "0.1.0.0\0"
            VALUE "InternalName", "{bin_name}\0"
            VALUE "LegalCopyright", "Copyright (c) 2026 The Wiii Lab (Apache-2.0)\0"
            VALUE "OriginalFilename", "{orig_name}\0"
            VALUE "ProductName", "{product_name}\0"
            VALUE "ProductVersion", "0.1.0\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#
    );
    fs::write(&rc_path, rc_content).expect("write rc file");
    let status = Command::new(rc_exe)
        .current_dir(out_dir)
        .args(["/nologo", "/fo"])
        .arg(&res_path)
        .arg(&rc_path)
        .status()
        .expect("invoke rc.exe");
    assert!(
        status.success(),
        "rc.exe failed for {bin_name} with status {status}"
    );
    println!("cargo:rustc-link-arg-bin={bin_name}={}", res_path.display());
}

#[cfg(target_env = "msvc")]
fn find_rc_exe() -> Option<PathBuf> {
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("rc.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let kits_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(kits_bin) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for dir in versions.into_iter().rev() {
            let cand = dir.join("x64").join("rc.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

#[cfg(target_env = "msvc")]
fn build_audioguard_ico() -> Vec<u8> {
    let polys = NekoPolys::build();
    let dib_sizes: &[u32] = &[16, 20, 24, 32, 48, 64, 128];
    let mut entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(dib_sizes.len() + 1);
    for &sz in dib_sizes {
        let rgba = render_brand_rgba(sz, &polys);
        entries.push((sz, encode_ico_dib(sz, &rgba)));
    }
    // 256x256 PNG-in-ICO entry for crisp Windows 11 Extra Large Explorer & Installer icons
    let rgba256 = render_brand_rgba(256, &polys);
    entries.push((256, encode_png_rgba(256, 256, &rgba256)));

    let count = entries.len() as u16;
    let mut out = Vec::new();
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());

    let mut offset = 6u32 + u32::from(count) * 16;
    for &(sz, ref data) in &entries {
        let dim = if sz >= 256 { 0u8 } else { sz as u8 };
        out.extend_from_slice(&[dim, dim, 0, 0]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
    }
    for (_, data) in entries {
        out.extend_from_slice(&data);
    }
    out
}

#[cfg(target_env = "msvc")]
struct NekoPolys {
    tail_back: Vec<(f32, f32)>,
    body: Vec<(f32, f32)>,
    tail_front: Vec<(f32, f32)>,
}

#[cfg(target_env = "msvc")]
impl NekoPolys {
    fn build() -> Self {
        Self {
            tail_back: parse_cubics(
                "M28 148C20 104 43 70 82 57c38-13 91-10 125 16 28 22 37 60 25 94-14 42-53 62-105 61-54-1-91-30-99-80Z",
            ),
            body: parse_cubics(
                "M61 133c-7-22-6-53 1-77 5-18 18-25 34-15 21-11 49-14 76-8 10-18 28-18 37 1 10 21 12 52 4 78-8 26-36 42-72 43-36 1-70-7-80-22Z",
            ),
            tail_front: parse_cubics(
                "M31 136c31 23 72 38 117 41 33 2 61-7 84-29 3 24-7 47-29 62-23 16-59 22-100 16-43-6-71-31-77-63-2-10 0-19 5-27Z",
            ),
        }
    }
}

/// Renders top-down RGBA (`[r,g,b,a]`) of the AudioGuard x The Wiii Lab squircle app icon:
/// warm charcoal squircle (#242424), Sky-Cobalt outer acoustic shield arc, and exact
/// 4x4-SSAA canonical Neko Peek on-dark mark (`BRAND_SYSTEM.md`).
#[cfg(target_env = "msvc")]
fn render_brand_rgba(sz: u32, polys: &NekoPolys) -> Vec<u8> {
    let n = sz as usize;
    let mut out = vec![0u8; n * n * 4];
    let half = sz as f32 * 0.5;
    let inv = 1.0 / (sz as f32 * 0.465);

    // 1. Warm Charcoal squircle + delicate Sky-Cobalt acoustic shield rim
    for y in 0..n {
        let ny = (y as f32 + 0.5 - half) * inv;
        for x in 0..n {
            let nx = (x as f32 + 0.5 - half) * inv;
            let sq = (nx.abs().powf(4.4) + ny.abs().powf(4.4)).powf(1.0 / 4.4);
            let edge_cov = ((1.0 - sq) * (sz as f32 * 0.44) + 0.5).clamp(0.0, 1.0);
            if edge_cov <= 0.002 {
                continue;
            }
            // Warm charcoal studio depth with subtle vertical sheen
            let sheen = (0.5 - ny * 0.5).clamp(0.0, 1.0);
            let mut r = 32.0 + sheen * 11.0;
            let mut g = 31.0 + sheen * 10.0;
            let mut b = 30.0 + sheen * 10.0;

            // Subtle Sky (#BBDDF2) -> Cobalt acoustic rim framing the squircle
            let rim_d = (sq - 0.945).abs();
            let rim_w = (0.048 + 1.1 / sz as f32).min(0.11);
            let rim = (1.0 - rim_d / rim_w).clamp(0.0, 1.0);
            if rim > 0.0 {
                let sky_t = (0.5 + 0.5 * (nx * 0.7 - ny * 0.7)).clamp(0.0, 1.0);
                let rr = 78.0 * (1.0 - sky_t) + 187.0 * sky_t;
                let gg = 142.0 * (1.0 - sky_t) + 221.0 * sky_t;
                let bb = 243.0 * (1.0 - sky_t) + 242.0 * sky_t;
                let ra = rim * rim * 0.78;
                r = r * (1.0 - ra) + rr * ra;
                g = g * (1.0 - ra) + gg * ra;
                b = b * (1.0 - ra) + bb * ra;
            }

            let idx = (y * n + x) * 4;
            out[idx] = r.round().clamp(0.0, 255.0) as u8;
            out[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[idx + 3] = (edge_cov * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    // 2. Canonical Neko Peek on-dark mark with >= 1 eye-width clear space (`scale = 0.76`)
    let scale = (sz as f32 * 0.76) / 256.0;
    let ox = half - 128.0 * scale;
    let oy = half - 128.0 * scale;
    paint_poly_rgba(
        &mut out,
        n,
        &polys.tail_back,
        ox,
        oy,
        scale,
        [0x66, 0x63, 0x63],
    );
    paint_poly_rgba(&mut out, n, &polys.body, ox, oy, scale, [0xF5, 0xF0, 0xE6]);
    paint_poly_rgba(
        &mut out,
        n,
        &polys.tail_front,
        ox,
        oy,
        scale,
        [0x85, 0x80, 0x80],
    );
    paint_ellipse_rgba(
        &mut out,
        n,
        ox + 111.0 * scale,
        oy + 103.0 * scale,
        10.0 * scale,
        15.0 * scale,
        [0x2A, 0x29, 0x28],
    );
    paint_ellipse_rgba(
        &mut out,
        n,
        ox + 157.0 * scale,
        oy + 100.0 * scale,
        10.0 * scale,
        15.0 * scale,
        [0x2A, 0x29, 0x28],
    );
    out
}

#[cfg(target_env = "msvc")]
fn paint_poly_rgba(
    rgba: &mut [u8],
    n: usize,
    poly: &[(f32, f32)],
    ox: f32,
    oy: f32,
    scale: f32,
    col: [u8; 3],
) {
    let inv_s = 1.0 / scale;
    let mut xs = Vec::with_capacity(16);
    for y in 0..n {
        for x in 0..n {
            let idx = (y * n + x) * 4;
            if rgba[idx + 3] == 0 {
                continue;
            }
            let mut hits = 0u8;
            for &sy in &[0.125f32, 0.375, 0.625, 0.875] {
                let py = (y as f32 + sy - oy) * inv_s;
                xs.clear();
                let mut prev = poly[poly.len() - 1];
                for &curr in poly {
                    if (prev.1 <= py && curr.1 > py) || (curr.1 <= py && prev.1 > py) {
                        let t = (py - prev.1) / (curr.1 - prev.1);
                        xs.push(ox + (prev.0 + t * (curr.0 - prev.0)) * scale);
                    }
                    prev = curr;
                }
                if xs.len() < 2 {
                    continue;
                }
                xs.sort_unstable_by(f32::total_cmp);
                for &sx in &[0.125f32, 0.375, 0.625, 0.875] {
                    let px = x as f32 + sx;
                    for pair in xs.chunks_exact(2) {
                        if px >= pair[0] && px <= pair[1] {
                            hits += 1;
                            break;
                        }
                    }
                }
            }
            if hits > 0 {
                let a = hits as f32 / 16.0;
                let inv = 1.0 - a;
                for c in 0..3 {
                    rgba[idx + c] = (rgba[idx + c] as f32 * inv + col[c] as f32 * a).round() as u8;
                }
            }
        }
    }
}

#[cfg(target_env = "msvc")]
fn paint_ellipse_rgba(rgba: &mut [u8], n: usize, cx: f32, cy: f32, rx: f32, ry: f32, col: [u8; 3]) {
    let rx = rx.max(0.55);
    let ry = ry.max(0.55);
    let aa_s = rx.min(ry);
    let x0 = ((cx - rx - 1.5).floor() as i32).max(0) as usize;
    let x1 = ((cx + rx + 1.5).ceil() as i32).min(n as i32 - 1) as usize;
    let y0 = ((cy - ry - 1.5).floor() as i32).max(0) as usize;
    let y1 = ((cy + ry + 1.5).ceil() as i32).min(n as i32 - 1) as usize;
    for y in y0..=y1 {
        let ny = (y as f32 + 0.5 - cy) / ry;
        for x in x0..=x1 {
            let nx = (x as f32 + 0.5 - cx) / rx;
            let cov = ((1.0 - (nx * nx + ny * ny).sqrt()) * aa_s + 0.5).clamp(0.0, 1.0);
            if cov > 0.002 {
                let idx = (y * n + x) * 4;
                let inv = 1.0 - cov;
                for c in 0..3 {
                    rgba[idx + c] =
                        (rgba[idx + c] as f32 * inv + col[c] as f32 * cov).round() as u8;
                }
            }
        }
    }
}

#[cfg(target_env = "msvc")]
fn parse_cubics(d: &str) -> Vec<(f32, f32)> {
    let bytes = d.as_bytes();
    let mut pos = 0usize;
    let next_num = |p: &mut usize| -> Option<f32> {
        while *p < bytes.len() && matches!(bytes[*p], b' ' | b',' | b'\t' | b'\n' | b'\r') {
            *p += 1;
        }
        let s = *p;
        if *p < bytes.len() && matches!(bytes[*p], b'+' | b'-') {
            *p += 1;
        }
        let mut d_ok = false;
        while *p < bytes.len() && (bytes[*p].is_ascii_digit() || bytes[*p] == b'.') {
            if bytes[*p].is_ascii_digit() {
                d_ok = true;
            }
            *p += 1;
        }
        if !d_ok {
            *p = s;
            return None;
        }
        std::str::from_utf8(&bytes[s..*p]).ok()?.parse().ok()
    };
    let mut pts = Vec::new();
    let mut cmd = 0u8;
    let (mut cx, mut cy) = (0.0f32, 0.0f32);
    while pos < bytes.len() {
        while pos < bytes.len() && matches!(bytes[pos], b' ' | b',' | b'\t' | b'\n' | b'\r') {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
            cmd = bytes[pos];
            pos += 1;
        }
        match cmd {
            b'M' => {
                let (Some(x), Some(y)) = (next_num(&mut pos), next_num(&mut pos)) else {
                    break;
                };
                cx = x;
                cy = y;
                pts.push((cx, cy));
            }
            b'C' | b'c' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x3), Some(y3)) = (
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                    next_num(&mut pos),
                ) else {
                    break;
                };
                let (p1x, p1y, p2x, p2y, p3x, p3y) = if cmd == b'c' {
                    (cx + x1, cy + y1, cx + x2, cy + y2, cx + x3, cy + y3)
                } else {
                    (x1, y1, x2, y2, x3, y3)
                };
                for i in 1..=12 {
                    let t = i as f32 / 12.0;
                    let u = 1.0 - t;
                    pts.push((
                        u * u * u * cx
                            + 3.0 * u * u * t * p1x
                            + 3.0 * u * t * t * p2x
                            + t * t * t * p3x,
                        u * u * u * cy
                            + 3.0 * u * u * t * p1y
                            + 3.0 * u * t * t * p2y
                            + t * t * t * p3y,
                    ));
                }
                cx = p3x;
                cy = p3y;
            }
            _ => break,
        }
    }
    pts
}

#[cfg(target_env = "msvc")]
fn encode_ico_dib(sz: u32, rgba: &[u8]) -> Vec<u8> {
    let n = sz as usize;
    let and_stride = n.div_ceil(32) * 4;
    let pixel_bytes = n * n * 4;
    let and_bytes = and_stride * n;
    let mut buf = Vec::with_capacity(40 + pixel_bytes + and_bytes);
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(sz as i32).to_le_bytes());
    buf.extend_from_slice(&((sz * 2) as i32).to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&((pixel_bytes + and_bytes) as u32).to_le_bytes());
    buf.extend_from_slice(&[0u8; 16]);
    let mut and_mask = vec![0u8; and_bytes];
    for row in 0..n {
        let src_y = n - 1 - row;
        for x in 0..n {
            let s = (src_y * n + x) * 4;
            let (r, g, b, a) = (rgba[s], rgba[s + 1], rgba[s + 2], rgba[s + 3]);
            buf.extend_from_slice(&[b, g, r, a]);
            if a < 128 {
                and_mask[row * and_stride + (x / 8)] |= 1 << (7 - (x % 8));
            }
        }
    }
    buf.extend_from_slice(&and_mask);
    buf
}

/// Pure-Rust RFC 1950 zlib-stored PNG encoder (zero external crate deps) for 256x256 ICO frame.
#[cfg(target_env = "msvc")]
fn encode_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize * 4 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0); // filter type 0 (None)
        let row_s = y * w as usize * 4;
        raw.extend_from_slice(&rgba[row_s..row_s + w as usize * 4]);
    }
    let mut z = Vec::with_capacity(raw.len() + 64);
    z.extend_from_slice(&[0x78, 0x01]); // zlib header (no compression)
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, ch) in chunks.iter().enumerate() {
        z.push(u8::from(i + 1 == chunks.len()));
        let len = ch.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(ch);
    }
    z.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

    let mut png = Vec::with_capacity(z.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &z);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(target_env = "msvc")]
fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let m = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & m);
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}
