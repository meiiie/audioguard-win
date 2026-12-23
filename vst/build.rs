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

        // Procedurally generate bespoke multi-resolution AudioGuard icon (16/32/48/64 px)
        // inside OUT_DIR so zero binary assets ever enter Git source control.
        let ico_path = out_dir.join("audioguard.ico");
        let ico_bytes = build_audioguard_ico();
        fs::write(&ico_path, ico_bytes).expect("write audioguard.ico");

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

/// Builds a multi-resolution 32-bit BGRA Windows ICO (16, 32, 48, 64 px) showing
/// AudioGuard's obsidian disc, glowing sapphire harmonic ring, and centered condenser mic.
#[cfg(target_env = "msvc")]
fn build_audioguard_ico() -> Vec<u8> {
    let sizes: &[u32] = &[16, 32, 48, 64];
    let mut images: Vec<(u32, Vec<u8>)> = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        images.push((sz, render_ico_dib(sz)));
    }

    let count = images.len() as u16;
    let mut out = Vec::new();
    // ICONDIR header
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());

    let mut offset = 6u32 + u32::from(count) * 16;
    for &(sz, ref data) in &images {
        let dim = if sz >= 256 { 0u8 } else { sz as u8 };
        out.push(dim);
        out.push(dim);
        out.push(0); // color count
        out.push(0); // reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bpp
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len() as u32;
    }
    for (_, data) in images {
        out.extend_from_slice(&data);
    }
    out
}

#[cfg(target_env = "msvc")]
fn render_ico_dib(sz: u32) -> Vec<u8> {
    let n = sz as usize;
    let and_stride = (n.div_ceil(32)) * 4;
    let pixel_bytes = n * n * 4;
    let and_bytes = and_stride * n;

    let mut buf = Vec::with_capacity(40 + pixel_bytes + and_bytes);
    // BITMAPINFOHEADER (biHeight = 2 * sz per ICO specification)
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(sz as i32).to_le_bytes());
    buf.extend_from_slice(&((sz * 2) as i32).to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&32u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    buf.extend_from_slice(&((pixel_bytes + and_bytes) as u32).to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());

    let mut and_mask = vec![0u8; and_bytes];
    let half = sz as f32 * 0.5;
    let inv = 1.0 / half;

    // Bottom-up BGRA rows
    for row_idx in 0..n {
        let y = (n - 1 - row_idx) as f32 + 0.5;
        let ny = (y - half) * inv; // -1..1
        for x_idx in 0..n {
            let x = x_idx as f32 + 0.5;
            let nx = (x - half) * inv; // -1..1
            let r = (nx * nx + ny * ny).sqrt();
            let px_unit = 1.0 / half;

            // Outer obsidian circle with crisp anti-aliased silhouette
            let outer_cov = ((0.94 - r) / px_unit + 0.5).clamp(0.0, 1.0);
            if outer_cov <= 0.002 {
                buf.extend_from_slice(&[0, 0, 0, 0]);
                and_mask[row_idx * and_stride + (x_idx / 8)] |= 1 << (7 - (x_idx % 8));
                continue;
            }

            // Deep obsidian base with subtle cobalt center depth
            let mut cr = 6.0f32 + (1.0 - r).max(0.0) * 14.0;
            let mut cg = 11.0f32 + (1.0 - r).max(0.0) * 26.0;
            let mut cb = 24.0f32 + (1.0 - r).max(0.0) * 58.0;

            // Glowing sapphire harmonic outer ring
            let ring_d = (r - 0.72).abs();
            let ring_halo = (1.0 - ring_d / 0.22).clamp(0.0, 1.0).powf(2.4);
            let ring_core = (1.0 - ring_d / (0.065 + px_unit * 0.6)).clamp(0.0, 1.0);
            cr += ring_halo * 24.0 + ring_core * 110.0;
            cg += ring_halo * 130.0 + ring_core * 195.0;
            cb += ring_halo * 220.0 + ring_core * 255.0;

            // Minimal centered condenser mic capsule & cradle silhouette
            let cap_dx = (nx.abs() - 0.11).max(0.0);
            let cap_dy = ((ny + 0.08).abs() - 0.14).max(0.0);
            let cap_d = (cap_dx * cap_dx + cap_dy * cap_dy).sqrt() - 0.05;
            let cap_cov = (0.5 - cap_d / px_unit).clamp(0.0, 1.0);

            let cradle_r = (nx * nx + (ny + 0.02) * (ny + 0.02)).sqrt();
            let cradle_d = if ny >= -0.02 {
                (cradle_r - 0.26).abs() - 0.036
            } else {
                1.0
            };
            let cradle_cov = (0.5 - cradle_d / px_unit).clamp(0.0, 1.0);

            let stem_cov = if (0.24..=0.40).contains(&ny) {
                (0.5 - (nx.abs() - 0.034) / px_unit).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let base_cov = if nx.abs() <= 0.17 {
                (0.5 - ((ny - 0.40).abs() - 0.034) / px_unit).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mic = cap_cov.max(cradle_cov).max(stem_cov).max(base_cov);
            if mic > 0.0 {
                cr = cr * (1.0 - mic) + 244.0 * mic;
                cg = cg * (1.0 - mic) + 249.0 * mic;
                cb = cb * (1.0 - mic) + 255.0 * mic;
            }

            let alpha = (outer_cov * 255.0).round().clamp(0.0, 255.0) as u8;
            buf.push(cb.clamp(0.0, 255.0) as u8);
            buf.push(cg.clamp(0.0, 255.0) as u8);
            buf.push(cr.clamp(0.0, 255.0) as u8);
            buf.push(alpha);
            if alpha < 128 {
                and_mask[row_idx * and_stride + (x_idx / 8)] |= 1 << (7 - (x_idx % 8));
            }
        }
    }
    buf.extend_from_slice(&and_mask);
    buf
}
