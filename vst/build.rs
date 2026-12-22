fn main() {
    #[cfg(target_env = "msvc")]
    {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        println!("cargo:rerun-if-changed=audioguard_vst.def");
        println!("cargo:rustc-cdylib-link-arg=/DEF:{manifest_dir}\\audioguard_vst.def");
    }
}
