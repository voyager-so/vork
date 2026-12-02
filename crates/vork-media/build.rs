#[path = "build_avformat.rs"]
mod avformat;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(vork_avformat)");
    println!("cargo:rerun-if-changed=native");
    let mut native = cc::Build::new();
    if avformat::configure(&mut native).is_some() {
        native.file("native/inspection.c").compile("vork_media_inspection");
        println!("cargo:rustc-cfg=vork_avformat");
    }
}
