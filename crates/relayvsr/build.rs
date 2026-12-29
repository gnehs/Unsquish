//! Compiles the Objective-C side of `src/fast.rs`.

fn main() {
    println!("cargo:rerun-if-changed=src/fast.m");
    // The classes are new in macOS 26 and link weakly: `isSupported` is false where they are missing.
    cc::Build::new().file("src/fast.m").flag("-fobjc-arc").flag("-Wno-unguarded-availability-new").compile("fast");
    for framework in ["Accelerate", "CoreMedia", "CoreVideo", "Foundation", "VideoToolbox"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
