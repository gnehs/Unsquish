//! Compiles the Objective-C side of `src/apple.rs`.

fn main() {
    println!("cargo:rerun-if-changed=src/apple.m");
    // The classes are new in macOS 26 and link weakly: `isSupported` is false where they are missing.
    cc::Build::new().file("src/apple.m").flag("-fobjc-arc").flag("-Wno-unguarded-availability-new").compile("apple");
    for framework in ["Accelerate", "CoreMedia", "CoreVideo", "Foundation", "VideoToolbox"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
