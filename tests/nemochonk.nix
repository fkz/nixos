# GPU-free regression test for the native target and the two llama backends.
{ pkgs, packages }:
let
  gufo = packages.gufo-nemochonk.package;
  hip = packages.llama-cpp-hip;
  vulkan = packages.llama-cpp-vulkan;
  has = package: flag: builtins.elem flag package.cmakeFlags;
in
assert has hip "-DGGML_HIP:BOOL=TRUE";
assert has hip "-DCMAKE_HIP_ARCHITECTURES:STRING=gfx1150";
assert has hip "-DGGML_AVX512=ON";
assert has vulkan "-DGGML_VULKAN:BOOL=TRUE";
assert has vulkan "-DGGML_AVX512=ON";
assert has gufo "-DCMAKE_HIP_ARCHITECTURES=gfx1152";
assert has gufo "-DGUFO_EXTENSIONS=nemochonk_nano";
assert pkgs.lib.hasInfix "Extension selection: explicit" gufo.installCheckPhase;
pkgs.runCommand "nemochonk-check" {
  nativeBuildInputs = [ pkgs.stdenv.cc pkgs.rustc pkgs.patch pkgs.cmake ];
} ''
  cp -r ${gufo.src} source
  chmod -R u+w source
  cd source
  patch --fuzz=0 -p1 < ${../patches/gufo-nemochonk-gfx1152.patch}
  # Run the real extension discovery and architecture gate without the HIP SDK.
  {
    echo 'cmake_minimum_required(VERSION 3.21)'
    echo 'project(gufo NONE)'
    sed -n '/^option(ENGINE_ENABLE_HIP /,/^# Standard ROCm installations/p' CMakeLists.txt
  } > discovery.cmake
  mv discovery.cmake CMakeLists.txt
  cmake -S . -B build -DGUFO_EXTENSIONS=nemochonk_nano -DCMAKE_HIP_ARCHITECTURES=gfx1152 > log
  grep -F 'extension mode=explicit; included=[nemochonk_nano]' log
  c++ -std=c++20 -fsyntax-only -x c++ - <<'CPP'
  #include "src/runtime/hip/arch.hpp"
  using namespace gufo::hip;
  static_assert(IsRdna35("gfx1152:xnack-"));
  static_assert(!IsRdna35("gfx1100"));
  static_assert(Rdna35PciArch("1002:1114") == "gfx1152");
  static_assert(Rdna35PciArch("1002:150e") == "gfx1150");
  static_assert(Rdna35MarketingName("gfx1152").find("Krackan") != std::string_view::npos);
  CPP
  cat > check.rs <<'RS'
  #[path = "src/runtime/diagnostics/machine_inventory/src/arch.rs"]
  mod arch;
  fn main() {
      assert!(arch::is_rdna35(b"gfx1152:xnack-"));
      assert!(!arch::is_rdna35(b"gfx1100"));
      assert_eq!(arch::pci_target(b"1002:1114"), Some("gfx1152"));
      assert_eq!(arch::memory_type("gfx1152"), "Unified");
      assert!(arch::product(b"gfx1152", b"", b"").contains("Krackan"));
  }
  RS
  rustc --edition 2024 check.rs
  ./check
  touch "$out"
''
