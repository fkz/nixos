{ inputs }:
let
  system = "x86_64-linux";
  pkgs = inputs.llama-cpp.inputs.nixpkgs.legacyPackages.${system};
  gufo = inputs.gufo-nano.packages.${system}.default;
  rocm10 = inputs.gufo-nano.inputs.nixpkgs-rocm10.legacyPackages.${system}.rocmPackages_10;

  # Port the gfx1152 build to Gufo's multi-target package. Keep the driver's
  # real GPU identity for the native kernels, BLAS and persistent caches.
  nativeGufo = (gufo.override {
    gpuTargets = [ "gfx1152" ];
    rocmPackages = rocm10.gfx1152;
    loomRuntime = null;
    iron = null;
  }).overrideAttrs (old: {
    patches = (old.patches or []) ++ [ ./patches/gufo-nemochonk-gfx1152.patch ];
    cmakeFlags = old.cmakeFlags ++ [ "-DGUFO_EXTENSIONS=nemochonk_nano" ];
    # Keep upstream's checks, adapting the selection mode and replacing the
    # DeepSeek-only license assertion with a check of the actual extension set.
    installCheckPhase = builtins.replaceStrings
      [
        "Extension selection: discovery"
        "test -f $out/share/licenses/gufo/third-party/LICENSE.ds4"
      ]
      [
        "Extension selection: explicit"
        ''
          python3 -c '
          import json
          extensions = json.load(open("extensions.json"))["builtExtensions"]
          assert [e["name"] for e in extensions] == ["nemochonk_nano"]
          '
        ''
      ]
      old.installCheckPhase;
  });
in {
  gufo-nemochonk = pkgs.runCommand "gufo-nemochonk" {
    nativeBuildInputs = [ pkgs.makeWrapper ];
    passthru.package = nativeGufo;
    meta.mainProgram = "gufo-nemochonk";
  } ''
    makeWrapper ${nativeGufo}/bin/gufo "$out/bin/gufo-nemochonk" \
      --unset HSA_OVERRIDE_GFX_VERSION
  '';
}
