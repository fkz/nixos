{
  inputs = {
    # This is pointing to an unstable release.
    # If you prefer a stable release instead, you can this to the latest number shown here: https://nixos.org/download
    # i.e. nixos-24.11
    # Use `nix flake update` to update the flake to the latest revision of the chosen release channel.
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    nixpkgs-unstable.url = "github:NixOS/nixpkgs/nixos-unstable";
    chatgpt-pr = {
      url = "github:Moraxyc/nixpkgs/chatgpt-linux";
      flake = false;
    };
    #nixos-hardware.url = "github:fkz/nixos-hardware/master";
    nixos-hardware.url = "github:NixOS/nixos-hardware/master";
    nixos-hardware.inputs.nixpkgs.follows = "nixpkgs";
    ai-controller.url = "github:fkz/ai-controller";
    ai-controller.inputs.nixpkgs.follows = "nixpkgs";
    hermes-agent.url = "github:fkz/hermes-agent";
    hermes-agent.inputs.nixpkgs.follows = "nixpkgs";
    gufo.url = "github:fkz/gufo/57e7300336b751c56705d8754980cbee1330ac82";
    gufo-nano.url = "github:gufo-org/gufo/v0.46.0";
    llama-cpp.url = "github:ggml-org/llama.cpp/v1.3.0";
  };
  outputs = inputs@{ self, nixpkgs, nixos-hardware, ... }: {
    # NOTE: 'nixos' is the default hostname
    packages.x86_64-linux = let
      npu = import ./npu { pkgs = nixpkgs.legacyPackages.x86_64-linux; };
      llamaPkgs = inputs.llama-cpp.inputs.nixpkgs.legacyPackages.x86_64-linux;
      mkLlama = { useVulkan ? false, useRocm ? false }:
        (inputs.llama-cpp.packages.x86_64-linux.default.override {
          llamaVersion = "1.3.0";
          inherit useVulkan useRocm;
          # ROCm 7.2 ships RDNA 3.5 BLAS kernels for gfx1150, but not gfx1152.
          rocmGpuTargets = "gfx1150";
        }).overrideAttrs (old: {
          cmakeFlags = old.cmakeFlags ++ [
            "-DLLAMA_BUILD_TESTS=OFF"
            "-DLLAMA_BUILD_EXAMPLES=OFF"
          ] ++ map (feature: "-DGGML_${feature}=ON") [
            # Nix sets SOURCE_DATE_EPOCH, so GGML otherwise disables x86 SIMD.
            # Target the laptop CPU explicitly, independently of the builder.
            "SSE42" "AVX" "AVX2" "FMA" "F16C" "BMI2"
            "AVX512" "AVX512_VBMI" "AVX512_VNNI" "AVX512_BF16"
          ];
        });
      llama-cpp-vulkan = mkLlama { useVulkan = true; };
      llama-cpp-hip = mkLlama { useRocm = true; };
    in (import ./nemochonk.nix { inherit inputs; }) // {
      inherit llama-cpp-vulkan llama-cpp-hip;
      # Keep HIP separate so backend comparisons use explicit command names.
      llama-hip = llamaPkgs.runCommand "llama-hip" {
        nativeBuildInputs = [ llamaPkgs.makeWrapper ];
        passthru.package = llama-cpp-hip;
        meta.mainProgram = "llama-cli-hip";
      } ''
        mkdir -p "$out/bin"
        for command in llama llama-cli llama-server llama-bench; do
          makeWrapper "${llama-cpp-hip}/bin/$command" "$out/bin/$command-hip" \
            --set-default HSA_OVERRIDE_GFX_VERSION 11.5.0
        done
      '';
      avalon = inputs.nixpkgs-unstable.legacyPackages.x86_64-linux.callPackage ./avalon.nix { };
      avalon-hip-unwrapped = self.packages.x86_64-linux.avalon.override {
        rocmSupport = true;
        # This machine is gfx1152; ROCm's BLAS kernels require gfx1150 compatibility.
        rocmGpuTargets = [ "gfx1150" ];
      };
      avalon-hip = let
        pkgs = inputs.nixpkgs-unstable.legacyPackages.x86_64-linux;
        package = self.packages.x86_64-linux.avalon-hip-unwrapped;
      in pkgs.symlinkJoin {
        name = "avalon-hip";
        paths = [ package ];
        nativeBuildInputs = [ pkgs.makeWrapper ];
        postBuild = ''
          for executable in "$out"/bin/avalon*; do
            wrapProgram "$executable" --set-default HSA_OVERRIDE_GFX_VERSION 11.5.0
          done
        '';
        inherit (package) meta;
      };
      ai-controller = inputs.ai-controller.packages.x86_64-linux.ai-controller;
      atomic-chat = nixpkgs.legacyPackages.x86_64-linux.callPackage ./atomic-chat.nix { };
      pi-gui = nixpkgs.legacyPackages.x86_64-linux.callPackage ./pi-gui.nix { };
      # Native Radeon 840M build with the Qwen4 extension selected explicitly.
      gufo = (inputs.gufo.packages.x86_64-linux.gfx1152.override {
        loomRuntime = null;
      }).overrideAttrs (old: {
        cmakeFlags = old.cmakeFlags ++ [ "-DGUFO_EXTENSIONS=qwen4_35b_a3b" ];
        # The full package check expects the excluded DeepSeek extension's license.
        doInstallCheck = false;
      });
      npu-runtime = npu.runtime;
      npu-tools = npu.tools;
      llama-npu-kernels = (import ./npu/llama-prefill { pkgs = nixpkgs.legacyPackages.x86_64-linux; inherit npu; }).kernels;
    };

    checks.x86_64-linux.nemochonk = import ./tests/nemochonk.nix {
      pkgs = inputs.llama-cpp.inputs.nixpkgs.legacyPackages.x86_64-linux;
      packages = self.packages.x86_64-linux;
    };

    nixosConfigurations.nixos = nixpkgs.lib.nixosSystem {
      specialArgs = { inherit inputs; };
      modules = [
        ./configuration.nix
        nixos-hardware.nixosModules.framework-amd-ai-300-series
        {
          environment.systemPackages = with self.packages.x86_64-linux; [ gufo ai-controller ];
          # Keep the private input available for rebuilds without GitHub credentials.
          system.extraDependencies = [ inputs.ai-controller.outPath ];
        }
      ];
    };
  };
}
