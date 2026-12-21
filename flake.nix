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
  };
  outputs = inputs@{ self, nixpkgs, nixos-hardware, ... }: {
    # NOTE: 'nixos' is the default hostname
    packages.x86_64-linux = let
      npu = import ./npu { pkgs = nixpkgs.legacyPackages.x86_64-linux; };
    in {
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
      llama-hip = (builtins.head (builtins.filter (p: p.name == "llama-hip") self.nixosConfigurations.nixos.config.environment.systemPackages));
      llama-cpp-hip = self.packages.x86_64-linux.llama-hip.package;
      llama-npu = builtins.head (builtins.filter (p: p.name == "llama-npu") self.nixosConfigurations.nixos.config.environment.systemPackages);
      llama-npu-kernels = (import ./npu/llama-prefill { pkgs = nixpkgs.legacyPackages.x86_64-linux; inherit npu; }).kernels;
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
