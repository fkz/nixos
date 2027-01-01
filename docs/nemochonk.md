# Mistral 5 Nano on the Framework laptop

Run these commands from the NixOS flake directory. `llama-cpp-vulkan` and
`llama-hip` are updated directly to llama.cpp 1.3.0 (with the older custom
Vulkan/HIP/NPU patches deferred for now). `gufo-nemochonk` stays opt-in so the
installed Qwen4 `gufo` package remains untouched. The first build can take a
long time, especially if Nix has to compile the ROCm 10.1 libraries for
gfx1152.

| Flake output | Engine | Target |
| --- | --- | --- |
| `gufo-nemochonk` | Gufo 0.46.0, Nano extension only | Experimental native gfx1152 with ROCm 10.1 |
| `llama-cpp-vulkan` | llama.cpp 1.3.0 | Vulkan or CPU (system package) |
| `llama-hip` | llama.cpp 1.3.0 | ROCm 7.2 with gfx1150 BLAS compatibility (system package) |

The Gufo patch adds Krackan Point to CMake, HIP and machine diagnostics.
It keeps the gfx1152 cache identity and uses the smaller LoRA tiles.
Only the `llama-hip` executables (`*-hip`) default to
`HSA_OVERRIDE_GFX_VERSION=11.5.0`. `gufo-nemochonk` clears that override.
The llama.cpp builds target the laptop's AVX-512 CPU explicitly.

## Check the build before downloading weights

```sh
nix build --no-link .#checks.x86_64-linux.nemochonk
nix run .#gufo-nemochonk -- diagnose --section extensions --json
nix run .#gufo-nemochonk -- diagnose --section gpu
nix shell .#llama-cpp-vulkan -c llama-server --list-devices
nix shell .#llama-hip -c llama-server-hip --list-devices
```

The check compiles the architecture detection code and checks the package
flags without a GPU. The remaining commands build the engines (or you can
activate `llama-cpp-vulkan` and `llama-hip` system-wide with
`sudo nixos-rebuild switch --flake .#nixos`). Look for `nemochonk_nano` in
Gufo's built extensions and the Radeon in the device lists.

## Start one local server

The first Gufo start downloads about 60.3 GB including the MTP layer and
vision projector. Stop it with Ctrl+C before starting another server.
The examples use the local API at `http://127.0.0.1:8080/v1`.

```sh
nix run .#gufo-nemochonk -- serve llm --model nemochonk-nano-95b-a7b-q4 --context 32768
```

Reuse the two GGUF shards for llama.cpp. Point `-m` at the first one.
The following examples use Bash and plain text generation.

```sh
store="${GUFO_MODELS_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/gufo/models}"
model="$store/nemochonk-nano-95b-a7b-q4/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
nix shell .#llama-cpp-vulkan -c llama-server -m "$model" -ngl all -c 32768 -np 1 -t 8
```

For HIP use `nix shell .#llama-hip -c llama-server-hip ...` (or call
`llama-server` / `llama-server-hip` directly after `nixos-rebuild switch`).
For CPU only replace `-ngl all` with `-dev none -ngl 0`. To start with
llama.cpp alone, replace `-m "$model"` with
`-hf unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF:UD-Q4_K_XL --no-mmproj`.
That uses its own download cache.

## Compare throughput

Keep the laptop plugged in, use the same power profile and stop other model
processes. Let the laptop cool between runs. Run these commands in the same
shell where you set `model`. Gufo's benchmark requires the installed model.

```sh
nix run .#gufo-nemochonk -- bench --model nemochonk-nano-95b-a7b-q4 --n-prompt 512 --n-gen 128 --repetitions 3 --speculative off
nix run .#gufo-nemochonk -- bench --model nemochonk-nano-95b-a7b-q4 --n-prompt 512 --n-gen 128 --repetitions 3

nix shell .#llama-cpp-vulkan -c llama-bench -m "$model" -t 8 -p 512 -n 128 -r 3 -dev none -ngl 0
nix shell .#llama-cpp-vulkan -c llama-bench -m "$model" -t 8 -p 512 -n 128 -r 3 -ngl 99 -ncmoe 99,0
nix shell .#llama-hip -c llama-bench-hip -m "$model" -t 8 -p 512 -n 128 -r 3 -ngl 99 -ncmoe 99,0
```

Compare prompt processing and generation separately. The second Gufo run
uses speculative decoding. The llama.cpp runs use ordinary decoding.
`-ncmoe 99,0` tests CPU experts first, then full GPU offload. Check the log
for the actual device assignment and any SSD streaming before interpreting
throughput. The benchmark inputs are synthetic and can differ between engines.
