{ lib, stdenvNoCC, fetchurl, dpkg, buildFHSEnv }:

let
  version = "3.0.2";
  desktop = stdenvNoCC.mkDerivation {
    pname = "atomic-chat-unwrapped";
    inherit version;
    src = fetchurl {
      url = "https://github.com/AtomicBot-ai/Atomic-Chat/releases/download/v${version}/atomic-chat_${version}_amd64.deb";
      hash = "sha256-wGFS+u/h0rHRfe7ayHst2TZxsmdNFUmgivkWBmHHvVk=";
    };
    nativeBuildInputs = [ dpkg ];
    unpackPhase = "dpkg-deb -x $src .";
    installPhase = ''
      mkdir -p "$out"
      mv opt/atomic-chat/{bin,lib} usr/share "$out/"
      # The vector DB plugin looks relative to the executable, unlike Tauri.
      mkdir -p "$out/bin/resources/bin"
      ln -s "../../../lib/Atomic Chat/resources/bin/sqlite-vec.so" "$out/bin/resources/bin/sqlite-vec.so"
    '';
    dontFixup = true;
  };
in
# Both the bundled tools and inference engines downloaded at runtime need
# the standard Linux loader and library paths.
buildFHSEnv {
  pname = "atomic-chat";
  inherit version;
  targetPkgs = p: with p; [
    alsa-lib cairo gdk-pixbuf glib glib-networking gsettings-desktop-schemas
    gtk3 libayatana-appindicator libxcb libx11 openssl libsoup_3 wayland webkitgtk_4_1
    libGL libpulseaudio vulkan-loader xdg-utils zlib
    gst_all_1.gst-plugins-base gst_all_1.gst-plugins-good
  ];
  profile = ''
    export GIO_EXTRA_MODULES="/usr/lib/gio/modules''${GIO_EXTRA_MODULES:+:$GIO_EXTRA_MODULES}"
  '';
  runScript = "${desktop}/bin/Atomic-Chat";
  extraInstallCommands = ''
    cp -r ${desktop}/share "$out/"
    substituteInPlace "$out/share/applications/chat.atomic.app.desktop" \
      --replace-fail /opt/atomic-chat/bin/Atomic-Chat "$out/bin/atomic-chat"
  '';
  meta = {
    description = "Desktop chat and inference server for local AI models";
    homepage = "https://atomic.chat";
    license = lib.licenses.asl20;
    platforms = [ "x86_64-linux" ];
    mainProgram = "atomic-chat";
  };
}
