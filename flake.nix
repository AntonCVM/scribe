{
  description = "transcribe-service: toolchain (Python, uv, ffmpeg) for the local transcription service";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      # Toolchain only. Python packages are pinned by uv.lock (uv sync --frozen).
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.python312
          pkgs.uv
          pkgs.ffmpeg
        ];

        # uv uses this Python, never a downloaded one.
        UV_PYTHON = "${pkgs.python312}/bin/python3.12";
        UV_PYTHON_DOWNLOADS = "never";

        # Triton (torch.compile) looks for libcuda with /sbin/ldconfig, which NixOS lacks.
        TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";

        # PyPI wheels (torch, etc.) expect libstdc++/zlib from a regular Linux,
        # and libcuda lives in /run/opengl-driver/lib on NixOS.
        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
