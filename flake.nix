{
  description = "transcribir-reuniones: toolchain (Python, uv, ffmpeg) para transcribir reuniones en local";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      # Solo el toolchain. Los paquetes de Python los fija uv.lock (uv sync --frozen).
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.python312
          pkgs.uv
          pkgs.ffmpeg
        ];

        # uv usa este Python, nunca uno descargado.
        UV_PYTHON = "${pkgs.python312}/bin/python3.12";
        UV_PYTHON_DOWNLOADS = "never";

        # Triton (torch.compile) busca libcuda con /sbin/ldconfig, que NixOS no tiene.
        TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";

        # Las ruedas de PyPI (torch, etc.) esperan libstdc++/zlib de un Linux normal,
        # y libcuda está en /run/opengl-driver/lib en NixOS.
        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
