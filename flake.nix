{
  description = "scribe: local transcription service (who said what, minutes and known voices)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      inherit (pkgs) lib;
      python = pkgs.python312;
      # What the PyPI wheels (torch, etc.) expect from a regular Linux.
      wheelLibs = lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];

      # The command (client, standard library only) and the code of the service. The
      # service's heavy Python packages are not here: nix/scribe-service.sh has uv install
      # them from the locks shipped in share/scribe, outside the store.
      scribe = python.pkgs.buildPythonApplication {
        pname = "scribe";
        version = "0.1.0";
        pyproject = true;
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./pyproject.toml
            ./uv.lock
            ./README.md
            ./LICENSE
            ./src
            ./tests
            ./completions
            ./dicow/pyproject.toml
            ./dicow/uv.lock
            ./dicow/dicow_batch.py
            ./nix/scribe-service.sh
          ];
        };
        build-system = [ python.pkgs.hatchling ];
        # pyproject.toml declares torch and NeMo: they are the service's, installed by uv.
        dontCheckRuntimeDeps = true;

        # No GPU and no models: the queue, the protocol and what the client writes.
        checkPhase = ''
          runHook preCheck
          PYTHONPATH=src python -m unittest discover -s tests -t .
          runHook postCheck
        '';

        makeWrapperArgs = [
          "--set-default" "SCRIBE_SERVICE_CMD" "${placeholder "out"}/libexec/scribe-service"
          # The client's own tools: links (yt-dlp) and subtitle tracks (ffprobe, ffmpeg).
          "--suffix" "PATH" ":" (lib.makeBinPath [ pkgs.yt-dlp pkgs.ffmpeg ])
        ];

        postInstall = ''
          install -Dm644 completions/scribe.fish $out/share/fish/vendor_completions.d/scribe.fish
          install -Dm644 -t $out/share/scribe/project pyproject.toml uv.lock
          install -Dm644 -t $out/share/scribe/dicow dicow/pyproject.toml dicow/uv.lock dicow/dicow_batch.py
          mkdir -p $out/libexec
          substitute nix/scribe-service.sh $out/libexec/scribe-service \
            --subst-var-by path ${lib.makeBinPath [ pkgs.uv pkgs.ffmpeg pkgs.coreutils pkgs.stdenv.cc ]} \
            --subst-var-by cc ${pkgs.stdenv.cc}/bin/cc \
            --subst-var-by python ${python}/bin/python3.12 \
            --subst-var-by libPath ${wheelLibs} \
            --subst-var-by share $out/share/scribe \
            --subst-var-by site $out/${python.sitePackages} \
            --subst-var-by stamp "${python} ${builtins.hashFile "sha256" ./uv.lock}"
          chmod +x $out/libexec/scribe-service
          if grep -n '@[a-zA-Z]*@' $out/libexec/scribe-service; then
            echo "scribe-service: placeholder left unfilled" >&2
            exit 1
          fi
        '';

        meta = {
          description = "Local transcription service: who said what, minutes and known voices";
          homepage = "https://github.com/AntonCVM/scribe";
          license = lib.licenses.mit;
          mainProgram = "scribe";
          platforms = [ system ];
        };
      };
    in
    {
      packages.${system} = {
        inherit scribe;
        default = scribe;
      };

      overlays.default = final: prev: { scribe = self.packages.${system}.scribe; };

      # Toolchain only. Python packages are pinned by uv.lock (uv sync --frozen).
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          python
          pkgs.uv
          pkgs.ffmpeg
        ];

        # uv uses this Python, never a downloaded one.
        UV_PYTHON = "${python}/bin/python3.12";
        UV_PYTHON_DOWNLOADS = "never";

        # Triton (torch.compile) looks for libcuda with /sbin/ldconfig, which NixOS lacks.
        TRITON_LIBCUDA_PATH = "/run/opengl-driver/lib";

        # libcuda lives in /run/opengl-driver/lib on NixOS.
        shellHook = ''
          export LD_LIBRARY_PATH="${wheelLibs}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
