{ inputs, ... }:

{
  perSystem =
    {
      config,
      lib,
      system,
      ...
    }:
    {
      devShells =
        let
          pkgs = import inputs.nixpkgs { inherit system; };
          stdenv = pkgs.stdenv;
          scripts = config.packages.python-scripts;
        in
        lib.pipe (config.packages) [
          (lib.concatMapAttrs (
            name: package: {
              ${name} = pkgs.mkShell {
                name = "${name}";
                inputsFrom = [ package ];
                # stdenv exports SOURCE_DATE_EPOCH, which makes ggml default to a
                # portable build with every x86 SIMD flag off, and
                # NIX_ENFORCE_NO_NATIVE, which makes the cc wrapper drop
                # -march=native; dev builds target this machine, reproducible
                # packages set GGML_NATIVE themselves
                shellHook = ''
                  unset SOURCE_DATE_EPOCH NIX_ENFORCE_NO_NATIVE
                  echo "Entering ${name} devShell"
                '';
              };
              "${name}-extra" =
                if (name == "python-scripts") then
                  null
                else
                  pkgs.mkShell {
                    name = "${name}-extra";
                    inputsFrom = [
                      package
                      scripts
                    ];
                    # Extra packages that *may* be used by some scripts
                    packages = [
                        pkgs.python3Packages.tiktoken
                    ];
                    shellHook = ''
                      unset SOURCE_DATE_EPOCH NIX_ENFORCE_NO_NATIVE
                      echo "Entering ${name} devShell"
                      addToSearchPath "LD_LIBRARY_PATH" "${lib.getLib stdenv.cc.cc}/lib"
                    '';
                  };
            }
          ))
          (lib.filterAttrs (name: value: value != null))
        ];
    };
}
