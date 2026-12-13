{
  description = "Idle-GPU MoA distillation and bounded LoRA/DPO trainer plugin for Mesh-LLM";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    {
      nixpkgs,
      ...
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f (import nixpkgs { inherit system; }));
    in
    {
      formatter = forAllSystems (pkgs: pkgs.nixfmt-tree);

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            rust-analyzer
            sccache
            cargo-nextest
            cargo-audit
            cargo-deny
            pkg-config
            protobuf
            sqlite
            just
            curl
            jq
            python3
            ruff
            pyright
            mypy
          ];
        };

        bench = pkgs.mkShell {
          packages = with pkgs; [
            rustc
            cargo
            rustfmt
            clippy
            pkg-config
            protobuf
            sqlite
            jq
            python3
            ruff
            pyright
            mypy
          ];
        };
      });
    };
}
