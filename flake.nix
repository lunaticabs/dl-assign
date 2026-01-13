{
  description = "Deep Learning Gesture Control Environment on macOS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
        };
      in
      {
        devShells.default = pkgs.mkShell {

          buildInputs = with pkgs; [
            python313
            python313Packages.torch
            python313Packages.torchvision
            python313Packages.pillow
            python313Packages.matplotlib
          ];

          shellHook = ''
            fish
          '';
        };
      }
    );
}
