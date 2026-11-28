{
  description = "zarr-gateway: serve netCDF, HDF5 and GRIB files as Zarr, on demand";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        python = pkgs.python3.withPackages (ps: with ps; [
          numpy xarray netcdf4 h5py zarr fsspec aiohttp requests pytest eccodes
        ]);
      in {
        packages.default = pkgs.rustPlatform.buildRustPackage {
          pname = "zarr-gateway";
          version = "0.1.0";
          src = ./.;
          cargoLock.lockFile = ./Cargo.lock;
          # HDF5 is built from source and linked statically.
          nativeBuildInputs = [ pkgs.cmake pkgs.pkg-config ];
          doCheck = true;
        };

        devShells.default = pkgs.mkShell {
          packages = [
            pkgs.cargo pkgs.rustc pkgs.clippy pkgs.rustfmt pkgs.rust-analyzer
            pkgs.cmake pkgs.pkg-config
            python
          ];
        };
      });
}
