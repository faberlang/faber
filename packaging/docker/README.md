# Linux post-split Faber build context

The Linux recipe builds a local `faber` artifact from **single explicit radix
source context**. It does not copy, inspect, or fall back to a former combined
repository layout.

```bash
./scripta/release-linux-context \
  --target x86_64-unknown-linux-gnu \
  --platform linux/amd64 \
  --radix ../radix \
  --out /tmp/faber-linux
```

The Dockerfile reconstructs `/src/faberlang` only from the Docker named context
`radix-context`. The radix workspace supplies compiler, product, and runtime
source in-tree; no other repository is needed.

Use `--dry-run` to print the complete Docker command without building. The
recipe produces only the local `out/faber` artifact; it does not tag, push, or
publish anything.

## Linux full-toolchain pool image

`pool-full-toolchain.Dockerfile` is a separate pool environment; it does not
change the release-artifact recipe above or replace the plain Rust image. It
keeps the same `rust:1-bookworm` base and adds Rust's `rustfmt` and `clippy`
components. Downloaded toolchain versions are explicit Docker build arguments
(defaults are in the Dockerfile): Python 3.12.10, Go 1.24.2, Deno 2.2.12,
`wasm-tools` 1.225.0, Swift 6.1.3, Node 22.15.0 / npm 10.9.2 / TypeScript
5.8.3, Wasmtime 30.0.2, and GHC 9.8.4. GHC is installed at the version
required by the HS5 runtime proofs. Swift is copied from its versioned upstream
image with its ICU runtime libraries, so the Linux Swift corpus target is
available; this does not provide Apple's Metal or GPU toolchain. Debian
Bookworm supplies Racket 8.7, WABT (`wat2wasm`), and LLVM 14 (`llvm-as`, `opt`,
`llc`, and `clang`). The preflight requires every listed tool, verifies the pinned
versions and LLVM's shared major version, and prints the installed inventory.

Build from the repository root so the Docker build context contains the
preflight script:

```bash
docker build \
  -f packaging/docker/pool-full-toolchain.Dockerfile \
  -t faber-pool-full-toolchain:local .

docker run --rm faber-pool-full-toolchain:local check-pool-toolchain-image
```

To run repository proofs, mount the checkout into the container. Fetch Cargo
dependencies before offline gates if the image's Cargo cache is empty:

```bash
docker run --rm -v "$PWD:/workspace" -w /workspace \
  faber-pool-full-toolchain:local ./scripta/check-pool-toolchain-image
# Populate the Cargo cache when needed, then run the named proofs:
# cargo fetch --locked
# ./scripta/test --stage 1
# ./scripta/test --stage 2
# ./scripta/test --stage 4b
# cargo test -p radix-hir-haskell --lib -- --ignored
# ./scripta/corpus-release
```

The GHC-backed ignored HS5 proofs require exactly GHC 9.8.4, as enforced by
the preflight. The corpus release run includes Swift on this Linux image, while
the GPU leg remains explicitly skipped on non-Darwin hosts. These instructions
cover the local image recipe and inventory; they do not configure a pool
deployment or establish proof-run receipts. The plain Rust pool image remains
available for work that does not need these extra tools.
