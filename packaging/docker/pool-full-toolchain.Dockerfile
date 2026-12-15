# syntax=docker/dockerfile:1
# Linux gate and target-proof tools, separate from the release-artifact recipe.
# Keep the Rust base aligned with the plain Rust pool image.
ARG RUST_VERSION=1
ARG PYTHON_VERSION=3.12.10
ARG SWIFT_VERSION=6.1.3
FROM python:${PYTHON_VERSION}-slim-bookworm AS python
FROM swift:${SWIFT_VERSION} AS swift-toolchain
RUN set -eux; \
    case "$(uname -m)" in \
      x86_64) swift_libdir=/usr/lib/x86_64-linux-gnu ;; \
      aarch64) swift_libdir=/usr/lib/aarch64-linux-gnu ;; \
      *) echo "unsupported Swift build architecture: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    mkdir -p /opt/swift-runtime-libs; \
    cp "${swift_libdir}"/libicu*.so.* /opt/swift-runtime-libs/
FROM rust:${RUST_VERSION}-bookworm

ARG PYTHON_VERSION=3.12.10
ARG GO_VERSION=1.24.2
ARG DENO_VERSION=2.2.12
ARG WASM_TOOLS_VERSION=1.225.0
ARG SWIFT_VERSION=6.1.3
ARG NODE_VERSION=22.15.0
ARG NPM_VERSION=10.9.2
ARG TYPESCRIPT_VERSION=5.8.3
ARG WASMTIME_VERSION=30.0.2
ARG GHC_VERSION=9.8.4
ARG RACKET_VERSION=8.7
ARG LLVM_VERSION=14
ARG TARGETARCH
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/wasm-tools/bin:/opt/swift/usr/bin:/usr/local/go/bin:/usr/local/bin:/root/.ghcup/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/swift-runtime-libs:/opt/swift/usr/lib/swift/linux \
    PYTHON_VERSION=${PYTHON_VERSION} \
    GO_VERSION=${GO_VERSION} \
    DENO_VERSION=${DENO_VERSION} \
    WASM_TOOLS_VERSION=${WASM_TOOLS_VERSION} \
    SWIFT_VERSION=${SWIFT_VERSION} \
    NODE_VERSION=${NODE_VERSION} \
    NPM_VERSION=${NPM_VERSION} \
    TYPESCRIPT_VERSION=${TYPESCRIPT_VERSION} \
    WASMTIME_VERSION=${WASMTIME_VERSION} \
    GHC_VERSION=${GHC_VERSION} \
    RACKET_VERSION=${RACKET_VERSION} \
    LLVM_VERSION=${LLVM_VERSION}

LABEL org.opencontainers.image.title="Faber Linux full-toolchain pool" \
      org.opencontainers.image.description="Rust gates and Linux target-proof toolchains" \
      org.opencontainers.image.version="go-${GO_VERSION},deno-${DENO_VERSION},wasm-tools-${WASM_TOOLS_VERSION},swift-${SWIFT_VERSION},node-${NODE_VERSION},npm-${NPM_VERSION},typescript-${TYPESCRIPT_VERSION},wasmtime-${WASMTIME_VERSION},ghc-${GHC_VERSION},racket-${RACKET_VERSION},llvm-${LLVM_VERSION},python-${PYTHON_VERSION}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ca-certificates curl unzip xz-utils ripgrep \
       clang-${LLVM_VERSION} llvm-${LLVM_VERSION} \
       build-essential libffi-dev libgmp-dev libncurses-dev libtinfo6 \
       libatomic1 libcurl4 libedit2 libicu72 libncurses6 libxml2 libz3-4 \
       racket wabt \
    && rm -rf /var/lib/apt/lists/*

# Reuse the pinned Python distribution while retaining the Rust pool base.
COPY --from=python /usr/local/ /usr/local/
COPY --from=swift-toolchain /usr/local/swift /opt/swift
COPY --from=swift-toolchain /opt/swift-runtime-libs /opt/swift-runtime-libs

RUN rustup component add clippy rustfmt \
    && ln -s /usr/bin/llvm-as-${LLVM_VERSION} /usr/local/bin/llvm-as \
    && ln -s /usr/bin/clang-${LLVM_VERSION} /usr/local/bin/clang \
    && ln -s /usr/bin/opt-${LLVM_VERSION} /usr/local/bin/opt \
    && ln -s /usr/bin/llc-${LLVM_VERSION} /usr/local/bin/llc

RUN set -eux; \
    case "${TARGETARCH}" in \
      amd64) go_arch=amd64; deno_arch=x86_64; node_arch=x64; wasm_arch=x86_64 ;; \
      arm64) go_arch=arm64; deno_arch=aarch64; node_arch=arm64; wasm_arch=aarch64 ;; \
      *) echo "unsupported build architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl --fail --location --silent --show-error \
      "https://go.dev/dl/go${GO_VERSION}.linux-${go_arch}.tar.gz" \
      | tar -xz -C /usr/local; \
    curl --fail --location --silent --show-error \
      "https://github.com/denoland/deno/releases/download/v${DENO_VERSION}/deno-${deno_arch}-unknown-linux-gnu.zip" \
      -o /tmp/deno.zip; \
    unzip -q /tmp/deno.zip -d /usr/local/bin; \
    chmod 0755 /usr/local/bin/deno; \
    rm /tmp/deno.zip; \
    curl --fail --location --silent --show-error \
      "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${node_arch}.tar.xz" \
      | tar -xJ --strip-components=1 -C /usr/local; \
    npm install --global "typescript@${TYPESCRIPT_VERSION}"; \
    curl --fail --location --silent --show-error \
      "https://github.com/bytecodealliance/wasmtime/releases/download/v${WASMTIME_VERSION}/wasmtime-v${WASMTIME_VERSION}-${wasm_arch}-linux.tar.xz" \
      -o /tmp/wasmtime.tar.xz; \
    tar -xJf /tmp/wasmtime.tar.xz --strip-components=1 \
      -C /usr/local/bin "wasmtime-v${WASMTIME_VERSION}-${wasm_arch}-linux/wasmtime"; \
    rm /tmp/wasmtime.tar.xz

# Install the pinned GHC release supported by the HS5 proof suite.
RUN curl --fail --location --silent --show-error \
      https://get-ghcup.haskell.org -o /tmp/bootstrap-ghcup.sh \
    && BOOTSTRAP_HASKELL_NONINTERACTIVE=1 \
       BOOTSTRAP_HASKELL_GHC_VERSION="${GHC_VERSION}" \
       BOOTSTRAP_HASKELL_INSTALL_HLS=NO \
       BOOTSTRAP_HASKELL_INSTALL_STACK=NO \
       sh /tmp/bootstrap-ghcup.sh \
    && rm /tmp/bootstrap-ghcup.sh

# wasm-tools is installed from a locked crate release so its transitive Rust
# dependencies are resolved from the published lockfile, not floating latest.
RUN cargo install --locked --version "${WASM_TOOLS_VERSION}" \
      --root /opt/wasm-tools wasm-tools

COPY scripta/check-pool-toolchain-image /usr/local/bin/check-pool-toolchain-image
RUN chmod 0755 /usr/local/bin/check-pool-toolchain-image \
    && check-pool-toolchain-image
