# syntax=docker/dockerfile:1
#
# Linux Faber artifact build from the radix repository, the only source tree.
# The default build context is intentionally unused: callers must supply the
# named radix-context below.

ARG RUST_VERSION=1
FROM rust:${RUST_VERSION}-bookworm AS builder

ARG TARGET
RUN rustup target add "${TARGET}"

WORKDIR /src/faberlang
# radix-context is the only context and is required. No legacy combined
# repository layout is copied or searched.
COPY --from=radix-context . ./faber

# The radix workspace owns compiler, product, and runtime source in-tree.
# The prebuilt clif runtime archive rides inside the binary, so
# a built native program needs no Rust toolchain on the user machine.
WORKDIR /src/faberlang/faber
RUN ./scripta/generate-native && \
    cargo build --locked --release -p faber-bundle --bin faber-thin --no-default-features --features emit-rust,prebuilt-clif-runtime && \
    ./scripta/generate-fab-emitters --faber target/release/faber-thin && \
    cargo build --locked --release -p faber-bundle --bin faber-full --features prebuilt-clif-runtime --target "${TARGET}"

FROM scratch AS artifacts
ARG TARGET
COPY --from=builder /src/faberlang/faber/target/${TARGET}/release/faber-full /out/faber
