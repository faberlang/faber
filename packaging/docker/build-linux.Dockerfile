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
RUN cargo build --release --manifest-path faber/Cargo.toml -p faber --features prebuilt-clif-runtime --target "${TARGET}"

FROM scratch AS artifacts
ARG TARGET
COPY --from=builder /src/faberlang/faber/target/${TARGET}/release/faber /out/faber
