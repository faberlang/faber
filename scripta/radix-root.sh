#!/usr/bin/env bash

# Script-relative radix root is the only implicit target. Cwd is never the
# default (surprise-invocation family).
assert_radix_root() {
    local root="$1"
    if [[ ! -f "$root/Cargo.toml" || ! -d "$root/crates" || ! -d "$root/scripta" ]]; then
        echo "error: $root is not a radix checkout (pass --repo PATH; cwd is never the default)" >&2
        return 1
    fi
}
