# Mesh and mDNS Interoperability Verification

Opt-in interoperability and private-name isolation verification for
`faber:net/mdns` (`caelum:mdns_*`) and `faber:net/mesh_mdns` using the manual
CLI fixture [`tools/mesh-mdns/main.fab`](../../tools/mesh-mdns/main.fab).

## Scope and isolation guarantees

- **No multicast in deterministic tests or default CI:** Real LAN multicast stays
  strictly opt-in via `tools/mesh-mdns/main.fab`. Deterministic unit tests and
  corpus cases (`corpus/norma/net/mdns-host`, `mdns-browse`, `mdns-publish`,
  `mdns-bridge`) verify argument validation, handle lifecycle, and isolation
  without invoking LAN multicast.
- **Explicit interface and bounded waits:** `tools/mesh-mdns/main.fab` never
  hardcodes an interface index or ambient default; mDNS modes require a
  positive `--iface <ifindex>` and bound `--timeout-ms` and `--hold-ms` to
  `1..=60000`.
- **Single-service export with empty TXT:** `export-isolated` and `publish`
  validate that the mesh node is bound to a non-loopback address reachable on
  `--iface`, export only that listener under an explicit synthetic public
  `--instance` with empty TXT (`txt=empty`), and never advertise private mesh
  names, aliases, keys, or pins.
- **Private mesh isolation:** Private naming keys are generated ephemerally at
  runtime via `faber:random` and `faber:crypto`. Inbound mDNS observations are
  stored only in `Bridge.observed` (`LocalObservation`) and never modify
  `mesh.Node.resolve_name`.
- **Guaranteed withdrawal:** All modes call `bridge.stop()` or
  `pub_handle.close()` on normal exit, error, and timeout so DNS-SD
  registrations are withdrawn promptly.

## Platform and environment matrix

| Platform | Provider / Tools | Status | Notes |
| --- | --- | --- | --- |
| macOS `27.2.1` (Bonjour) | `libSystem` DNS-SD + `/usr/bin/dns-sd` | **Verified** | Tested on base revision `2051d846c` on an active non-loopback interface (`<ifindex>`). |
| Linux (Avahi) | `libdns_sd.so.1` shim + `avahi-browse` / `avahi-publish-service` / `avahi-resolve` | **Unverified on this macOS host** | Equivalent commands documented below; not executed in this environment. |

## Reproducible verification commands

Build the in-tree runner with the runtime supporting `caelum:mdns_*`:

```sh
cargo build --locked -p faber --bin faber-bare
```

Determine a positive non-loopback interface index locally (without recording
hostnames or LAN addresses):

- **macOS:** `python3 -c 'import socket; print(socket.if_nametoindex("en0"))'`
- **Linux:** `ip -o link show <iface>` (leading integer column)

Run the CLI fixture via `./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab`
(or `fsh --library-home native tools/mesh-mdns/main.fab`):

```sh
# Usage and zero-mDNS help exit
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab --help

# Offline private-only lookup and negative controls (zero DNS-SD calls)
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab \
  --mode private-only --private-alias shared-alias
```

### 1. Faber publishes -> independent client browses, resolves, connects, observes withdrawal

Terminal A (Faber publisher with disposable private mesh naming):

```sh
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab \
  --mode export-isolated --iface <ifindex> \
  --instance faber-interop-pub-1 --service-type _fabermdns._tcp \
  --bind tcp://0.0.0.0:0 --private-alias private-secret-alias \
  --hold-ms 6000 --timeout-ms 5000
```

Terminal B (macOS Bonjour client, bounded):

```sh
/usr/bin/dns-sd -B _fabermdns._tcp local.
/usr/bin/dns-sd -L faber-interop-pub-1 _fabermdns._tcp local.
nc -z 127.0.0.1 <port>
```

Equivalent Linux Avahi client commands (unverified on this host):

```sh
avahi-browse -r _fabermdns._tcp
```

### 2. Independent responder publishes -> Faber browses, resolves, isolates private alias, observes removal

Terminal A (macOS Bonjour responder, terminate after `RESOLVED`):

```sh
/usr/bin/dns-sd -R faber-interop-foreign-1 _fabermdns._tcp local. 43210 role=printer
```

Equivalent Linux Avahi responder command (unverified on this host):

```sh
avahi-publish-service faber-interop-foreign-1 _fabermdns._tcp 43210 role=printer
```

Terminal B (Faber browser):

```sh
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab \
  --mode browse --iface <ifindex> \
  --instance faber-interop-foreign-1 --service-type _fabermdns._tcp \
  --private-alias shared-alias --timeout-ms 6000
```

### 3. Link-local `.local.` host resolution

```sh
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab \
  --mode resolve-host --iface <ifindex> --host lab-host.local. --timeout-ms 4000
```

Equivalent Linux Avahi check (unverified on this host):

```sh
avahi-resolve -n lab-host.local.
```

### 4. Conflict rejection (`kDNSServiceFlagsNoAutoRename`)

On macOS `mDNSResponder`, `/usr/bin/dns-sd -R` registers without
`kDNSServiceFlagsNoAutoRename` on the local host, so conflict testing against a
distinct peer uses a proxy registration (`dns-sd -P` with a synthetic peer host
and RFC 5737 TEST-NET-1 address `192.0.2.10`) or a second `NoAutoRename`
publisher:

```sh
# Terminal A (hold name for a foreign peer)
/usr/bin/dns-sd -i <iface> -P faber-interop-conflict-1 _fabermdns._tcp local. 43211 conflict-peer.local. 192.0.2.10

# Terminal B (Faber must reject with fault.AlreadyExists and never rename)
./target/debug/faber-bare shell --library-home native tools/mesh-mdns/main.fab \
  --mode conflict --iface <ifindex> \
  --instance faber-interop-conflict-1 --service-type _fabermdns._tcp \
  --port 43211 --timeout-ms 4000
```

Equivalent Linux Avahi holder (unverified on this host):

```sh
avahi-publish-service faber-interop-conflict-1 _fabermdns._tcp 43211
```

## Sanitized macOS Bonjour verification receipts

Executed on macOS `27.2.1` (base revision `2051d846c`) against `/usr/bin/dns-sd`
with zero lingering `dns-sd` processes (`pgrep -f dns-sd` empty after every
step):

1. **Faber -> Bonjour (`export-isolated`):**
   - Faber bound `tcp://0.0.0.0:<port>`, configured disposable private naming
     (`primary=private-node alias=private-secret-alias node_id=0`), and
     emitted `PUBLISHED instance=faber-interop-pub-1 type=_fabermdns._tcp iface=<ifindex> port=<port> txt=empty`.
   - `dns-sd -B _fabermdns._tcp local.` observed `Add` for
     `faber-interop-pub-1` (and never observed `private-secret-alias`).
   - `dns-sd -L faber-interop-pub-1 _fabermdns._tcp local.` resolved to
     `lab-host.local.:<port>` with empty TXT (`""`).
   - Live TCP connection to `127.0.0.1:<port>` succeeded while advertised.
   - After `--hold-ms 6000`, Faber emitted `WITHDRAWN` and `dns-sd -B`
     observed `Rmv` for `faber-interop-pub-1`.
2. **Bonjour -> Faber (`browse`):**
   - `dns-sd -R faber-interop-foreign-1 _fabermdns._tcp local. 43210 role=printer`
     was discovered (`ADDED`), resolved via `bridge.import_selected`
     (`host=lab-host.local. port=43210 txt=role=printer`), kept private alias
     `shared-alias` isolated (`PRIVATE_ISOLATED alias=shared-alias primary=private-node node_id=0`),
     and cleared from `Bridge.observed` upon responder termination
     (`REMOVED instance=faber-interop-foreign-1 applied=true`).
3. **`.local.` host lookup (`resolve-host`):**
   - Returned `HOST_RESOLVED count=4`: 1 IPv4 record (`family=ipv4 iface=<ifindex> scope_id=0 ttl=4500 bytes=4`, `<redacted-lab-ipv4>`)
     and 3 IPv6 records (`family=ipv6 iface=<ifindex> ttl=4500 bytes=16`,
     including scoped link-local `scope_id=<ifindex>`, `<redacted-lab-ipv6>`).
4. **Conflict rejection (`conflict`):**
   - Both an independent `dns-sd -P` proxy holder (`conflict-peer.local.`,
     `192.0.2.10`) and a concurrent Faber `publish` holder caused `--mode conflict`
     to fail closed with `CONFLICT_REJECTED kind=AlreadyExists`.
5. **Private-only and negative controls (`private-only`):**
   - Returned `PRIVATE_ONLY_OK alias=shared-alias controls=hit,miss,iface0,loopback,collision,disabled`,
     verifying private hit, private miss (`NotFound`), `iface=0` rejection
     (`InvalidArgument`), loopback listener export rejection (`InvalidArgument`
     before DNS-SD), colliding foreign `LocalObservation` isolation, and
     disabled-naming `Permission` fault.

## Deterministic checks

Verified locally alongside the live Bonjour checks:

```sh
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare format --common --check tools/mesh-mdns/main.fab
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare check --library-home native --deny W0046 native/norma/src/net/mdns.fab native/norma/src/net/mesh_mdns.fab tools/mesh-mdns/main.fab
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare test --library-home native native/norma/src/net/mdns.fab
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare test --library-home native native/norma/src/net/mesh_mdns.fab
./scripta/check-norma-suite
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare run --library-home native corpus/norma/net/mdns-bridge
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare corpus corpus/norma/net/mdns-host -t clif-jit
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare corpus corpus/norma/net/mdns-browse -t clif-jit
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare corpus corpus/norma/net/mdns-publish -t clif-jit
env -u FABER_LIBRARY_HOME -u FABER_SUPPORT_PATH_OVERRIDE ./target/debug/faber-bare corpus corpus/norma/net/mdns-bridge -t clif-jit
```

Note: suite-wide `corpus corpus/norma -t clif-jit --filter mdns` currently fails
during manifest discovery on unrelated `corpus/norma/kir/tagged-number-range`
(`unknown field 'outcome'`), so the four `corpus/norma/net/mdns-*` packages are
verified directly above.
