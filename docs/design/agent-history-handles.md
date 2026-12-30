# Agent history handle lifetime budget

## Selection and contract

Keep the existing process-wide, non-recycling 24-bit index and use a checked
lifetime limit for any future handle-backed history. Branches may own or share
storage, but dropping or compacting a branch must not return indices to the
allocator. A scoped allocator that recycles indices would let an old raw handle
alias new content and would change existing identity semantics; it requires a
separate decision. The allocator has 16,777,215 usable indices (1 through
0xffffff), shared across all kinds and sessions. Exhaustion is permanent until
process restart, and allocations must fail rather than wrap or reuse an index.
A restart starts a new identity domain: raw handles are process-local and must
not be persisted and interpreted as identities in a later process. Restart alone
cannot reject a stale raw value from an earlier process if it is submitted again.

For #3804, ownership and reachability checks remain necessary at every history
lookup: a well-formed handle is not authorization, and a removed or inaccessible
entry must be rejected. Non-reuse prevents an old handle from naming newly
allocated content within the process, but does not itself implement those
checks. Preserve the current four-byte representation, tags, zero-as-unset and
text codec. A checked history admission budget must account for allocations by
all consumers, including partial and failed operations; a per-branch quota
alone cannot guarantee availability from the shared counter. This note selects
scope and accounting, not a new production quota or a new history API.

## Reference workload and accounting

The deterministic `tests/reactor_sessions.rs` default uses 3 parents, fanout 4,
and therefore 12 children and 15 sessions. Its local history store creates one
shared entry, three source entries and six summaries (one for each even child),
for **10 entries**. Branch views reuse IDs, and the two catalog strings are
shared `Arc<str>` values. Its 12 spawn calls and 12 history reads are scripted;
this fixture does not allocate `AgentHandle`s for these objects. Its local
integer IDs and fixture teardown do not establish production lifetime behavior.

In the current supervisor call sites, each new supervisor attempts one agent
index; each tracked task attempts one task index and, when notification is
requested, reserves one terminal event index; each accepted streaming event
attempts one more. Admission or thread-start failures can still consume indices.
Messages and catalogs at these call sites consume no handle indices. Artifact
and worker tags share the same space if allocated elsewhere.

For planning only, suppose a future implementation allocates one index for
every logical transcript message, one per distinct catalog, one per supervisor,
and one task plus a terminal event for every scripted tool call. Count each
session's projected messages separately: each parent has at most 11 (shared
prefix, source, work, assistant tool-call message, four tool results, waiting,
joined and done); each child has 6 (prefix, source, work, tool-call message,
tool result and done). That gives 3×11 + 12×6 = 105 message indices, 2 catalog
indices, 15 agent indices and 24×2 = 48 task/event indices, **170 per complete
run**, before streaming events, retries, failed admissions, other sessions or
other handle kinds. It deliberately overcounts shared projected messages and is
not a measurement of current allocations or a bound on arbitrary workloads.
At that fixed rate an otherwise empty process admits at most 98,689 complete
runs, with 85 indices left; real headroom is lower when other consumers or
failure paths allocate. If history instead assigns handles only to the 10
fixture store entries, substitute 10 for 105 under the same assumptions. Actual
#3804 accounting must follow its chosen object boundaries and reserve or check
against the shared remaining budget without assuming this illustrative workload.

For the larger hosted-session projection, choose 10,000 parents and fanout 9:
the fixture's `parents × (1 + fanout)` gives 100,000 sessions, and its three
parent requests and two child requests give 210,000 HTTP requests. Fanout 9 is
an explicit configuration assumption, not the fixture default of 4. The store
would create 1 + 10,000 + 10,000×5 = 60,001 entries. Under the same illustrative
per-message and per-notified-call assumptions above, there are 700,000 projected
messages, 100,000 agents, 180,000 calls each costing a task and event, and two
catalogs: **1,160,002 indices** before additional events or failures. This is
an arithmetic projection, not an executed workload or a production upper bound.

For a separate Mesh scenario of 20,000 pairs, 160,000 turns and 40,000 RPCs,
there is no established mapping from the prototype to these allocator call
sites. Conditional accounting is `20,000p + 160,000m + 40,000r + c + x`,
where `p` is indices per pair, `m` per turn, `r` per RPC, `c` catalogs, and `x`
all extra events, retries, failures and other consumers. For example, assuming
two agent indices per pair, one message index per turn, two indices per
notified RPC, and excluding `c` and `x`, the subtotal is **280,000**. This is
neither a measured allocation count nor a ceiling without bounds on `c` and `x`.

For atomic admission, #3804 can reserve a known batch of indices by a checked
atomic update of the same process-wide counter used by every allocator, then
assign only from that reserved range. A separate remaining-count snapshot and
later allocation races with other consumers; a separate quota counter does not
reserve shared capacity. Unused reserved indices remain spent. Unknown future
costs require further checked reservations, with failures propagated; this
proposal does not implement a batch reservation API.

`tests::history_lifetime_budget` exercises a nine-index injectable limit in a
standalone branch-store model: three rounds each allocate an agent, task and
event; branch teardown removes values without refunding indices; stale lookups
miss; and all kinds remain exhausted after the ninth allocation. It also checks
zero, the option size and all five text prefixes. This model does not exercise a
production history store, concurrency, cross-process rejection, or the full
24-bit exhaustion boundary.
