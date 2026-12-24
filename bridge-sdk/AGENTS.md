# aleo-bridge — agent guide

> GENERATED from SDK docstrings by `codegen/gen_context.py` — do not
> edit by hand; edit the docstrings and regenerate.

Typed Python client that moves assets between Aleo, Ethereum, HyperEVM, BSC, Arc, Base, Arbitrum and Solana
over reviewed Hyperlane, Verulink, Circle xReserve and native-USDC CCTP deployments
(`pip install aleo-bridge-sdk`, imports as `aleo_bridge`).
MCP alternative: `python -m aleo_bridge.mcp` exposes the same lifecycle as
tools; `aleo_bridge.agent.bridge_tools()` gives Claude-shape tool schemas.
Registry version `2026-12-10.hyperlane-set-b-admin-owners.1`.
CCTP supports Arc ↔ Ethereum/Base/Arbitrum. Pass `cctp={"speed": "fast",
"forwarding": True, "max_fee": "0.1"}` to quote; execute the returned plan to retain its ceiling.
Use `Bridge(..., evm={"arc": Ethereum(...), "base": Ethereum(...)})` for route-selected connections.
Arc native gas uses 18 decimals; ERC-20 USDC uses 6. They spend the same balance.
CCTP completion requires the exact message and mint receipt; a consumed nonce alone stays pending.
For stalled forwarding, `complete(progress, manual_mint=True)` explicitly authorizes a destination mint.
Recovery keeps the approved fee ceiling; never rerun execute after a broadcast.
Verulink moves public ALEO between Aleo and BSC; configure `evm={"bsc": Ethereum(...)}`.
Both directions require `complete(progress)` with destination gas, without a secret nonce.
Fee rates, pause state and peers are read live; unknown gas costs are None, not zero.
An approval-only BSC checkpoint resumes its burn only while the confirmed approval is unspent.
A claim made elsewhere completes with `recover(checkpoint, destination_tx_id=...)`.
Holding is not delivery; its checkpoint remains available for review and recovery.

Runnable examples ship in the package: start with
`python -m aleo_bridge.examples.quote_transfer --help`.
Use `aleo_bridge.examples.<script_name>` for transfers, shielding, and recovery;
the examples directory includes a README with the available scripts.

## Tier 1 — the lifecycle (quote → execute → wait, then resume / complete as asked)

```python
from aleo_bridge import Bridge

bridge = Bridge.from_env()                      # BRIDGE_PRIVATE_KEY (+ EVM/Solana keys) from the environment
print(bridge.status())                          # addresses, balances, pending transfers
quote = bridge.quote(source_chain="ethereum", source_asset="wbtc", destination_chain="aleo",
                     amount="0.001", recipient=bridge.aleo_address())   # or route=<id from bridge.routes()>
print(quote.fees, quote.amount_out)             # show these to the user BEFORE executing
progress = bridge.execute(quote.plan)           # source step; checkpoints saved to the bound store
progress = bridge.wait(progress)                # stops at resume / complete / done / failed
if progress.next == "resume":   progress = bridge.wait(bridge.resume(progress))
if progress.next == "complete": progress = bridge.wait(bridge.complete(progress, secret_nonce=nonce))
assert progress.next == "done", progress.error
```

### `from_env(**overrides: 'Any') -> "'Bridge'"`

Everything from the environment (spec §3.3); writes nothing to disk. Overrides: ethereum, solana, registry, checkpoints.

### `from_profile(home: 'Any' = None, *, network: 'str | None' = None, endpoint: 'str | None' = None, ethereum: 'Any' = None, solana: 'Any' = None, evm: 'Any' = None) -> "'Bridge'"`

The client for the local profile (spec §3.4), created on first use. *network*/*endpoint* apply only when
creating. Side-chain connections come from the arguments or the same env variables as ``from_env``;
a chain neither names falls back to a read-only connection over the profile's ``rpc_urls``.

### `status(self) -> 'BridgeStatus'`

Read-only re-orientation: addresses and public balances of every registry asset per configured chain.

``pending`` is every in-flight transfer of the bound checkpoint store, reconstructed offline by
:meth:`pending` — no chain is read for it, and a malformed record comes back as a ``Progress``
with ``next == "failed"`` instead of hiding the others. A record this client cannot interpret at
all (an unknown route, a registry version it did not write) and a file the store could not read
back are dict entries instead — ``{"next": "failed", "error", "error_type"}`` plus the
``checkpoint_id`` or ``path`` that names them — so nothing is ever dropped silently. It is empty
when no store is bound. Finish any entry with ``recover`` → ``wait`` / ``resume`` / ``complete``,
never by starting a new transfer.

### `quote(self, *, source_chain: 'str | None' = None, source_asset: 'str | None' = None, destination_chain: 'str | None' = None, destination_asset: 'str | None' = None, bridge_protocol: 'str | None' = None, route=None, amount=None, amount_atomic=None, recipient: 'str', sender: 'str | None' = None, mint_mode: 'str | None' = None, secret_nonce: 'str | None' = None, cctp=None, commitment_hex: 'str | None' = None, private_transfer: 'bool' = False)`

Price a transfer and get the plan that ``execute`` takes. Nothing is signed.

For private Hyperlane deposits pass a fresh wallet-issued ``commitment_hex``.
For private Hyperlane withdrawals use ``private_transfer=True`` to price the
token deduction and both dispatch hooks. Default delivery remains public.

Name the route the way veil's ``quote`` does: ``source_chain`` + ``source_asset``
+ ``destination_chain`` (``"ethereum"``, ``"usdc"``, ``"aleo"``), adding
``destination_asset`` / ``bridge_protocol`` (``"xreserve"``, ``"hyperlane"``,
``"cctp"``, or ``"verulink"``)
only when more than one route fits — or ``route=`` with a ``Route`` from
``routes()`` or its id.  Give exactly one of ``amount`` (human units, str)
or ``amount_atomic`` (int).  ``recipient`` is the destination-chain
address.  ``mint_mode`` (xReserve into Aleo only): ``"public"`` balance,
``"record"`` minted by the relayer, or ``"private"`` — you finish it
yourself with ``complete``.  For a private mint to the bridge's own
account the nonce is derived from the view key and kept in the bound
identity store, so no ``secret_nonce`` is needed; pass your own to
override it (then keep it).  Returns a
kind-specific ``Quote`` (``quote.kind`` in evm-hyperlane /
solana-hyperlane / aleo-hyperlane / evm-xreserve / aleo-xreserve /
evm-cctp / aleo-verulink / evm-verulink) with
``fees`` and ``amount_out`` in human units and ``quote.plan``.  Show the
user fees + amount before ``execute``.  Refuses with ``RoutePausedError`` /
``PauseCheckError`` when a pause switch on either end reads paused or
cannot be read (see ``pause_status``).
Verulink supports public ALEO
between Aleo and BSC; both directions require a destination claim.
Unpriced network gas has ``Fee.amount=None``, never zero.

### `execute(self, plan, *, on_checkpoint=None, proving: 'str' = 'delegate', mode: 'str | None' = None, record: 'str | None' = None, compliance_proofs: 'ComplianceProofs' = None, merkle_proof: 'str | None' = None, gas_payment_microcredits: 'int | None' = None, secret_nonce: 'str | None' = None, dispatch_record: 'str | None' = None, fee_record: 'Any' = None, poll_seconds: 'float' = 1.0, timeout_seconds: 'float' = 120.0)`

Commit funds on the source chain for ``quote.plan`` and return ``Progress``.

A private Hyperlane quote spends a token ``record`` and a credits
``dispatch_record``. A private execution ``fee_record`` must be distinct.

Runs approval(s) → deposit / dispatch / burn, emitting a ``Checkpoint`` to
``on_checkpoint`` (and the bound store) at every boundary — including
AFTER proving and BEFORE broadcast for Aleo legs, so a crash there is
resumable without proving twice. With ``FileCheckpointStore``, a UTC date/counter
journal id is reserved before submission and stays fixed through recovery.
``checkpoint.id`` is that local key; ``checkpoint.receipt_id`` remains the
changing on-chain receipt identity. ``proving`` is ``"delegate"`` (DPS) or
``"local"``; ``mode`` is ``"caller"|"signer"`` (Aleo Hyperlane) or
``"private"|"public"|"public-as-signer"`` (Aleo xReserve burn, default
private; ``record``/``compliance_proofs`` optional — the SDK selects a
record and computes the freeze-list exclusion proof, caching it until
the list changes; ``merkle_proof`` is the earlier name for one literal
bundle).  The Hyperlane hook payment is
re-quoted right before proving unless ``gas_payment_microcredits`` is
pinned.  Refuses with ``RoutePausedError`` / ``PauseCheckError`` when a
pause switch on either end reads paused or cannot be read.  Irreversible
once the source step is broadcast: afterwards use ``wait`` / ``recover``,
never ``execute`` again.

### `wait(self, progress, *, until=None, poll_seconds: 'float' = 15.0, timeout_seconds: 'float' = 1200.0, on_update=None, on_error=None, max_consecutive_errors: 'int' = 5)`

Poll until the transfer finishes or needs you: stops at ``progress.next``
in resume / complete / done / failed, or at any status in ``until``.

A ``PollingTimeoutError`` is NOT a failure — the transfer is still in
flight; call ``wait`` again or ``recover`` later.  ``on_update`` receives
each changed ``Progress``.  A transient error (flaky RPC/HTTP transport)
is retried up to ``max_consecutive_errors`` times, calling ``on_error``
on each tolerated retry; a non-transient error propagates immediately.

### `recover(self, checkpoint, *, approval_replacement=None, destination_tx_id: 'str | None' = None)`

Rebuild ``Progress`` from a saved checkpoint (``Checkpoint``, dict or JSON) — reads only.

Re-resolves the route from the live registry and reads chain state once;
``progress.next`` then says what to do: ``wait``, ``resume``, ``complete``,
``done`` or ``failed``.
CCTP can adopt an explicitly selected, confirmed ``approval_replacement``;
its original transaction must be absent and no burn may be submitted.
Verulink can adopt ``destination_tx_id``, a claim the checkpoint never recorded;
it is verified against the source packet like any other claim.

### `resume(self, progress, *, on_checkpoint=None, secret_nonce: 'str | None' = None, poll_seconds: 'float' = 1.0, timeout_seconds: 'float' = 120.0, proving: 'str' = 'delegate')`

Finish an interrupted source submission (``progress.next == "resume"``).

Rebroadcasts the identical proved Aleo transaction (a duplicate response is
success) or, on EVM, re-scans history and only then authorizes the single
missing deposit/dispatch.  Never repeats a confirmed step.  A private
xReserve deposit for the bridge's own account finds its nonce in the bound
identity store; pass ``secret_nonce`` only if the deposit was made with one.
Refuses with ``RoutePausedError`` / ``PauseCheckError`` when a pause
switch on either end reads paused or cannot be read.

### `complete(self, progress, *, secret_nonce: 'str | None' = None, on_checkpoint=None, proving: 'str' = 'delegate', manual_mint: 'bool' = False, merkle_proof: 'str | None' = None)`

Claim a private Hyperlane, private USDCx, native-USDC CCTP, or public Verulink destination.

A local Hyperlane claim requires the original ``secret_nonce``. Optionally
pass a fresh ``merkle_proof`` for the recipient. No nonce is stored.

A private USDCx mint to the bridge's own account needs no ``secret_nonce``:
the scalar comes from the bound identity store, re-derived from the view
key if the store lost it.  A deposit made with a caller-supplied nonce
needs that same nonce back.  Submits exactly one ``private_mint`` and returns
``DESTINATION_CONFIRMING`` progress to ``wait`` on. CCTP needs no secret
nonce, but requires a destination signer and gas. Set ``manual_mint=True``
to explicitly authorize fallback for stalled forwarding; an already
submitted destination transaction is observed rather than repeated.
Refuses with ``RoutePausedError`` / ``PauseCheckError`` when a pause switch
on the destination side reads paused or cannot be read.
Verulink requires a destination signer and native gas, with no secret
nonce. A holding result retains its checkpoint for review and recovery.

### `pending(self) -> 'list'`

The in-flight transfers of this profile — every checkpoint in the bound store,
reconstructed offline (:func:`lifecycle.progress_from_checkpoint`): no network read, so one
unreachable chain can never hide the others. A malformed checkpoint yields a ``Progress``
with ``next == "failed"`` and ``error`` set instead of raising; call ``wait()``/``recover()``
on any entry to refresh it against live chain state.

Nothing is ever dropped silently. A record this client cannot interpret at all — a route
that no longer exists, a registry version this build did not write — and a file the store
could not even read back come back as ``{"next": "failed", "error", "error_type"}`` entries
(naming the ``checkpoint_id`` or the ``path``) alongside the healthy ``Progress`` objects,
so a stale or corrupt file can never make a transfer that is still on the wire invisible.

### `pause_status(self, route, *, sides=('source', 'destination')) -> 'PauseStatus'`

Read every operator pause switch governing ``route`` (a ``Route``, its id, or a ``Plan``), live.

Both ends are read unless ``sides`` narrows it: the ``pause`` mapping and enrolled router of the
Aleo warp program (plus the ARC-20 token's ``pause__``), the USDCx bridge and stablecoin pauses,
``paused()`` on xReserve and the CCTP transmitter, any ``PausableHook`` / ``PausableIsm`` in the
Ethereum Mailbox's trees, the Solana token PDA's enrolled router, and Verulink's Aleo bridge/service
settings and BSC bridge/service pauses. Nothing is cached and the
result never raises for a pause: ``status.paused`` / ``status.unknown`` say so and
``status.reason`` names the switch. ``quote``, ``execute``, ``resume`` and ``complete`` run this same
check and refuse with ``RoutePausedError`` or ``PauseCheckError``. A far-side EVM chain with no
configured connection is read over the profile's ``rpc_urls`` or the registry's public endpoints.

## Serving a chatting user (the conversation pattern)

### Keys and identity

1. **NEVER ask the user to paste a private key into the conversation.**  Keys
   come from the environment only: `BRIDGE_PRIVATE_KEY` (Aleo),
   `EVM_PRIVATE_KEY` + `ETHEREUM_RPC_URL`, `SOLANA_PRIVATE_KEY` (+ optional
   `SOLANA_RPC_URL`), set in the user's own shell before the process starts.
   `Bridge.from_profile()` creates an Aleo key on first use and never writes
   EVM/Solana keys to disk.  A backend that keeps its Ethereum/Solana wallets at
   Privy or Dynamic signs through `aleo_bridge.privy` / `aleo_bridge.dynamic`
   (`Ethereum(rpc, signer=PrivyEvmSigner(...))`, `Solana(rpc, signer=...)`): the
   provider's credentials come from the environment the same way, and no chain
   key exists on this machine at all.
2. `status()` first in any session: which chains are configured, balances of
   every bridge asset, and the pending transfers in the checkpoint store.  A
   pending transfer is finished with `recover` → `wait`/`resume`/`complete`,
   never by starting a new one.

### Quote first, always

3. **Always `quote` before `execute`** and show the user the route, the fees
   and `amount_out` in human units with symbols ("2 USDC → 2 USDCx; Hyperlane
   hook payment 8.17 ALEO"), never raw atomic units.  Minimums: xReserve
   needs at least 2 USDC in and strictly more than the 2 USDCx withdrawal fee
   out; Hyperlane moves one atomic unit but network fees and the relayer
   payment cost more than that — say so.  That 2 USDCx withdrawal fee is the
   registry's quote ASSUMPTION, not a live read: on 2026-09-18 the testnet
   route actually charged ≈1.0035 USDC (2.000001 USDCx burned delivered
   0.996501 USDC), so the fee is flagged `estimated` and `amount_out` on that
   route is a LOWER BOUND — tell the user they may receive more, never less.
4. Only `execute` after the user confirms.  Through the agent tools every
   write requires `confirm=true`; without it the tool returns the quote and
   moves nothing.  A live mainnet execution additionally needs the user's
   own `BRIDGE_LIVE_MAINNET_EXECUTE` acknowledgement — never set it yourself;
   without it, treat any mainnet run as a rehearsal.

### The source step is irreversible

5. Once the deposit / dispatch / burn is broadcast the funds are committed.
   A timeout, an RPC error or a crash after that point is an UNKNOWN outcome,
   not a failure: recover from the last checkpoint (`recover(checkpoint)` or
   `pending()`) — never run `execute` again for the same transfer.  This is
   the funds-safety rule above all others: never resend after an ambiguous
   broadcast.

### What `progress.next` means for the user

| `progress.next` | Status | Tell the user | Do |
| --- | --- | --- | --- |
| `wait` | source confirming, attestation pending, delivery pending | "In flight; I'll keep checking." | `wait(progress)` (or re-check later from the checkpoint) |
| `resume` | `SOURCE_SUBMISSION_PENDING` | "An approval confirmed / a proof was built but the transfer itself was not submitted; I can submit it now." | confirm, then `resume(progress)` |
| `complete` | `DESTINATION_ACTION_REQUIRED` | "Circle attested your deposit; your private mint needs your signature (and the secret nonce)." | confirm, then `complete(progress, secret_nonce=...)` |
| `done` | `COMPLETED` | "Delivered." Report source and destination transaction ids. | nothing |
| `failed` | `FAILED` / `EXPIRED` | Relay `progress.error`; the source step did not commit funds or was rejected. | nothing — a new transfer needs a new quote |

`wait` raising `PollingTimeoutError` is NOT a failure — say the transfer is
still in flight and check again later.

### Private mints and the secret nonce

6. `mint_mode="private"` (USDC → USDCx) commits `(recipient, secret_nonce)` on
   Ethereum, and `complete` must reveal the same nonce.  When the recipient IS
   the bridge's own Aleo address and a journal directory is bound (the
   profile's, or `BRIDGE_CHECKPOINT_DIR`), the bridge derives the nonce from
   the account's view key the way the Shield wallet does, keeps it in
   `.private-mint-identities.json` beside the journal, and re-derives it if
   that file is lost — no `secret_nonce` is needed anywhere.  Its `.counter`
   companion is what keeps each deposit on a fresh nonce: if BOTH files are
   lost, tell the user to set the counter above the last one used before
   depositing again, or a later deposit can be linked to an earlier one.  A
   deposit made under `eth.deposit_usdc`'s Tier-2 `0scalar` default still
   completes without a nonce.  A user-supplied
   `secret_nonce` overrides that: the SDK **never stores** it and checkpoints
   exclude it (and every other secret), so tell the user to keep it for
   `complete` (an explicit `0scalar` adds no entropy). Omitting the nonce on
   lifecycle execution derives one when possible or raises. A deposit to any other
   recipient needs a supplied nonce — only the recipient's Aleo key can
   complete a private mint, so confirm the recipient before depositing.
7. Aleo-origin Hyperlane transfers spend PUBLIC balances: `unshield` a private
   record first.  Hyperlane delivers into public balances; `shield` afterwards
   if the user wants privacy.  Private xReserve burns spend records directly.

### The hosted record scanner needs the account's VIEW KEY

8. Selecting a private USDCx record — `bridge.privacy.select_record`, and so
   `bridge.unshield` and the default private xReserve burn — reads the
   account's records through the hosted record scanner.  The scanner answers
   nothing for an account that has not been registered with it, and
   **registering shares that account's VIEW KEY** with the scanning service,
   which can then decrypt every record the account owns, forever.  That is a
   privacy decision belonging to the user, so the SDK NEVER registers on its
   own: tell the user what registering shares, and only if they agree run

   ```python
   bridge.aleo.records.register(bridge.aleo.default_account)
   ```

   Without it record selection raises a configuration error saying exactly
   this.  A public burn (`mode="public"`) or passing `record=` yourself needs
   no scanner and no view key.

### While acting

9. Writes are slow (proving + confirmation ≈ a minute or two on Aleo; Circle
   attestation and Hyperlane relay take minutes).  Never re-submit because a
   call seems slow — `status()` / `recover` first.
10. Confirm, act, report ids.  Errors name their own fix — read the exception
   message and do what it says.


## Tier 2 — the protocol modules (building your own flows)

Every Aleo write returns an `AleoCall`: nothing touches the network until
`.simulate()` (free), `.prove()` / `.delegate_prepared()` (proved, not
broadcast — checkpoint it), `.submit_prepared()`, `.transact()` (local
proving + broadcast) or `.delegate()` (DPS + broadcast).  EVM and Solana
writes return `EvmCall` / `SolCall` with `.build()` (unsigned) and `.send()`.
The lifecycle verbs above compose these; use them directly only when you
need a single leg.  Confirm-gated writes and the never-resend rule above
apply here too — these are the same broadcasts, just one leg at a time.

### `hyperlane.transfer_remote(self, asset: 'Any', recipient: 'str', *, amount: 'Any' = None, amount_atomic: 'int | None' = None, as_signer: 'bool' = False, gas_payment_microcredits: 'int | None' = None) -> 'AleoCall[DispatchReceipt]'`

Withdraw an Aleo warp asset to Ethereum, HyperEVM or Solana. ``asset`` is an asset ref (``"aleo/eth"``), or — for
BAT, USDG and PAXG, which leave Aleo towards both Ethereum and Solana — the ``Route`` or its id
(``"hyperlane:aleo/bat->solana/bat"``). Quotes the IGP payment now unless pinned; the
lifecycle layer (plan 4) re-quotes at the last responsible moment by calling this again.

### `hyperlane.quote_gas_payment(self, asset: 'Any') -> 'GasQuote'`

Live relayer payment for the route (the exact u64 the hook asserts); quote right before proving.
``asset`` is an asset ref, a ``Route`` or a route id (BAT/USDG/PAXG need the route: two destinations).

### `xreserve.burn(self, recipient: 'str', *, amount: 'Any' = None, amount_atomic: 'int | None' = None, mode: 'str' = 'private', record: 'str | None' = None, compliance_proofs: 'ComplianceProofs' = None, merkle_proof: 'str | None' = None, route: 'Route | None' = None) -> 'AleoCall[BurnReceipt]'`

Burn USDCx for USDC on the selected EVM route (Ethereum by default).

``mode="private"`` spends a USDCx Token record through the wrapper and
proves the signer is not on the USDCx freeze list. Both inputs are
resolved from chain state when not supplied: the record is the
smallest one covering the amount, and the exclusion proof is computed
from the published list and cached until the list changes. Pass one
``[MerkleProof; 2]`` bundle in ``compliance_proofs`` to use it as given
(``merkle_proof`` is the earlier name for the literal form). The amount
must exceed the 2 USDCx withdrawal fee. The Aleo burn-attestation
service forwards accepted burns to Circle.

### `xreserve.private_mint(self, attestation: 'Attestation', recipient: 'str', *, secret_nonce: 'str | None' = None, route: 'Route | None' = None) -> 'AleoCall[MintReceipt]'`

Finish a private-mode deposit: the only user-signed Aleo step of the inbound flow (``wrapper.private_mint``).

An explicit ``secret_nonce`` is used as given. Without one, the bridge resolves the scalar
for its own account from the identity store that reserved the deposit (re-deriving it from
the view key when the store lacks it); a deposit made with a caller-supplied nonce needs
that nonce back. A malformed or non-private attested hook raises ``AttestationError``.
A valid private hook whose nonce cannot be resolved raises ``ConfigurationError``;
callers using automatic resolution should handle both error types.

### `xreserve.get_attestation(self, message_hash: "'str | bytes'", *, route: 'Route | None' = None) -> 'Attestation | None'`

One Circle request for *message_hash*; ``None`` while pending (404).

### `shield(self, asset: 'Any', *, amount: 'Any' = None, amount_atomic: 'int | None' = None, recipient: 'str | None' = None) -> 'AleoCall[PrivacyReceipt]'`



### `unshield(self, asset: 'Any', *, amount: 'Any' = None, amount_atomic: 'int | None' = None, record: 'str | None' = None, compliance_proofs: 'ComplianceProofs' = None, merkle_proof: 'str | None' = None, recipient: 'str | None' = None) -> 'AleoCall[PrivacyReceipt]'`

Move a private record into the public balance; see ``privacy.unshield``.

An ARC-22 token (USDCx) needs a freeze-list exclusion proof for the
signer: computed and cached by the SDK when ``compliance_proofs`` is
unset, or taken as given from one ``[MerkleProof; 2]`` bundle.

### `freezelist.exclusion_proof(self, address: 'str', program: 'str') -> 'str'`

``[MerkleProof; 2]`` proving *address* is not frozen on *program*; the empty pair when the list is empty.

Reads the current root every call and the published tree only when
the root changed. Raises ``ConfigurationError`` when the root is
unreadable, the published tree does not match it, or *address* is on
the list.

### `eth.transfer_remote(self, asset: 'Any' = None, recipient: 'str | None' = None, *, amount: 'Any' = None, amount_atomic: 'int | None' = None, plan: 'Plan | None' = None) -> 'EvmCall[DispatchReceipt]'`

Send ETH, WBTC, USDT, BAT, USDG or PAXG to Aleo through its Hyperlane Warp Route; HYPE leaves
HyperEVM the same way through ``bridge.evm("hyperevm")``.

Re-quotes ``quoteTransferRemote`` at send time. Collateral routes approve exactly the
quoted token amount only when the allowance is short (USDT: a non-zero allowance is
reset to 0 first). Native ETH and HYPE send amount + fee as ``msg.value``; collateral routes
send the fee only. Each hash is checkpointed before polling; a timeout returns a
pending ``DispatchReceipt``. The message id comes from the Mailbox ``DispatchId`` log.

``plan=`` executes a plan prepared earlier (typically ``quote.plan``): the route is
re-resolved by id against the live registry, the sender must be the connected account, and
the plan must equal what this call would have prepared itself. Mutually exclusive with ``asset=``.

### `eth.deposit_usdc(self, recipient: 'str | None' = None, *, amount: 'Any' = None, amount_atomic: 'int | None' = None, mint_mode: 'str | None' = None, secret_nonce: 'str' = '0scalar', plan: 'Plan | None' = None) -> 'EvmCall[DepositReceipt]'`

Deposit USDC into Circle xReserve for USDCx on Aleo (minimum 2 USDC; irreversible once confirmed).

``mint_mode``: ``public`` (public USDCx balance), ``record`` (protocol-minted private
record), or ``private`` (deposit addressed to the shielded wrapper program; you must later
run ``bridge.xreserve.private_mint`` / plan 4's ``complete`` with the same ``secret_nonce``,
which the SDK never stores). Approves exactly the amount only when the allowance is
short, then ``depositToRemote`` with no ``msg.value``. The confirmed ``DepositReceipt``
carries Circle's message hash (receipt id) and the deposit nonce. ``mint_mode`` defaults to
``plan.mint_mode`` when a plan is given, else ``"public"``.

``plan=`` executes a plan prepared earlier (typically ``quote.plan``): the route is
re-resolved by id against the live registry, the sender must be the connected account, and
the plan must equal what this call would have prepared itself. ``secret_nonce`` is never
part of a plan, so a private deposit must still pass the same one it was quoted with.

### `eth.quote_transfer_remote(self, asset: 'Any' = None, recipient: 'str | None' = None, *, amount: 'Any' = None, amount_atomic: 'int | None' = None, route: 'Route | None' = None, sender: 'str | None' = None, plan: 'Plan | None' = None) -> 'EvmHyperlaneQuote'`

Quote an Ethereum → Aleo Hyperlane transfer without signing.

Native routes (ETH): ``msg.value`` carries the asset and the relayer fee, so
``native_fee_atomic = native_value_atomic - amount``. Collateral routes (WBTC, USDT):
``msg.value`` is fee only and ``approval_required`` reflects the router's ERC-20
allowance for ``sender`` (or the connection's account); it is ``None`` when no account is known.

``plan=`` re-quotes a plan prepared earlier: it supplies the route, sender, recipient and
amount, and is validated against the live registry. It is mutually exclusive with
``asset=``/``route=``/``sender=``.

### `sol.transfer_remote(self, recipient: 'str | None' = None, *, amount: 'str | None' = None, amount_atomic: 'int | None' = None, plan: 'Plan | None' = None, asset: 'Any' = None) -> 'SolCall[DispatchReceipt]'`

Send SOL or an SPL-collateral token (BAT, USDG, ZEC, jitoSOL, NVDAx, PAXG, TSLAx, SPYx, QQQx) to an Aleo address over its Hyperlane warp
route (spec §6). ``asset`` defaults to ``"solana/sol"``.

Returns a :class:`SolCall`: ``build()`` previews the partially signed transaction,
``send()`` moves funds. Native SOL: amount + IGP payment + network fee + rent leave the wallet.
SPL collateral: the amount leaves the sender's associated token account and only IGP payment
+ network fee + rent leave the SOL balance; both balances are checked before broadcast.

``plan`` (from ``Bridge.execute``) supplies route, recipient and amount and must have been prepared
for the connected wallet; its registry version and route id are re-checked against the live registry
when the call runs. An ``amount``/``amount_atomic`` that disagrees with the plan is a
``ValueError``, as is combining ``plan=`` with ``asset=``. Without a plan, ``recipient`` is required.

### `sol.quote_transfer_remote(self, recipient: 'str | None' = None, *, amount: 'str | None' = None, amount_atomic: 'int | None' = None, sender: 'str | None' = None, plan: 'Plan | None' = None, asset: 'Any' = None) -> 'SolanaHyperlaneQuote'`

What a Solana → Aleo transfer costs (spec §5 kind ``solana-hyperlane``). Reads Solana; never signs.

``asset`` selects the source (``"solana/sol"`` by default, or an SPL-collateral token such as
``"solana/zec"``). ``total_lamports`` is the SOL the sender must hold: IGP payment + network
fee + rent, plus the amount itself on the native SOL route. On an SPL route the amount is in
the token's atomic units and is NOT part of the SOL total — the sender's associated token
account must cover it separately (checked before ``send``). Every ``Fee`` is in SOL.
``sender`` defaults to the connected wallet and is required for the fee estimate.

``plan`` (from ``Bridge.quote``) supplies route, recipient, amount and sender, and must match the live
registry version; like ``EthModule`` it is mutually exclusive with ``sender=``/``asset=``, and an
``amount``/``amount_atomic`` that disagrees with the plan is a ``ValueError`` (an identical one is
tolerated, so re-stating the plan's own amount is harmless). Without a plan, ``recipient`` is required.

### Routes in the pinned registry

| Route id | Protocol | Environment | Availability |
| --- | --- | --- | --- |
| `xreserve:ethereum/usdc->aleo/usdcx` | xreserve | mainnet | active |
| `xreserve:aleo/usdcx->ethereum/usdc` | xreserve | mainnet | active |
| `xreserve:sepolia/usdc->aleo-testnet/usdcx` | xreserve | testnet | active |
| `xreserve:aleo-testnet/usdcx->sepolia/usdc` | xreserve | testnet | active |
| `hyperlane:ethereum/eth->aleo/eth` | hyperlane | mainnet | active |
| `hyperlane:aleo/eth->ethereum/eth` | hyperlane | mainnet | active |
| `hyperlane:ethereum/wbtc->aleo/wbtc` | hyperlane | mainnet | active |
| `hyperlane:aleo/wbtc->ethereum/wbtc` | hyperlane | mainnet | active |
| `hyperlane:ethereum/usdt->aleo/usdt` | hyperlane | mainnet | active |
| `hyperlane:aleo/usdt->ethereum/usdt` | hyperlane | mainnet | active |
| `hyperlane:ethereum/bat->aleo/bat` | hyperlane | mainnet | active |
| `hyperlane:aleo/bat->ethereum/bat` | hyperlane | mainnet | active |
| `hyperlane:ethereum/usdg->aleo/usdg` | hyperlane | mainnet | active |
| `hyperlane:aleo/usdg->ethereum/usdg` | hyperlane | mainnet | active |
| `hyperlane:solana/sol->aleo/sol` | hyperlane | mainnet | active |
| `hyperlane:aleo/sol->solana/sol` | hyperlane | mainnet | active |
| `hyperlane:solana/bat->aleo/bat` | hyperlane | mainnet | active |
| `hyperlane:aleo/bat->solana/bat` | hyperlane | mainnet | active |
| `hyperlane:solana/usdg->aleo/usdg` | hyperlane | mainnet | active |
| `hyperlane:aleo/usdg->solana/usdg` | hyperlane | mainnet | active |
| `hyperlane:solana/zec->aleo/zec` | hyperlane | mainnet | active |
| `hyperlane:aleo/zec->solana/zec` | hyperlane | mainnet | active |
| `hyperlane:solana/jitosol->aleo/jitosol` | hyperlane | mainnet | active |
| `hyperlane:aleo/jitosol->solana/jitosol` | hyperlane | mainnet | active |
| `hyperlane:solana/nvdax->aleo/nvdax` | hyperlane | mainnet | active |
| `hyperlane:aleo/nvdax->solana/nvdax` | hyperlane | mainnet | active |
| `hyperlane:hyperevm/hype->aleo/hype` | hyperlane | mainnet | active |
| `hyperlane:aleo/hype->hyperevm/hype` | hyperlane | mainnet | active |
| `hyperlane:ethereum/paxg->aleo/paxg` | hyperlane | mainnet | active |
| `hyperlane:aleo/paxg->ethereum/paxg` | hyperlane | mainnet | active |
| `hyperlane:solana/paxg->aleo/paxg` | hyperlane | mainnet | active |
| `hyperlane:aleo/paxg->solana/paxg` | hyperlane | mainnet | active |
| `hyperlane:solana/tslax->aleo/tslax` | hyperlane | mainnet | active |
| `hyperlane:aleo/tslax->solana/tslax` | hyperlane | mainnet | active |
| `hyperlane:solana/spyx->aleo/spyx` | hyperlane | mainnet | active |
| `hyperlane:aleo/spyx->solana/spyx` | hyperlane | mainnet | active |
| `hyperlane:solana/qqqx->aleo/qqqx` | hyperlane | mainnet | active |
| `hyperlane:aleo/qqqx->solana/qqqx` | hyperlane | mainnet | active |
| `hyperlane:aleo/aleo->ethereum/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:ethereum/aleo->aleo/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:aleo/aleo->solana/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:solana/aleo->aleo/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:aleo/aleo->base/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:base/aleo->aleo/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:aleo/aleo->hyperevm/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:hyperevm/aleo->aleo/aleo` | hyperlane | mainnet | metadata-required |
| `hyperlane:ethereum/usad->aleo/usad` | hyperlane | mainnet | metadata-required |
| `hyperlane:aleo/usad->ethereum/usad` | hyperlane | mainnet | metadata-required |
| `xreserve:arc/usdc->aleo/usdcx` | xreserve | mainnet | active |
| `xreserve:aleo/usdcx->arc/usdc` | xreserve | mainnet | active |
| `cctp:ethereum/usdc->arc/usdc` | cctp | mainnet | active |
| `cctp:arc/usdc->ethereum/usdc` | cctp | mainnet | active |
| `cctp:base/usdc->arc/usdc` | cctp | mainnet | active |
| `cctp:arc/usdc->base/usdc` | cctp | mainnet | active |
| `cctp:arbitrum/usdc->arc/usdc` | cctp | mainnet | active |
| `cctp:arc/usdc->arbitrum/usdc` | cctp | mainnet | active |
| `verulink:aleo/aleo->bsc/aleo` | verulink | mainnet | active |
| `verulink:bsc/aleo->aleo/aleo` | verulink | mainnet | active |

`metadata-required` routes are listed but refused by `quote`/`execute`
until their deployments are reviewed upstream.

