# Aleo Bridge SDK

Bring assets from Ethereum, HyperEVM, or Solana to Aleo for payments and
applications, or withdraw them back to their source chain. Hyperlane carries
ETH, WBTC, USDT, SOL, BAT, USDG, ZEC, jitoSOL, NVDAx, HYPE, PAXG, TSLAx, SPYx,
and QQQx; Circle xReserve connects Ethereum USDC with Aleo USDCx.
Verulink connects public native ALEO with wrapped ALEO on BSC.

Review the cost before sending, monitor whether the recipient received the
funds, and recover an interrupted transfer without making another deposit.
For USDC, choose between public delivery, a private balance, and a private
balance that also conceals the Aleo recipient in the Ethereum deposit.

See [private Hyperlane transfers](#private-hyperlane-transfers) for commitment-based deposits and direct withdrawals from records.

See the [runnable examples](examples/README.md) for step-by-step tutorials on
bridging to and from Aleo, shielding assets, and recovering interrupted transfers.

## Install

The bridge package includes the clients needed for Ethereum, Solana, and
Aleo, along with delegated proving for Aleo transactions. Install it in a
Python 3.10 or later environment before following the examples:

```sh
python -m pip install aleo-bridge-sdk
```

Import the package as `aleo_bridge`.

## Examples

The installed package includes runnable examples for quotes, transfers,
shielding, and recovery. Start with a script's command-line help:

```sh
python -m aleo_bridge.examples.quote_transfer --help
```

Use any script name from the [examples guide](examples/README.md) after
`aleo_bridge.examples.`, without the `.py` extension. No checkout is needed.

## Supported pairs

The bridge supports transfers to and from Aleo, connecting assets on Ethereum,
HyperEVM, and Solana with their corresponding assets on Aleo. Funds can be brought to
Aleo for use in payments and applications, then bridged back to the supported
external chain.

The table below shows the supported mainnet pairs in both directions, including
the asset sent, the asset received, and the provider handling the transfer.
Choose the source chain and asset first, then find the corresponding destination:

| Source chain | Source asset | Destination chain | Destination asset | Provider |
| --- | --- | --- | --- | --- |
| Aleo | ETH | Ethereum | ETH | Hyperlane |
| Aleo | WBTC | Ethereum | WBTC | Hyperlane |
| Aleo | USDT | Ethereum | USDT | Hyperlane |
| Aleo | SOL | Solana | SOL | Hyperlane |
| Aleo | BAT | Ethereum | BAT | Hyperlane |
| Aleo | USDG | Ethereum | USDG | Hyperlane |
| Aleo | BAT, USDG, or ZEC | Solana | BAT, USDG, or ZEC | Hyperlane |
| Aleo | jitoSOL or NVDAx | Solana | jitoSOL or NVDAx | Hyperlane |
| Aleo | HYPE | HyperEVM | HYPE | Hyperlane |
| Aleo | PAXG | Ethereum | PAXG | Hyperlane |
| Aleo | PAXG, TSLAx, SPYx, or QQQx | Solana | PAXG, TSLAx, SPYx, or QQQx | Hyperlane |
| Aleo | USDCx | Ethereum | USDC | Circle xReserve |
| Aleo | ALEO | BSC | Wrapped ALEO | Verulink |
| BSC | Wrapped ALEO | Aleo | ALEO | Verulink |
| Ethereum | ETH | Aleo | ETH | Hyperlane |
| Ethereum | WBTC | Aleo | WBTC | Hyperlane |
| Ethereum | USDT | Aleo | USDT | Hyperlane |
| Ethereum | BAT | Aleo | BAT | Hyperlane |
| Ethereum | USDG | Aleo | USDG | Hyperlane |
| Ethereum | PAXG | Aleo | PAXG | Hyperlane |
| Ethereum | USDC | Aleo | USDCx | Circle xReserve |
| Solana | SOL | Aleo | SOL | Hyperlane |
| Solana | BAT, USDG, or ZEC | Aleo | BAT, USDG, or ZEC | Hyperlane |
| Solana | jitoSOL or NVDAx | Aleo | jitoSOL or NVDAx | Hyperlane |
| Solana | PAXG, TSLAx, SPYx, or QQQx | Aleo | PAXG, TSLAx, SPYx, or QQQx | Hyperlane |
| HyperEVM | HYPE | Aleo | HYPE | Hyperlane |

BAT, USDG, and ZEC use SPL-collateral warp routes on Solana: BAT and ZEC are
classic SPL Token mints, USDG is Token-2022. The SDK builds both directions and
tracks Aleo-to-Solana delivery through the recipient's associated token account.
BAT has 18 decimals on Ethereum and Aleo but 8 on Solana, so amounts on a Solana
route must fit 8 decimals. On Aleo these three are ARC-22 tokens with their own
shield programs, so `shield` and `unshield` work for them like USDCx.

jitoSOL and NVDAx move between Solana and Aleo the same way. jitoSOL has 9
decimals on both chains and is a classic SPL Token mint; NVDAx has 8 decimals on
both chains and is a Token-2022 mint. NVDAx amounts are raw mint units: the SDK
does not apply the multiplier Solana wallets use to display the token. Both are
ARC-22 tokens on Aleo, so `shield` and `unshield` work for them too. A transfer
is refused while either chain has the token or its route paused.

HYPE moves between HyperEVM and Aleo. It is HyperEVM's native asset, so the
sender pays the amount and the relay fee together in HYPE. Add the HyperEVM
connection to the client the same way as any other EVM chain:

```python
bridge = Bridge(aleo, evm={"hyperevm": Ethereum(hyperevm_rpc_url, private_key=evm_private_key)})
quote = bridge.quote(source_chain="hyperevm", source_asset="hype", destination_chain="aleo",
                     amount="0.01", recipient=aleo_recipient, sender=evm_sender)
print(quote.amount_out, quote.fees)
```

PAXG reaches Aleo from Ethereum or Solana and can leave towards either, so a
withdrawal names its destination chain. It has 18 decimals on Ethereum and Aleo
but 6 on Solana: amounts on a Solana route must fit 6 decimals. TSLAx, SPYx, and
QQQx move between Solana and Aleo with 8 decimals on both chains; like NVDAx,
their amounts are raw mint units without the multiplier Solana wallets use for
display. All five are ARC-22 tokens on Aleo, so `shield` and `unshield` work for
them, and a transfer is refused while either chain has the token or its route
paused.

The registry version is `2026-12-23.hyperlane-private-mainnet.1`. Mainnet
non-ALEO Hyperlane routes include reviewed private deposit/withdrawal metadata,
and mainnet USDT uses `hyp_warp_token_usdt_v3.aleo` and
`shield_arc22_usdt.aleo`. Checkpoints and saved plans from the previous registry
version keep working for every unchanged route (all routes except migrated USDT).

## Public ALEO on BSC

Verulink moves public native ALEO to BSC and returns wrapped ALEO to a public
Aleo balance. Both directions need a destination claim and gas on both chains:
ALEO on Aleo and BNB on BSC. Add the BSC connection to the client:

```python
bridge = Bridge(aleo, evm={"bsc": Ethereum(bsc_rpc_url, private_key=evm_private_key)},
                checkpoints=FileCheckpointStore("./bridge-checkpoints"))
quote = bridge.quote(source_chain="aleo", source_asset="aleo", destination_chain="bsc",
                     amount="20", recipient=bsc_recipient)
print(quote.amount_out, quote.fees)
```

This uses the `Bridge`, `Ethereum`, and `FileCheckpointStore` imports and the
Aleo client shown in Setup. To return wrapped ALEO, swap the source and
destination chains and use an Aleo recipient. Private and record mint modes
are unavailable for Verulink.

Quotes read current fees, limits, peer contracts and pause state. The protocol
fee is charged in the source ALEO asset. Network gas is unpriced
(`Fee.amount=None`); it is an additional cost. Execute `quote.plan` to retain
the quoted minimum output, then use `wait` and `complete(progress)` when a
claim is ready. Verulink completion needs no secret nonce.

Save checkpoints before continuing after an interruption. Aleo recovery
rebroadcasts the saved prepared transaction. An approval-only BSC checkpoint
resumes with `resume(progress)` once its approval confirms. The burn is sent
only while that approval is unspent; a spent one means a burn already went
out, and recovery then needs its transaction hash from the wallet. After a
claim is submitted, recover or wait using its transaction ID. A claim that
reverts or is rejected moves nothing: the packet stays claimable and `wait`
returns `next == "complete"` again.

Completion requires the exact recipient delivery. A consumed packet alone
stays pending. When the claim was made elsewhere, pass its transaction ID to
`recover(checkpoint, destination_tx_id=...)`; it is verified like any other
claim. A screening hold is reported as failed with
`receipt.protocol_state["held"] == True`. Its checkpoint remains stored
because the recipient has not received the funds.

The [round-trip example](examples/verulink_roundtrip.py) previews both legs and
can resume a saved journey. Its return leg spends the verified amount received.
Checkpoints from the preceding registry remain valid for unchanged routes.

## Setup

To bridge assets to and from Aleo, create a `Bridge` client with the accounts
and network connections needed for the transfer. The client uses those
connections to check balances, quote costs, submit transactions, and monitor
whether the recipient has received the funds.

A bridge transfer can still be in progress when the application closes or
loses its connection. A journal is a local record of the transfer's details
and submitted transaction IDs, saved as checkpoints while the transfer
advances. After a restart, these checkpoints let the application identify the
original transfer, check what completed, and continue unfinished steps without
starting another transfer.

To retain this recovery information between sessions, attach a
`FileCheckpointStore` when creating the `Bridge` client, as shown below.

The setup below creates an Aleo account connection, adds Ethereum, and attaches
a journal. Solana can be added afterward for transfers involving SOL.

Run connected examples in the same Python session. Unless marked as observed,
output comments are illustrative; addresses, transaction IDs, and fees vary
by transfer.

```python
import os
from aleo import Aleo, HTTPProvider
from aleo_bridge import Bridge, Ethereum, FileCheckpointStore

aleo = Aleo(HTTPProvider("https://edge.provable.com/api", network="mainnet"))
aleo.default_account = aleo.account.from_private_key(os.environ["ALEO_PRIVATE_KEY"])
ethereum = Ethereum(
    "https://ethereum-rpc.publicnode.com",
    private_key=os.environ["EVM_PRIVATE_KEY"],
)
store = FileCheckpointStore("~/.aleo-bridge/checkpoints")
bridge = Bridge(aleo, ethereum=ethereum, checkpoints=store)
recipient = bridge.aleo_address()  # The configured account's aleo1… address.
```

To send or receive SOL through the bridge, include the Solana connection:

```python
from aleo_bridge import Solana

solana = Solana(
    os.environ["SOLANA_RPC_URL"],
    private_key=os.environ["SOLANA_PRIVATE_KEY"],
)
bridge = Bridge(aleo, ethereum=ethereum, solana=solana, checkpoints=store)
```

## Bridge assets

The following walkthrough sends 0.001 WBTC from Ethereum to the Aleo
recipient configured in Setup. It covers the full transfer: reviewing the
cost, submitting the deposit, and monitoring delivery.

The sender needs WBTC for the transfer and ETH for Ethereum transaction fees.
Complete the steps in order, retaining the quote and progress returned along
the way.

1. Get a quote with `quote` and review fees and the expected amount received.
2. Accept the quote by submitting its plan with `execute`.
3. Monitor delivery with `wait`.
4. If another action is requested, use `resume` for unfinished source work or
   `complete` for a private USDCx claim.

### 1. Get a bridge quote

A bridge quote shows the expected cost and amount received so the sender can
decide whether to proceed. Requesting one reads current network information
without signing or sending funds.

For this transfer, specify WBTC on both chains, the amount to send, and the
Aleo recipient. Then inspect the fees and expected output. Amounts use display
units: `"0.001"` means 0.001 WBTC.

```python
quote = bridge.quote(
    source_chain="ethereum",
    source_asset="wbtc",
    destination_chain="aleo",
    destination_asset="wbtc",
    amount="0.001",  # 0.001 WBTC, not atomic units.
    recipient=recipient,  # Aleo address receiving the WBTC.
)

for fee in quote.fees:
    print(fee.kind, fee.amount, fee.asset_id, "estimated" if fee.estimated else "")
    # Example: network 0.0001 ethereum/eth estimated (illustrative fee).
print(quote.amount_out)  # "0.001" WBTC for this Hyperlane quote.
```

Use `bridge_protocol="hyperlane"` or `"xreserve"` if more than one provider
matches the transfer. A route selected from `bridge.routes(...)` can also be
passed as `route=`. The API can infer a destination asset when only one route
fits; naming both assets keeps the intended transfer clear.

Keep `quote.plan` unchanged when accepting the quote so the submitted transfer
uses the reviewed asset, amount, and recipient. Request a new quote to change
those details.

### Paused routes

Every bridge deployment has an operator switch that can halt it: the `pause`
mapping on the Aleo warp and USDCx programs, `paused()` on Circle's xReserve
and CCTP transmitters, a pausable hook inside the Ethereum Hyperlane Mailbox,
and the enrolled-router table of the Solana warp program. `quote`, `execute`,
`resume` and `complete` read every switch that governs the route, on both
ends, right before they act, and refuse with `RoutePausedError` naming the
switch when one is set. A switch that cannot be read after retries refuses
with `PauseCheckError`; the SDK never proceeds on a guess.

Ask before quoting with `bridge.pause_status(route)`, which returns each
switch and its value:

```python
status = bridge.pause_status("hyperlane:aleo/eth->ethereum/eth")
print(status.paused, status.reason)
for switch in status.switches:
    print(switch.chain_id, switch.side, switch.locator, switch.switch, switch.state)
```

Reading the far side of an Aleo-origin route needs an RPC for that chain:
the one you configured, one saved with `profile.set_rpc_url("ethereum", url)`,
or the public read endpoint the registry pins. Those public endpoints are used
for pause reads only, never for signing.

### 2. Submit a bridge transaction from the source chain

The source transaction deposits the sender's funds into the bridge so they
can be delivered on the destination chain. This is the step that commits funds
and pays source-chain transaction fees.

After accepting the quote, submit its plan. A token transfer may first require
an approval, so one bridge transfer can involve several transactions. USDT may
also need an existing allowance reset before approval.

Call `execute` once and retain the returned progress to monitor the transfer.
The journal saves checkpoints as submission advances, allowing the application
to recover if it closes between approval and deposit.

```python
def show_checkpoint(checkpoint):
    print("Checkpoint ID:", checkpoint.id)  # Copy this ID for store.load(...).

progress = bridge.execute(quote.plan, on_checkpoint=show_checkpoint)
print(progress.receipt.source_tx_id)  # Ethereum transaction hash: 0x… (64 hex digits).
```

Once a source transaction has been submitted, do not call `execute` again for
the same transfer. Use the returned progress while the process stays alive, or
recover from the latest checkpoint after an interruption.

### 3. Monitor bridge progress

After submission, the bridge still needs to confirm the deposit and deliver
the funds. Monitoring establishes whether the recipient can use them or needs
to take another action, such as claiming private USDCx.

Pass the progress returned by submission to `wait`, then inspect the next
action. Monitoring does not sign or send another transaction.

```python
progress = bridge.wait(progress)
print(progress.next)  # "done" when delivered; otherwise inspect the next action.
```

Read `progress.next` to decide whether the recipient can use the funds or
another action is needed:

| `progress.next` | Caller action |
| --- | --- |
| `done` | Show completion. No further action is required. |
| `failed` | Show `progress.error`. Do not repeat a transaction that already succeeded. |
| `wait` | Call `wait` again; polling stopped at an application-selected status. |
| `resume` | Submit the remaining source operation with `resume`. |
| `complete` | Authorize the private USDCx mint with `complete`. |

A monitoring timeout leaves delivery unresolved; it does not cancel the
deposit. Keep checking the existing transfer instead of sending again.
`wait` allows 20 minutes by default and raises `PollingTimeoutError` with the
latest progress when that time expires.

Use this in place of the `wait` call above to keep that progress for another
check:

```python
from aleo_bridge import PollingTimeoutError

try:
    progress = bridge.wait(progress, timeout_seconds=1200)
except PollingTimeoutError as exc:
    if exc.progress is None:
        raise
    progress = exc.progress

print(progress.next, progress.receipt.source_tx_id)  # Example while pending: wait 0x…
```

If an approval succeeded but the deposit remains unfinished, continue the
transfer with `resume` when requested. It can submit the missing transaction
without repeating confirmed work. After deciding to continue:

```python
if progress.next == "resume":
    progress = bridge.resume(progress)
    progress = bridge.wait(progress)
```

A Private Bridge USDCx deposit needs the recipient to claim the funds with
their Aleo account; the bridge derives and keeps the claim nonce for its own
account. The [USDC Bridging Guide](#usdc-bridging-guide) explains that choice
and the `complete` call used to claim.

## Recover Funds

An application can lose its connection or close while a bridge transfer is
still in progress. Recovery finds that existing transfer, checks whether the
funds arrived, and identifies any remaining action. It does not refund or
repeat the deposit.

Start with the saved journal if one is available. The examples below show how
to recover a known checkpoint, find a transfer in the journal, or reconstruct
a supported transfer from chain history when no files remain.

A bridge journal saves checkpoints—records identifying the transfer and its
submitted transactions—so monitoring can continue after a restart. If no files
remain, some transfers can be recovered using their on-chain history.

### Recover with a bridge journal

A saved checkpoint identifies the transfer and the work already submitted,
allowing monitoring to continue after a restart. This path loads that record
and asks the network for the transfer's current progress.

Reopen the journal with the same network and connections. Select the latest
checkpoint ID from the submission callback or journal listing. New transfers use
a stable, readable filename such as
`2026-09-25_001_ethereum-wbtc_to_aleo-wbtc_0.001.json`. The date is UTC; the
counter distinguishes transfers started that day, even if their details match.
The name is reserved before submission and stays unchanged through recovery.
Pass the filename without `.json` to `store.load(...)`.

The journal retains its counter in hidden metadata, so deleting a completed
checkpoint does not reuse its number. Keep `.journal-counter` and `.journal.lock`
with the journal. Failed attempts can leave gaps; counters are local to this
journal, not globally unique.

For a concrete example, the repository includes a [checkpoint from a confirmed
Solana-to-Aleo transfer](examples/checkpoints/2026-09-25_001_solana-sol_to_aleo-sol_676.2.json).
It was reconstructed from the original transaction and checked against mainnet.
Its filename records when the example journal entry was created, not when the
original transaction was submitted. The Solana signature remains inside the JSON. Run this example from the
`bridge-sdk` directory; it reads the saved file and network without sending
funds:

```python
from aleo import Aleo, HTTPProvider
from aleo_bridge import Bridge, FileCheckpointStore, Solana

example_store = FileCheckpointStore("examples/checkpoints")
example_bridge = Bridge(Aleo(HTTPProvider()), solana=Solana())
checkpoint_id = (
    "2026-09-25_001_solana-sol_to_aleo-sol_676.2"
)
checkpoint = example_store.load(checkpoint_id)
if checkpoint is None:
    raise ValueError(f"No saved checkpoint for {checkpoint_id}")

progress = example_bridge.recover(checkpoint)
print(progress.next, progress.error)  # Observed on 2026-09-25: wait None.
```

This checkpoint belongs to an existing transfer, not the account configured in
Setup. Recovery reported a confirmed source transaction with delivery still
pending when checked. To recover an application's own transfer, use its
checkpoint store and the ID returned by that checkpoint. Older checkpoints
remain loadable by their original transaction or message IDs. `checkpoint.id`
is the journal key; `checkpoint.receipt_id` identifies the receipt and can change
as approval, submission, and delivery advance.

Recovery reports whether to keep waiting, finish a submission, or claim the
funds. It does not authorize those actions. Follow `progress.next`:

| `progress.next` | Action |
| --- | --- |
| `wait` | Call `bridge.wait(progress)` to continue monitoring. |
| `resume` | Call `bridge.resume(progress)` to submit the unfinished source operation. |
| `complete` | Call `bridge.complete(progress)` to mint private USDCx on Aleo (add `secret_nonce=` only if you supplied one at deposit). |
| `done` | Delivery is complete; no further action is needed. |
| `failed` | Inspect `progress.error` before deciding what to do. |

`resume` and `complete` can submit transactions. A private USDCx mint deposited
under a nonce you supplied requires that same nonce, which must be stored
separately from the journal; a derived nonce is found again from the identities
file beside the journal or re-derived from the account's view key.
**Do not call `execute` again after an ambiguous submission.** A timeout or lost
RPC response does not establish that the original transaction failed.

### Find saved bridge transactions

The journal can contain several transfers, and the checkpoint ID may not be
at hand. Listing the saved entries helps identify the intended transfer from
its asset, amount, and recipient.

Load the entries, inspect their details, and select one for recovery. This
step reads local files without contacting a network:

```python
result = store.load_checkpoints()

for checkpoint in result.checkpoints:
    print(checkpoint.id)  # Example: 2026-09-25_001_ethereum-wbtc_to_aleo-wbtc_0.001.
    print(checkpoint.intent["source"])  # {"chain": "ethereum", "asset": "wbtc"}
    print(checkpoint.intent["amount"])  # "0.001" for the WBTC example.

for error in result.errors:
    print(error.path, error.error)  # Identifies an unreadable file and the reason.
```

Select the intended transfer from `result.checkpoints` and pass it to
`recover` to check its current status. Entries are ordered by file modification
time, oldest first. An entry in `result.errors` means a file could not be
loaded; it does not mean the associated transfer failed.

### Recover without saved files

Losing the journal does not remove a submitted transfer from the chain. For
supported routes, the original transaction and its transfer details can be
used to restore monitoring without any saved files.

First locate the bridge deposit or dispatch in the source wallet's history or
a block explorer. Check its status, asset, amount, sender, and destination
recipient. A token approval alone does not identify a completed deposit.

For a **confirmed Ethereum-to-Aleo Hyperlane transfer**, those details are
enough to reconstruct the recovery data in memory. The example below recovers
a WBTC transfer on mainnet. Enter the original transfer's details from the
explorer; the amount is in WBTC, not its smallest units.

Use the Aleo and Ethereum connections from Setup, but construct the bridge
without a checkpoint store. This example reads the network and does not load
or write a journal, sign a transaction, or send funds:

```python
bridge = Bridge(aleo, ethereum=ethereum)
source_tx_id = input("Confirmed Ethereum bridge transaction hash: ").strip()  # 0x + 64 hex digits.
sender = input("Original Ethereum sender address: ").strip()  # 0x + 40 hex digits.
recipient = input("Original Aleo recipient address: ").strip()  # aleo1… address from the deposit.
amount = input("Original amount in WBTC: ").strip()  # Example: "0.001".

route = bridge.routes(
    source_chain="ethereum",
    source_asset="wbtc",
    destination_chain="aleo",
    bridge_protocol="hyperlane",
)[0]

recovery_data = {
    "version": 1,
    "intent": {
        "source": {"chain": "ethereum", "asset": "wbtc"},
        "destination": {"chain": "aleo", "asset": "wbtc"},
        "bridgeProtocol": "hyperlane",
        "amount": amount,
        "sender": sender,
        "recipient": recipient,
    },
    "route": {"id": route.id, "registryVersion": bridge.registry.version},
    "source": {"transactionId": source_tx_id},
}
progress = bridge.recover(recovery_data)
print(progress.next, progress.error)  # Example: wait None; done None after delivery.
```

This restores monitoring from the original transaction without a saved file.
Use `bridge.wait(progress)` to check delivery on Aleo; no new deposit is needed.
The installed SDK must still support the original route. The recovery data
above supplies the same transfer details that a journal would have retained.

Other routes may need additional information:

- **Private USDCx deposits:** recover the original commitment data from the
  Ethereum deposit. A nonce the bridge derived is re-derived from the account's
  view key at claim time. A nonce the application supplied cannot be
  reconstructed from public chain data; the recipient cannot complete the
  claim through this flow without it.
- **Aleo-origin transfers:** recovery can track source confirmation, but some
  delivery checks depend on the destination balance recorded before submission.
  Without that information, confirm receipt on the destination chain; the SDK
  may continue reporting delivery as pending.
- **Transactions never broadcast:** an unsubmitted proof cannot be recovered
  from the chain. First establish that no source transfer was submitted before
  starting another one.

The SDK does not yet reconstruct every route from a transaction hash alone.
The example above applies specifically to confirmed Ethereum-to-Aleo Hyperlane
transfers; do not reuse its recovery data for a different route.

Keep any private-mint nonce you supplied yourself separately: restoring a
checkpoint cannot replace that claim secret. Derived nonces sit beside the
journal in `.private-mint-identities.json`; back it up with the journal.
Checkpoints exclude private keys and private record plaintext, but can include
an authorized Aleo transaction awaiting broadcast.
Protect the journal accordingly. Applications with existing storage can save
checkpoints from `on_checkpoint` using `checkpoint.to_json()`.

## USDC Bridging Guide

USDC sent from Ethereum arrives on Aleo as USDCx, where it can be used in
payments and applications. The bridge offers three delivery options with
different visibility and claim requirements.

First choose whether the recipient needs a public or private balance and
whether the deposit may reveal their Aleo address. The examples then show
private delivery with and without a separate recipient claim.

### Choose how the recipient will use the funds

The choice affects both how the funds can be used on Aleo and what the
Ethereum deposit reveals. Compare the options below before requesting a
quote; the table maps each choice to its `mint_mode` setting.

**Public Bridge** delivers a public balance for payments and applications
that use publicly visible balances. Anyone can read the recipient's public USDCx balance. Delivery
requires no further action from the recipient.

**Public Bridge to Private Balance** delivers a private record for payments
and applications that accept private funds. Its contents are encrypted rather than stored in a
public balance. The bridge can deliver this record without requiring the
recipient to return and claim it. However, the Ethereum deposit still reveals
the recipient's Aleo address: receiving funds privately does not, by itself,
hide who received the deposit.

**Private Bridge** suits transfers where the Ethereum deposit should not
reveal the recipient's Aleo address. The recipient must
return to claim the funds and keep a secret needed for that claim. Choose this
option only when the recipient can complete that extra step.

The Ethereum sender and deposited USDC amount remain public in all three
cases. Concealing the Aleo address does not conceal the Ethereum transaction.

| Recipient's needs | Delivery choice | Quote setting |
| --- | --- | --- |
| A public balance, with no claim step | Public Bridge | `mint_mode="public"` (default) |
| Funds for private use, with no claim step; the deposit may reveal the Aleo address | Public Bridge to Private Balance | `mint_mode="record"` |
| Funds for private use without publishing the Aleo address in the deposit; the recipient can claim them later | Private Bridge | `mint_mode="private"` |

### Bridge Privately: Hide the balance

Public Bridge to Private Balance delivers an encrypted USDCx record ready
for private payments. The recipient does not need to return for a separate
claim, but the Ethereum deposit still identifies their Aleo address.

This example requests a quote for that delivery option, submits the deposit,
and monitors it until the funds arrive.

The sender needs USDC for the transfer and ETH for transaction fees. Review
the cost and expected amount received before submitting the deposit.

Using the client from Setup, request a private record with `mint_mode="record"`.
Change it to `"public"` to receive a public balance instead:

```python
usdc_quote = bridge.quote(
    source_chain="ethereum",
    source_asset="usdc",
    destination_chain="aleo",
    destination_asset="usdcx",
    amount="2",  # 2 USDC, not 2 atomic units.
    recipient=bridge.aleo_address(),
    mint_mode="record",  # Use "public" to receive a public balance.
)
print(usdc_quote.fees)  # Fee entries include asset_id, amount, and estimated.
print(usdc_quote.amount_out)  # Expected USDCx amount in display units.
```

Submit the deposit after accepting the quote, then monitor it until delivery
finishes. The recipient does not need to take part in this step:

```python
usdc_progress = bridge.execute(usdc_quote.plan)
usdc_progress = bridge.wait(usdc_progress)
print(usdc_progress.next, usdc_progress.error)  # done None when delivery completes.
```

### Bridge Privately: Hide the balance and recipient

Private Bridge conceals the recipient's Aleo address in the Ethereum deposit
and delivers funds as a private balance. Unlike automatic delivery, it requires
the recipient to claim the funds before spending them.

The deposit commits the recipient to a secret nonce, and the claim reveals that
nonce. When the recipient is the bridge's own Aleo account and the client keeps
a journal (`Bridge.from_profile()`, or `checkpoints=FileCheckpointStore(...)`),
the bridge derives the nonce from the account's view key the way the Shield
wallet does, keeps it beside the journal, and supplies it again at claim time.
Nothing needs to be saved by hand. Request a quote with `mint_mode="private"`:

```python
private_quote = bridge.quote(
    source_chain="ethereum",
    source_asset="usdc",
    destination_chain="aleo",
    destination_asset="usdcx",
    amount="2",  # 2 USDC, not 2 atomic units.
    recipient=bridge.aleo_address(),  # The bridge's own account: the nonce is derived for it.
    mint_mode="private",
)
print(private_quote.fees)  # Review Ethereum fees before submitting.
print(private_quote.amount_out)  # Expected USDCx amount in display units.
```

After the deposit is confirmed and Circle has attested it, the recipient can
claim the USDCx. `progress.next == "complete"` indicates that the claim is
ready. Claiming requires the recipient to authorize an Aleo transaction and
can incur an Aleo fee:

```python
private_progress = bridge.execute(private_quote.plan)
private_progress = bridge.wait(private_progress)

if private_progress.next == "complete":  # The deposit is ready for the recipient to claim.
    private_progress = bridge.complete(private_progress)
    private_progress = bridge.wait(private_progress)

print(private_progress.next, private_progress.error)  # done None after the claim confirms.
```

Derived nonces live in `.private-mint-identities.json` inside the journal
directory, with a `.counter` file beside it. Treat both like a view key: the
file holds the secrets that open the deposits, so protect it and back it up
with the journal. Losing the identities file does not lose the funds. The claim
re-derives the nonce from the view key by counting up, then saves it again. The
`.counter` file is what keeps every deposit on a fresh nonce; if it is lost too,
set it to a number above the last counter you used before depositing again,
otherwise a later deposit can reuse a nonce and be linked to an earlier one.
Pass `private_mint_identities=` to `Bridge(...)` to keep the identities
elsewhere.

Counters are local to this store and are not coordinated with Shield or other
SDK installations. Using the same Aleo account with independent stores can
repeat commitments and link deposits on chain; Shield-compatible derivation
is retained with this privacy tradeoff.

When an identity is missing, recovery scans up to 10,000 counters. This may
pause a confirmed recovery call, including when the deposit used a caller-supplied
nonce. The range is not shortened to the current store's counter, because a
restored backup can predate the deposit. Pass the original `secret_nonce` for
caller-managed deposits to avoid a scan. Confirmation previews only check
availability; they never scan or save identities.

#### Bring your own nonce

Pass `secret_nonce=` to deposit under a nonce the application manages. This is
required when the recipient is not the bridge's own account, since only the
recipient's wallet should hold its secrets, and useful when an application keeps
its own secret store. The same value must come back on `execute`, `resume` and
`complete`; the bridge never stores a supplied nonce and the journal excludes
it. Generate it with `str(aleo.mainnet.Scalar.random())` and save it before
sending funds. An explicit `0scalar` provides no secrecy. Omitting the nonce
on lifecycle execution derives one when possible or raises; only the low-level
`eth.deposit_usdc` retains the `0scalar` default.

```python
secret_nonce = os.environ["BRIDGE_MINT_SECRET_NONCE"]  # Aleo scalar: decimal digits + "scalar".
private_quote = bridge.quote(
    source_chain="ethereum", source_asset="usdc",
    destination_chain="aleo", destination_asset="usdcx",
    amount="2", recipient=recipient, mint_mode="private", secret_nonce=secret_nonce,
)
private_progress = bridge.wait(bridge.execute(private_quote.plan, secret_nonce=secret_nonce))
if private_progress.next == "complete":
    private_progress = bridge.wait(bridge.complete(private_progress, secret_nonce=secret_nonce))
```

If the application closes or monitoring times out, the deposit may still be
in progress. Recover the existing transfer rather than sending USDC again; a
supplied nonce must be given again for any remaining deposit or claim step. See
[Recover Funds](#recover-funds).

## Private Hyperlane transfers

A private deposit hides the Aleo recipient on the source chain. A private
withdrawal spends a token record directly. The amount and remote address
are still public. Public bridging remains the default.

The SDK covers the same 17 mainnet token pairs as
[Veil](https://github.com/ProvableHQ/veil/pull/223) directly in
`DEFAULT_REGISTRY`. Each direction requires its own deployed Aleo function.
The SDK refuses a private quote if the reviewed function is unavailable.
Native ALEO stays public. Mainnet USDT uses `hyp_warp_token_usdt_v3.aleo` and
`shield_arc22_usdt.aleo`.

### Receive a private record

Get a fresh address encoding from the issuing wallet for the intended Aleo
recipient and network. Keep its recovery information. The wallet must be
able to reproduce the scalar that opens the commitment. An unused mapping
cannot rule out a deposit still in flight. Never reuse an encoding for
another transfer.

With a configured bridge and a persistent checkpoint store, pass the
wallet's 64 lowercase hex characters without a prefix. For a local account,
derive that value with
`aleo_bridge.private_mint.derive_address_commitment(recipient, secret_nonce, bridge.network)`
using a fresh scalar kept in your own secret store. The SDK does not
generate or save a Hyperlane scalar.

```python
quote = bridge.quote(
    route="hyperlane:ethereum/eth->aleo/eth",
    amount="0.001", sender=bridge.ethereum.address, recipient=recipient,
    mint_mode="private", commitment_hex=commitment_hex,
)
print(quote.amount_out, quote.fees)
```

After reviewing the quote, submit the deposit once. A local signer can
claim the funds when the destination balance is available.

```python
progress = bridge.wait(bridge.execute(quote.plan))
if progress.next == "complete":
    progress = bridge.wait(bridge.complete(
        progress, secret_nonce=secret_nonce, proving="local",
    ))
```

For an external wallet, get the exact algorithm grants with
`bridge.hyperlane.private_grants(quote.plan)`. When the claim is ready,
send the result of
`bridge.hyperlane.private_wallet_call(progress.plan, receipt=progress.receipt)`
to your wallet adapter. It asks the wallet to supply the route-bound
secret and the recipient proof. Save the returned transaction ID and
pass it to `bridge.recover(checkpoint, destination_tx_id=tx_id)`.
The Python SDK builds the request. Your application connects to the wallet.

To recover, load the most recent checkpoint with `bridge.recover(checkpoint)`.
A funded commitment can be recovered without source history. A matching
accepted claim and zero remaining balance prove completion. A partial
claim can require another `complete` call. If submission is interrupted,
recover the saved transaction before attempting any new signature.
`PrivateHyperlaneSubmissionError.checkpoint` retains the recovery state.
Keep checkpoints confidential. They associate a public commitment with a
recipient even though they omit secrets, proofs and plaintext records.

Use `bridge.hyperlane.claimable_amount(route_id, commitment_hex)` to inspect
one balance. A missing mapping returns `None`. A previously claimed encoding
can return zero. To discover earlier encodings, call
`bridge.hyperlane.scan_address_encodings(route_id, derive, start_counter=0, max_counters=100)`.
The callback must reproduce existing commitment hex strings by counter,
without issuing new ones. Continue from `next_counter`.

### Withdraw a private record

Review the gross token amount, included protocol fee, net destination
units, and dispatch credits. The SDK applies source, wire and destination
precision in order. Call `quote.total_microcredits(execution_fee)` to add a
separately priced execution fee.

```python
quote = bridge.quote(
    route="hyperlane:aleo/usdt->ethereum/usdt", amount="1",
    recipient=evm_recipient, private_transfer=True,
)
print(quote.protocol_fee_atomic, quote.amount_out, quote.payment_microcredits)
```

After review, supply a token record covering the gross amount and a
separate credits record covering both hooks. If omitted, record selection
requires an already configured scanner. A private execution fee needs
a third, distinct record. The SDK checks the quote again before signing
and broadcast. A fee change requires a fresh quote.

```python
progress = bridge.execute(
    quote.plan, record=token_record, dispatch_record=dispatch_record,
    fee_record=execution_fee_record, proving="local",
)
progress = bridge.wait(progress)
```

To inspect the equivalent wallet request, call
`bridge.hyperlane.private_wallet_call(quote.plan)`. It contains record
filters and a request for the signer proof. Never submit both paths.

### Try a read-only testnet quote

Use the reviewed Sepolia deployment with a testnet Aleo client. The
following example needs no signing keys and sends no funds.

```python
from aleo import Aleo, HTTPProvider
from aleo_bridge import Bridge, TESTNET_ETH_REGISTRY

testnet = Bridge(
    Aleo(HTTPProvider("https://edge.provable.com/api", network="testnet")),
    registry=TESTNET_ETH_REGISTRY,
)
quote = testnet.quote(
    route="hyperlane:aleo-testnet/eth->sepolia/eth",
    recipient="0x" + "11" * 20, amount="0.001", private_transfer=True,
)
print(quote.amount_out, quote.payment_microcredits)
```

For the opposite direction, configure a Sepolia Ethereum connection,
use `hyperlane:sepolia/eth->aleo-testnet/eth`, and pass a fresh testnet
commitment and the sender address.

## Shielding Assets

Assets already held on Aleo can be moved between a public balance and an
encrypted private record. Shielding prepares funds for private payments;
unshielding makes them public when a bridge withdrawal requires it. Earlier
public deposits remain visible.

Whether either step is needed depends on the bridge provider. Check the
requirements below, then shield or unshield only the amount needed.

- **Hyperlane** supports public delivery and withdrawals by default. On
  upgraded routes, [private transfers](#private-hyperlane-transfers) can
  deliver and spend token records directly.
- **xReserve** can deliver USDCx as a public balance or a private record.
  Private delivery needs no additional shielding. A private USDCx withdrawal
  spends the record directly, so it needs no unshielding. Use `mode="public"`
  when withdrawing from a public balance.

### Shield a public balance

Shielding lets the account use publicly held tokens in private payments and
applications. The funds must already be available in its public Aleo balance.

After bridge delivery confirms, select the amount to shield and submit the
conversion. This example shields 0.01 bridged SOL:

```python
receipt = bridge.shield("aleo/sol", amount="0.01").delegate()  # Shield 0.01 SOL on Aleo.
print(receipt.transaction_id)  # Aleo transaction ID, beginning with at1.
```

### Unshield for a Hyperlane withdrawal

Public Hyperlane withdrawals spend public balances, so funds held in a private
record must be unshielded first. This step makes the withdrawal amount public
on Aleo; it does not yet send funds to another chain.

First select an unspent record with `record=`, or use the hosted scanner to
find one. Then unshield the required amount and wait for confirmation before
starting the bridge withdrawal.

**Scanner registration shares the account's view key with the service**, which
can then decrypt the account's records. Supply the record explicitly to avoid
that disclosure. If hosted discovery is acceptable, register the account:

```python
registration = bridge.aleo.records.register(bridge.aleo.default_account)
if not registration.get("ok"):
    raise RuntimeError(f"Scanner registration failed: {registration}")
```

Once the scanner has indexed a sufficient unspent record, unshield the amount
needed for the withdrawal:

```python
receipt = bridge.unshield("aleo/sol", amount="0.01").delegate()  # Return 0.01 SOL to a public balance.
print(receipt.transaction_id)  # Aleo transaction ID, beginning with at1.
```

Wait for the unshielding transaction to confirm before bridging those funds.
The same record-discovery requirement applies to private xReserve withdrawals;
supplying `record=` avoids the hosted scanner.

Shielding and unshielding each submit a separate Aleo transaction with a fee.
A failed conversion does not reverse or repeat the bridge transfer.

## Understand transfer costs

A bridge transfer can incur transaction fees, relay costs, and provider fees
in addition to the amount sent. Some fees require a different asset—for
example, sending WBTC from Ethereum still requires ETH for gas.

Before accepting a quote, check each fee's currency, keep enough to cover it,
and review the expected amount the recipient will receive. The list below
explains the costs associated with each chain and provider.

`quote.fees` names each fee's asset, chain, amount, and whether it is estimated.
`quote.amount_out` gives the expected destination amount when available.
Estimated costs and received amounts can change before the transfer completes.

- Ethereum transfers need ETH for gas in addition to the asset being sent.
  An approval can add a transaction. `Ethereum` applies a minimum EIP-1559
  priority fee of 0.1 gwei by default; `min_priority_fee_wei` changes it.
- Aleo-origin Hyperlane transfers pay the relayer in credits as well as paying
  an Aleo transaction fee. Execution refreshes the relayer payment before
  proving unless `gas_payment_microcredits` is supplied explicitly. That
  override is in microcredits: 1,000,000 microcredits equal one credit.
- Solana transfers need SOL for transaction fees, relay costs, and creation of
  Hyperlane message accounts, in addition to the amount being transferred. For
  BAT, USDG, ZEC, jitoSOL, NVDAx, PAXG, TSLAx, SPYx, and QQQx the amount leaves the
  sender's token account and the quote's `total_lamports` covers the SOL fees only;
  the sender needs both.
- xReserve withdrawal quotes use the registry's configured fee of 2 USDCx and
  mark it as estimated. The burn must exceed that amount. The actual delivery
  depends on the provider's fee.

Use a reliable Ethereum RPC endpoint and serialize transfers from the same
Ethereum account so concurrent submissions do not compete for a nonce.

## Agents and MCP

An agent can help a caller find a route, review its costs, and monitor a
transfer. An application can limit the agent to those read operations or also
allow it to submit transactions after explicit confirmation.

Agents can use the installed examples as reference flows without cloning the
repository. Run `python -m aleo_bridge.examples.quote_transfer --help`, or
choose another script from [Examples](#examples). The packaged scripts show
argument handling, submission, monitoring, and recovery.

The example below exposes the bridge tools and requests a USDC quote. It does
not submit a deposit. Afterward, choose whether the application should expose
submission tools or connect through MCP.

```python
from aleo_bridge import bridge_tools, dispatch_tool

tools = bridge_tools()
result = dispatch_tool(bridge, "bridge_quote", {
    "source_chain": "ethereum", "source_asset": "usdc", "destination_chain": "aleo",
    "amount": "2", "recipient": bridge.aleo_address(),
})
```

For an agent that only advises or monitors, use
`bridge_tools(include_writes=False)`. Status, route, quote, and recovery tools
can then inspect transfers without moving funds.

To permit a deposit, claim, resumed submission, shielding, or unshielding,
the corresponding write tool requires `confirm: true`. Without confirmation,
it returns the quote or recovered progress and `how_to_confirm` instructions
instead of submitting a transaction.

Use `python -m aleo_bridge` to obtain the package's agent instructions.
For an MCP client, install `aleo-bridge-sdk[mcp]` and configure
`python -m aleo_bridge.mcp` as its stdio server.

## Development

The development setup supports checking SDK changes without submitting live
transactions. It includes the offline test suite and a check that the generated
agent guide matches the SDK.

Create an environment, install the development dependencies, then run both
checks:

```sh
cd bridge-sdk && python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q -m "not live"          # hermetic suite
.venv/bin/python codegen/gen_context.py --check      # AGENTS.md is generated from docstrings
```

## Asset discovery and client configuration

### Find supported assets and routes

A route identifies an asset pair that can be bridged between two chains.
Finding routes first helps an application offer transfers supported by the
configured network.

The example below lists routes from Ethereum to Aleo. It reads the package's
catalog without contacting a network or requesting a signature.

```python
routes = bridge.routes(source_chain="ethereum", destination_chain="aleo")
for route in routes:
    print(route.id, route.protocol, route.availability)
    # Example: hyperlane:ethereum/wbtc->aleo/wbtc hyperlane active
```

Use the chain and asset names from these results when requesting a quote.
For deployment inspection, `include_unavailable=True` also returns entries
that cannot yet be used. Offer a transfer only when `route.active` is true.

Complete runnable scripts, including error handling and recovery, are in
[examples](examples/README.md).

### Solana key formats

Solana wallets and command-line tools export account keys in different
formats. A wallet commonly exports a base58 string, while a Solana CLI keypair
file contains a JSON array of 64 integers. Both represent signing keys; use
the key for the account that holds the SOL needed for the transfer and fees,
rather than its public address. The bridge accepts either format without
manual conversion.

### Reuse existing clients and signers

Applications already using Web3.py or solana-py can reuse their clients and
signers through `Ethereum(w3=..., signer=...)` or
`Solana(client=..., signer=...)`. Omit the side-chain signer for an application
that only reads balances, quotes, or status.

### Sign with Privy or Dynamic server wallets

A backend can bridge from an existing Privy or Dynamic server wallet without
holding a chain private key. The provider signs each source transaction
remotely; the bridge still builds the transaction, broadcasts it through the
configured RPC, writes the journal, and recovers from it. Both providers'
official Python SDKs (`privy-client` and `dynamic-wallet-sdk`) install with
`aleo-bridge-sdk`; the Dynamic SDK requires Python 3.11 or newer.

Both providers expose the same signer shape. A signer plugs into the `signer`
argument of `Ethereum` or `Solana`, and the `Bridge` lifecycle is unchanged:

```python
from privy import PrivyClient
from aleo_bridge.privy import PrivyEvmSigner, PrivySolanaSigner

privy = PrivyClient(app_id=os.environ["PRIVY_APP_ID"], app_secret=os.environ["PRIVY_APP_SECRET"])
ethereum = Ethereum("https://ethereum-rpc.publicnode.com", signer=PrivyEvmSigner(
    privy, wallet_id=os.environ["PRIVY_EVM_WALLET_ID"], address=os.environ["PRIVY_EVM_ADDRESS"]))
solana = Solana(os.environ["SOLANA_RPC_URL"], signer=PrivySolanaSigner(
    privy, wallet_id=os.environ["PRIVY_SOLANA_WALLET_ID"], address=os.environ["PRIVY_SOLANA_ADDRESS"]))
bridge = Bridge(aleo, ethereum=ethereum, solana=solana, checkpoints=store)
```

```python
from dynamic_wallet_sdk import DynamicEvmWalletClient, DynamicSvmWalletClient
from aleo_bridge.dynamic import DynamicEvmSigner, DynamicSolanaSigner

environment_id, api_token = os.environ["DYNAMIC_ENVIRONMENT_ID"], os.environ["DYNAMIC_API_TOKEN"]
ethereum = Ethereum("https://ethereum-rpc.publicnode.com", signer=DynamicEvmSigner(
    DynamicEvmWalletClient(environment_id), address=os.environ["DYNAMIC_EVM_ADDRESS"],
    api_token=api_token, password=os.environ["DYNAMIC_EVM_WALLET_PASSWORD"]))
solana = Solana(os.environ["SOLANA_RPC_URL"], signer=DynamicSolanaSigner(
    DynamicSvmWalletClient(environment_id), address=os.environ["DYNAMIC_SOLANA_ADDRESS"],
    api_token=api_token, password=os.environ["DYNAMIC_SOLANA_WALLET_PASSWORD"]))
bridge = Bridge(aleo, ethereum=ethereum, solana=solana, checkpoints=store)
```

Constructing a signer contacts neither the provider nor a chain. Call
`signer.resolve()` at startup to confirm the credentials and the wallet:
Privy must report a wallet of the right chain at the configured address for
the wallet id, and Dynamic must find a wallet of the right chain at the
address, with the configured `wallet_id` when one is given. Otherwise the
first signature does the same check. Privy wallets whose policy requires an
owner signature take `authorization_private_keys=[...]`. Dynamic wallets need
the `password` used when their shares were backed up to Dynamic, or
caller-managed `key_shares`; a Dynamic signer built with `api_token=`
re-authenticates hourly because Dynamic's session token is short-lived.
Dynamic's EVM wallets sign legacy transactions, so the Ethereum connection
prepares a `gasPrice` transaction for them automatically.

Every remote signature is verified locally before broadcast: an Ethereum
transaction must recover to the configured address and carry exactly the
requested recipient, value, calldata, nonce, gas, fees and chain id, and a
Solana signature must verify over the exact message the bridge built. The signers add no
signing or broadcast retries. After an uncertain submission, recover from
the journal instead of starting the same transfer again. The
`privy_wallets.py` and `dynamic_wallets.py` [examples](examples/README.md)
bridge ETH or SOL from a server wallet to Aleo.

### Delegated and local proving

Aleo transactions require a cryptographic proof before they can be submitted.
The bridge uses Aleo's delegated proving by default: a proving service generates
the proof, so the application does not need to perform that computation. The
service receives the transaction contents, but the private key stays with the
application.

Applications that need to keep transaction contents out of the proving service
can configure local proving with `proving="local"` on `execute`, `resume`, or
`complete`. The application's machine then generates the proof and may need
to download proving parameters.
# Arc and native USDC

Bridge USDC between Arc and Aleo with xReserve, or between Arc and Ethereum,
Base, or Arbitrum with CCTP V2. All eight directions are mainnet routes.
Existing Ethereum and Solana calls keep their defaults.

```python
from aleo_bridge import Bridge, Ethereum

bridge = Bridge(aleo, evm={
    "ethereum": Ethereum(ethereum_rpc, private_key=evm_key),
    "arc": Ethereum(arc_rpc),  # Reads destination delivery; forwarding needs no destination signer.
})
quote = bridge.quote(
    source_chain="ethereum", source_asset="usdc", destination_chain="arc",
    amount="5", recipient=recipient,
    cctp={"speed": "fast", "forwarding": True, "max_fee": "0.1"},
)
# After reviewing quote.amount_out and quote.fees:
progress = bridge.execute(quote.plan, on_checkpoint=save_checkpoint)
```

`cctp` defaults to standard finality and forwarding. `max_fee` is a decimal USDC
ceiling. When omitted, the quote adds 10% headroom to current protocol and forwarding
fees, rounded up to the next USDC atomic unit and capped below the transfer amount.
Execute the returned plan to preserve that visible ceiling. Explicit caps are never
increased. Fees are refreshed before approval and burn. If fees exceed the cap after
approval, execution returns `SOURCE_SUBMISSION_PENDING` (`next="resume"`) with a
`sourceError` explanation. Resume that progress when fees fall within its saved cap;
no burn is submitted while fees exceed it. A restart can recover the approval checkpoint
and resume the same transfer. Do not execute a new transfer to retry a submitted one.
For forwarded delivery, `amount_out` deducts the full approved budget, while the
verified destination mint may deduct less. CCTP transfers and addresses are public.

CCTP recovery scans at most ten 1,000-block log batches per status call. Keep polling
the same client to reconcile older approvals or backfill older destination receipts.
Scan progress is held in memory and anchored to a checked block hash; restarting the
client safely restarts the scan. Incomplete source scans never authorize another burn,
and a used destination nonce alone never substitutes for mint receipt verification.

Use `bridge.evm("arc")` to read the Arc connection. Environment-based setup recognizes
`ARC_RPC_URL`, `BASE_RPC_URL`, `ARBITRUM_RPC_URL`, and `HYPEREVM_RPC_URL`, sharing `EVM_PRIVATE_KEY`
when present. These mainnet-only RPC variables are ignored for testnet clients.
The shipped examples and the live suite fall back to public providers when a
variable is unset (`https://rpc.mainnet.arc.io`, `https://base-rpc.publicnode.com`,
`https://arbitrum-one-rpc.publicnode.com`).
Explicit `evm` connections take precedence and must match the client's network. Read-only connections
do not need a key. Arc gas balances use 18 decimals; the USDC token interface uses
6 decimals. These are two views of the same funds, so keep a gas reserve rather
than counting them as separate assets.

Recover every interrupted transfer from its checkpoint. CCTP checkpoints retain
the source sender, options, fee ceiling, and submitted transaction identifiers;
they exclude message and attestation bodies. Recovery reads chain evidence and
does not sign. An approval with no visible transaction or receipt stays pending.
If you selected a confirmed replacement after verifying that the original is no
longer visible, pass `approval_replacement={"original_transaction_id": old_hash,
"replacement_transaction_id": new_hash}` to `recover`. The original hash remains
in the saved history. Replacement is refused after a burn has been submitted.

Set `forwarding=False` to submit the destination mint yourself with
`bridge.complete(progress)`. For stalled forwarding, explicitly authorize fallback
with `bridge.complete(progress, manual_mint=True)`. This requires a destination
signer and native gas. Completion refreshes the attestation and nonce first and
does not repeat a known pending destination transaction. A consumed nonce alone
does not prove delivery: the matching message event and exact USDC mint are required.

For Arc → Aleo, select `source_chain="arc"`, `source_asset="usdc"`, and
`destination_chain="aleo"`; public, record, and private mint modes work as on
Ethereum, including the derived claim nonce for the bridge's own account.
Aleo → Arc burns use domain 26, enforce a two-USDCx minimum, and fetch a live
withdrawal fee estimate again before proving. Provider errors are surfaced instead
of presenting a static estimate as current. Public outbound xReserve delivery is
observed through the recipient balance; it has no CCTP-style transaction proof.

Checkpoints from registry `2026-08-31.solana-deposits.1` remain recoverable only
for the 22 original routes whose pinned deployment fingerprints still match.
Unknown versions and old version labels attached to new routes are rejected.

Runnable Arc examples and explicit live-test gates are described in
[examples/README.md](examples/README.md). No live test runs by default.

<a id="compliance"></a>

## Compliance

A USDCx unshield and a private xReserve burn prove in zero knowledge that the
signer's private address is not on the USDCx freezelist. The SDK builds that
Merkle exclusion proof locally and passes it as a private input of the
transaction. The program checks the Merkle paths inside the transaction proof,
and its finalize compares the reconstructed root with the root stored on
chain. The network verifies that the signer is absent from the list without
seeing the signer's address or the paths. The recipient of an unshield stays
public.

Proof generation is on by default. Leave `compliance_proofs` unset and the
SDK does the work; set it only to replace the proof the SDK would build.

### Functions that take a compliance proof

Each call takes one `[MerkleProof; 2]` bundle: two Merkle paths proving that
the signer is absent from the asset's freezelist.

| Function | When a proof is needed | Program function |
| --- | --- | --- |
| `bridge.unshield()` | Unshielding an ARC-22 asset such as USDCx | `transfer_private_to_public` |
| `bridge.execute()` | An Aleo USDCx xReserve burn with `mode="private"`, the default | `private_burn` |
| `bridge.xreserve.burn()` | The same private burn as a single call | `private_burn` |

The subject is always the signer, even when the unshield recipient is another
address. ARC-20 unshielding, `bridge.shield()`, and burns with `mode="public"`
or `mode="public-as-signer"` take no proof.

### Automatic generation

Before each call the SDK reads the list's current root
(`freeze_list_root[1u8]` on `usdcx_freezelist.aleo`). When the root changed
since the last call it downloads the published tree from
`GET /programs/{id}/compliance/freeze-list`, checks that the tree ends in that
root, builds the signer's witness, and checks that the witness reconstructs
the root. Trees and witnesses stay in memory per client, list, and root, so
while the root is unchanged nothing beyond the root is read. An empty list
uses the empty-tree witness without a download. A frozen signer, a missing
root, or a published tree that does not match the root raises
`ConfigurationError` before anything is proved or a fee is paid; the message
says which. The cache holds at most 16 lists and 256 addresses per list and
does not survive a restart.

The list is found through the token program's imports:
`usdcx_stablecoin.aleo` imports `usdcx_freezelist.aleo`, and the testnet
programs carry a `test_` prefix. `bridge.freezelist.exclusion_proof(address,
program)` returns the bundle for any address, and
`bridge.freezelist.clear_cache()` drops the cached trees.

### Optional proof inputs

`compliance_proofs` takes a `ComplianceProofs` value: one bundle, or `None`.

| Value | Meaning |
| --- | --- |
| `None` (the default) | The SDK builds the proof. |
| An encoded `[MerkleProof; 2]` string | Used as given. |
| `MerkleProofPair(...)` or `(MerkleProofInput, MerkleProofInput)` | The same proof as structured values. `MerkleProofInput` takes siblings as ints or `"...field"` literals. |
| A one-element tuple of any of the above | The same, in the tuple form the Shield Swap SDK uses. |

`merkle_proof=` is the earlier name for the string form and still works. A
supplied proof bypasses the root read and the witness check, so its freshness
is the caller's responsibility.

```python
from aleo_bridge import MerkleProofInput, MerkleProofPair

receipt = bridge.unshield("aleo/usdcx", amount="2.5").delegate()  # proof built by the SDK

bundle = MerkleProofPair(MerkleProofInput(siblings=(0,) * 16, leaf_index=1),
                         MerkleProofInput(siblings=("0field",) * 16, leaf_index="1u32"))
receipt = bridge.unshield("aleo/usdcx", amount="2.5", compliance_proofs=bundle).delegate()
```
