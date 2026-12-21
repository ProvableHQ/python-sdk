# Bridge examples

Use these scripts to check a transfer's cost, send assets to and from Aleo, or continue a
transfer after an interruption. Each script runs independently and reports
whether the work finished, needs attention, or is still pending.

These examples use **mainnet**. Install the bridge SDK in a Python environment:

```sh
python -m pip install aleo-bridge-sdk
python -m aleo_bridge.examples.quote_transfer --help
```

Every script in the table below is included in the wheel. Run it with
`python -m aleo_bridge.examples.<script_name>`, omitting `.py`. For example:

```sh
python -m aleo_bridge.examples.quote_transfer \
  --sender 0x19E7E376E7C213B7E7e7e46cc70A5dD086DAff2A \
  --recipient aleo1rs6fdxg703s3em27uhxsehhfd8znaly22jt6upggrxc77q8d9yfq33pk28 \
  --amount 0.001
```

The checkout commands below also work when run from `bridge-sdk/`.
Saved checkpoints are not packaged. Quote and status commands do not sign
transactions. `--execute`, `--action resume`, and `--action complete` can spend
real funds. Review a quote before submitting a new transfer.

| Script | What it helps you do |
| --- | --- |
| [quote_transfer.py](quote_transfer.py) | Review the cost of sending WBTC from Ethereum to Aleo. |
| [bridge_wbtc.py](bridge_wbtc.py) | Send WBTC and monitor its arrival as a public Aleo balance. |
| [bridge_sol.py](bridge_sol.py) | Send native SOL from Solana to a public Aleo balance. |
| [bridge_usdc_private_balance.py](bridge_usdc_private_balance.py) | Receive private USDCx automatically; the Ethereum deposit still reveals the Aleo recipient. |
| [bridge_usdc_private_recipient.py](bridge_usdc_private_recipient.py) | Hide the Aleo recipient in the deposit, then claim private USDCx with a nonce the bridge derives and keeps, or one you supply. |
| [bridge_wbtc_to_ethereum.py](bridge_wbtc_to_ethereum.py) | Return public Aleo WBTC to Ethereum. |
| [bridge_sol_to_solana.py](bridge_sol_to_solana.py) | Return public Aleo SOL as native SOL on Solana. |
| [bridge_arc22_hyperlane.py](bridge_arc22_hyperlane.py) | Move BAT, USDG, ZEC, jitoSOL, NVDAx, HYPE, PAXG, TSLAx, SPYx, or QQQx between Aleo and Ethereum, HyperEVM, or Solana, in either direction. |
| [privy_wallets.py](privy_wallets.py) | Send ETH or SOL to Aleo from an existing Privy server wallet that signs remotely. |
| [dynamic_wallets.py](dynamic_wallets.py) | Send ETH or SOL to Aleo from an existing Dynamic server wallet that signs remotely. |
| [bridge_usdcx_to_ethereum.py](bridge_usdcx_to_ethereum.py) | Redeem public Aleo USDCx for USDC on Ethereum. |
| [recover_from_journal.py](recover_from_journal.py) | Find a saved transfer, check progress, or submit its remaining step. |
| [recover_without_files.py](recover_without_files.py) | Restore monitoring of a confirmed Ethereum-to-Aleo WBTC dispatch from explorer details. |
| [shield_assets.py](shield_assets.py) | Convert an existing public Aleo balance to an encrypted private record. |
| [verulink_roundtrip.py](verulink_roundtrip.py) | Preview or recover public ALEO → BSC → Aleo with a checkpoint for each leg. |

## ALEO through BSC

Preview the Verulink round trip using public addresses:

```sh
python -m aleo_bridge.examples.verulink_roundtrip \
  --aleo-address "$ALEO_ADDRESS" --bsc-address "$BSC_ADDRESS" --amount 20
```

The preview loads no keys and writes no journey file. Both directions use
public balances. Execution requires `ALEO_PRIVATE_KEY`, `EVM_PRIVATE_KEY`,
`--execute`, and the operator's own
`BRIDGE_LIVE_MAINNET_EXECUTE=I_ACKNOWLEDGE_THIS_SUBMITS_MAINNET_TRANSACTIONS`
acknowledgement. The signers must match the two addresses. Keep ALEO for fees
and at least 0.001 BNB before starting; that BNB reserve is a budget, not a
gas estimate. Override `ALEO_RPC_URL` and `BSC_RPC_URL` for other mainnet providers.

Execution saves to `~/.aleo-bridge/verulink-roundtrip.json`, or `--state PATH`.
Run the same arguments to recover that journey. The second leg spends the
verified packet amount received on BSC. A lock prevents concurrent runners;
after a process crash, confirm that its owner has stopped before removing
the adjacent `.lock` file.

A wallet boundary is marked before submission. If its response is lost
without a transaction ID, the example stops for reconciliation; it never
starts another source transfer or claim on a retry. Retain the state file,
find the transaction hash in the wallet, and update that leg's checkpoint.
An approval-only BSC checkpoint resumes its burn only while the confirmed
approval is unspent. Screening
holds keep their checkpoint and are not reported as delivered.

From the checkout, public deployment checks need no accounts:

```sh
BRIDGE_VERULINK_READ_ONLY=1 python -m pytest -m live tests/live/test_verulink_readonly.py
```

Funded live coverage uses the existing opt-in gates with the
`aleo-verulink` and `evm-verulink` case names. No funded test runs by default.

## Review a transfer

A quote helps you decide whether the expected fees and amount received are
acceptable. Supply the actual sender and recipient so the SDK can check the
relevant allowance and balance. In particular, xReserve quotes require the
sender to hold enough USDC, even when no transaction will be submitted.

This command uses sample public addresses and requests only a WBTC quote:

```sh
python examples/quote_transfer.py \
  --sender 0x19E7E376E7C213B7E7e7e46cc70A5dD086DAff2A \
  --recipient aleo1rs6fdxg703s3em27uhxsehhfd8znaly22jt6upggrxc77q8d9yfq33pk28 \
  --amount 0.001
```

The `bridge_*.py` scripts also quote without submitting unless you pass
`--execute`. Use your own addresses for a transfer you intend to make.

## Submit and monitor

Sending from Ethereum requires the asset being bridged and ETH for fees in the
same account. Set `EVM_PRIVATE_KEY` through your existing secret-management
system. Public-to-private USDCx delivery needs no Aleo signer; the private
recipient example also needs `ALEO_PRIVATE_KEY` to claim, and its address must
match `--recipient`.

For example, after reviewing the WBTC quote, use your recipient address:

```sh
python examples/bridge_wbtc.py --recipient "$ALEO_RECIPIENT" --amount 0.001 --execute
```

To send SOL from Solana instead, set `SOLANA_PRIVATE_KEY`, then run:

```sh
python examples/bridge_sol.py --recipient "$ALEO_RECIPIENT" --amount 0.01 --execute
```

`ALEO_RECIPIENT` here is a shell variable containing a public address.
On execution, `bridge_wbtc.py` derives its sender from `EVM_PRIVATE_KEY`, while
`bridge_sol.py` derives its sender from `SOLANA_PRIVATE_KEY`. Each submits once,
prints its journal ID, and monitors for up to 120 seconds.
Use `--timeout 600` to monitor longer. A timeout does not mean the deposit failed:
recover the existing transfer instead of running the submission command again.

For USDC, choose `bridge_usdc_private_balance.py` for automatic private records,
or `bridge_usdc_private_recipient.py` to hide the Aleo address in the deposit.
Both default to 2 USDC. The Ethereum sender and deposited amount remain public.

The private recipient example derives the claim nonce from the recipient
account's view key and keeps it in `.private-mint-identities.json` beside the
journal; back that file up with the journal. To deposit under a nonce you
manage instead, set `BRIDGE_MINT_SECRET_NONCE` to a securely generated, nonzero
Aleo scalar (`str(aleo.mainnet.Scalar.random())`) retained in your secret store
**before** sending, and supply the same value when recovering or claiming; the
journal deliberately excludes it. The script claims automatically if the
deposit becomes ready during monitoring.

RPCs default to public Ethereum, Solana, and Provable endpoints. Override
`ETHEREUM_RPC_URL`, `SOLANA_RPC_URL`, or `ALEO_RPC_URL` when needed; all three must
serve mainnet for these examples. Keys are read only by actions that need them.

## Bridge out from Aleo

Return assets to Ethereum, HyperEVM, or Solana to use them in applications on those chains.
Each outbound tutorial spends a **public Aleo balance** and needs Aleo credits
for fees. Hyperlane carries WBTC, SOL, BAT, USDG, ZEC, jitoSOL, NVDAx, HYPE, PAXG, TSLAx, SPYx,
and QQQx; private balances must be
unshielded before using these examples. xReserve redeems USDCx for USDC and deducts a
withdrawal fee from the amount received. Its quoted fee is an estimate.

Review a quote with public addresses first. These sample addresses illustrate
the arguments; replace them with the intended sender and recipient:

```sh
python examples/bridge_wbtc_to_ethereum.py \
  --sender aleo1rs6fdxg703s3em27uhxsehhfd8znaly22jt6upggrxc77q8d9yfq33pk28 \
  --recipient 0x19E7E376E7C213B7E7e7e46cc70A5dD086DAff2A --amount 0.001

python examples/bridge_sol_to_solana.py \
  --sender "$ALEO_SENDER" --recipient "$SOLANA_RECIPIENT" --amount 0.01

python examples/bridge_usdcx_to_ethereum.py \
  --sender "$ALEO_SENDER" --recipient "$ETHEREUM_RECIPIENT" --amount 12
```

The shell variables above hold public addresses. To submit, set
`ALEO_PRIVATE_KEY` and add `--execute`; the signer supplies the Aleo sender.
No Ethereum or Solana private key is needed. The destination connection reads
the recipient's balance to monitor arrival. Avoid concurrent transfers to the
same recipient while monitoring: a balance increase alone cannot distinguish
this transfer from another payment.

Delegated proving is the default. Pass `proving="local"` to `bridge.execute`
in the tutorial to prove on the application's machine instead. After submission,
retain the journal and use `recover_from_journal.py --action wait` if monitoring
times out. A timeout is not a reason to burn or send the source assets again.

## Bridge BAT, USDG, ZEC, jitoSOL, NVDAx, HYPE, PAXG, TSLAx, SPYx, or QQQx

`bridge_arc22_hyperlane.py` covers the twenty-six directed routes for these
assets.
Pick one with `--route`; a quote needs only public addresses:

| Asset | Route ids |
| --- | --- |
| BAT | `hyperlane:ethereum/bat->aleo/bat`, `hyperlane:aleo/bat->ethereum/bat` |
| BAT | `hyperlane:solana/bat->aleo/bat`, `hyperlane:aleo/bat->solana/bat` |
| USDG | `hyperlane:ethereum/usdg->aleo/usdg`, `hyperlane:aleo/usdg->ethereum/usdg` |
| USDG | `hyperlane:solana/usdg->aleo/usdg`, `hyperlane:aleo/usdg->solana/usdg` |
| ZEC | `hyperlane:solana/zec->aleo/zec`, `hyperlane:aleo/zec->solana/zec` |
| jitoSOL | `hyperlane:solana/jitosol->aleo/jitosol`, `hyperlane:aleo/jitosol->solana/jitosol` |
| NVDAx | `hyperlane:solana/nvdax->aleo/nvdax`, `hyperlane:aleo/nvdax->solana/nvdax` |
| HYPE | `hyperlane:hyperevm/hype->aleo/hype`, `hyperlane:aleo/hype->hyperevm/hype` |
| PAXG | `hyperlane:ethereum/paxg->aleo/paxg`, `hyperlane:aleo/paxg->ethereum/paxg` |
| PAXG | `hyperlane:solana/paxg->aleo/paxg`, `hyperlane:aleo/paxg->solana/paxg` |
| TSLAx | `hyperlane:solana/tslax->aleo/tslax`, `hyperlane:aleo/tslax->solana/tslax` |
| SPYx | `hyperlane:solana/spyx->aleo/spyx`, `hyperlane:aleo/spyx->solana/spyx` |
| QQQx | `hyperlane:solana/qqqx->aleo/qqqx`, `hyperlane:aleo/qqqx->solana/qqqx` |

```sh
python examples/bridge_arc22_hyperlane.py \
  --route 'hyperlane:solana/zec->aleo/zec' \
  --sender "$SOLANA_SENDER" --recipient "$ALEO_RECIPIENT" --amount 0.0001
```

`0.0001` is representable on both ends of every route. BAT has 18 decimals on
Ethereum and Aleo but 8 on Solana, so amounts on a Solana route must fit 8
decimals. PAXG has 18 decimals on Ethereum and Aleo but 6 on Solana. jitoSOL has
9 decimals on both chains; NVDAx, TSLAx, SPYx, and QQQx have 8, and their amounts
are raw mint units, without the multiplier Solana wallets use for display. A
HyperEVM route reads `HYPEREVM_RPC_URL` and falls back to
`https://rpc.hyperliquid.xyz/evm`. On a
Solana source the quoted SOL fees exclude the token amount, which
leaves the sender's token account instead; the sender needs both.

To submit, set the source chain's key (`EVM_PRIVATE_KEY`, `SOLANA_PRIVATE_KEY`,
or `ALEO_PRIVATE_KEY`) and add `--execute`; the signer supplies the sender. An
Aleo source spends a public balance: unshield private records first. Delivery
lands as a public balance; `shield_assets.py` moves these assets into
private records afterwards. Delivery from Aleo to Ethereum, HyperEVM, or Solana is
confirmed by the recipient's balance rising, so keep the recipient idle while
monitoring.

## Bridge from a Privy or Dynamic server wallet

`privy_wallets.py` and `dynamic_wallets.py` send ETH or SOL to a public Aleo
balance from a server wallet the provider holds, so the backend never handles
a chain private key. The provider SDKs install with `aleo-bridge-sdk` (the
Dynamic SDK needs Python 3.11 or newer). Provision the wallets with the
provider's own tools; the examples never create wallets.

Each example reads its provider's credentials from the environment and picks
the wallet for `--chain` (`ethereum` by default, or `solana`):

- Privy: `PRIVY_APP_ID`, `PRIVY_APP_SECRET`, `PRIVY_EVM_WALLET_ID`,
  `PRIVY_EVM_ADDRESS`, `PRIVY_SOLANA_WALLET_ID`, `PRIVY_SOLANA_ADDRESS`, and
  optionally `PRIVY_AUTHORIZATION_PRIVATE_KEY` for wallets with an owner policy.
- Dynamic: `DYNAMIC_ENVIRONMENT_ID`, `DYNAMIC_API_TOKEN`, `DYNAMIC_EVM_ADDRESS`,
  `DYNAMIC_EVM_WALLET_PASSWORD`, `DYNAMIC_SOLANA_ADDRESS`,
  `DYNAMIC_SOLANA_WALLET_PASSWORD`, and optionally `DYNAMIC_EVM_WALLET_ID` and
  `DYNAMIC_SOLANA_WALLET_ID` to assert the wallet identity.

`ETHEREUM_RPC_URL` and `SOLANA_RPC_URL` override the public mainnet endpoints.
A run first resolves the wallet with the provider, then prints the quote:

```sh
python examples/privy_wallets.py --recipient "$ALEO_RECIPIENT" --amount 0.00001
python examples/dynamic_wallets.py --chain solana --recipient "$ALEO_RECIPIENT" --amount 0.0001
```

Add `--execute` to submit once. The provider signs the deposit remotely; the
example verifies the signature locally, broadcasts through the RPC, prints
the journal ID, and monitors delivery. The wallet needs the amount plus the
quoted fees: on Solana that includes interchain gas and account rent, which
exceed the amount for a small transfer. A timeout or an interruption is not a
reason to submit again; recover the journal entry instead.

## Find and recover a transfer

A journal lets you continue a transfer after closing the application. New
transfers have readable filenames, with a UTC date, daily counter, pair, and
amount:

```text
2026-09-25_001_ethereum-wbtc_to_aleo-wbtc_0.001.json
```

The name stays fixed while the receipt and transaction IDs inside the JSON
change. `checkpoint.id` is the filename without `.json`. Counter allocation is
locked across processes and does not reuse numbers when completed checkpoints
are removed. Keep the hidden `.journal-counter` and `.journal.lock` metadata
when moving the journal. Independent journals can have matching names.

List your journal locally to find the transfer:

```sh
python examples/recover_from_journal.py
```

For a runnable status check without keys, this repository contains a checkpoint
reconstructed from an actual Solana transaction:

```sh
python examples/recover_from_journal.py --journal examples/checkpoints \
  --id 2026-09-25_001_solana-sol_to_aleo-sol_676.2
```

Its date records creation of this example journal entry, not the original
transaction date. It belongs to a historical transfer, not your account.
Status reads leave the example file unchanged. Existing receipt-named
checkpoints also remain supported.

For your own transfer, pass its ID and use `--action wait` to monitor. If the
reported next step is `resume`, `--action resume` submits the unfinished source
step. If it is `complete`, `--action complete` claims private USDCx using
`ALEO_PRIVATE_KEY` (and the original `BRIDGE_MINT_SECRET_NONCE` if the deposit
was made with one). These actions use the existing transfer; neither calls
`execute` again.

If no files remain, get the confirmed WBTC bridge dispatch hash, original sender,
recipient, and amount from Ethereum history. Pass those values as
`--transaction`, `--sender`, `--recipient`, and `--amount` to
`recover_without_files.py`. It reconstructs recovery data in memory and reads
chain status without creating a journal. This example applies specifically to
confirmed Ethereum-to-Aleo Hyperlane WBTC transfers, not token approvals or
private USDCx deposits. A lost private claim nonce cannot be reconstructed from
public history.

## Shield assets already on Aleo

Shielding moves a public Aleo balance into a private record. Hyperlane delivers
public balances, so shielding is a separate step after delivery. xReserve can
deliver private USDCx directly, avoiding that extra conversion.

Preview shielding 0.01 SOL already held on Aleo:

```sh
python examples/shield_assets.py --asset aleo/sol --amount 0.01
```

Set `ALEO_PRIVATE_KEY` and add `--execute` to submit using delegated proving.
Keep enough Aleo credits for the fee. The script prints the Aleo transaction ID;
check confirmation before spending the resulting record. This conversion is
not a bridge transfer and does not create a bridge checkpoint. If the RPC
response is lost, inspect account history before repeating it.

## Understand the result

Exit code `0` means the requested read or transfer finished. `2` means work is
pending or another action is needed; `1` reports an error, and `130` an
interruption. A returned `resume` or `complete` action is not automatically
repeated. RPC failures may occur after broadcast, so no example retries a
submission after an exception.

The scripts suppress raw transport exceptions because they can contain RPC
credentials or request bodies. They report the error class and recovery advice.
Each script presents the transfer as a tutorial, with inline comments explaining
what happens to the funds and when another action is needed. Client setup, quotes,
submission, progress, and error handling remain explicit in each script. Only
command-line argument definitions are shared in [_arguments.py](_arguments.py).
# Arc journeys

The following commands preview by default. Each EVM chain involved uses a public
provider (`rpc.mainnet.arc.io`, `ethereum-rpc.publicnode.com`,
`base-rpc.publicnode.com`, `arbitrum-one-rpc.publicnode.com`) unless its variable
names another (`ARC_RPC_URL`, `ETHEREUM_RPC_URL`, `BASE_RPC_URL`, `ARBITRUM_RPC_URL`).
`--execute` loads `EVM_PRIVATE_KEY`; an Aleo-origin public burn also needs
`ALEO_PRIVATE_KEY`. Keep Aleo credits and native EVM gas funded.

```sh
python -m aleo_bridge.examples.bridge_arc_to_aleo --sender 0xYOUR_ADDRESS --recipient aleo1YOUR_ADDRESS --amount 5
python -m aleo_bridge.examples.bridge_ethereum_arc_aleo --sender 0xYOUR_ADDRESS --recipient aleo1YOUR_ADDRESS --amount 5
python -m aleo_bridge.examples.l2_arc_aleo_roundtrip --l2 base --step 1 --sender 0xYOUR_ADDRESS --recipient aleo1YOUR_ADDRESS --amount 5
```

The four-step example runs one explicit leg per invocation: L2 → Arc, Arc → Aleo,
Aleo → Arc, and Arc → L2. Use `--l2 arbitrum` for Arbitrum. Each later step reads
the previous completed leg's net receipt budget; it never spends a pre-existing
balance as return principal. Use your own Aleo recipient when you intend to return
the public USDCx. The xReserve withdrawal's balance observation is labeled as such.

All examples save each leg under `--journal` (default `~/.aleo-bridge/arc-journey`).
Rerun with the same arguments to recover, never a new journal to retry uncertain
submissions. Keep the state files. Run one process per journey. If submission
started but no checkpoint was saved, the example refuses another transfer and
requires inspection of source history. A provider handoff, pending attestation,
or timeout does not advance to the next leg.

`--arc-gas-reserve 0.10` leaves that much received USDC on Arc before spending
the remainder. This is a configurable budget, not a guarantee of future gas cost.
`--manual-mint` explicitly authorizes CCTP fallback if forwarding stalls; it needs
a funded destination signer.

Read-only integration checks require `BRIDGE_LIVE_READS=1` and the relevant RPC
variables. Funded checks additionally require the existing `BRIDGE_LIVE_FUNDS=1`,
an external `BRIDGE_LIVE_STATE_DIR`, and `BRIDGE_LIVE_MAINNET_ACK` acknowledgment.
Choose `evm-cctp`, `evm-xreserve`, or `aleo-xreserve` in
`BRIDGE_LIVE_MAINNET_CASES` for individual routes; choose `cctp-roundtrip` or
`arc-journey` for received-only roundtrips or four-leg public journeys. The
`aleo-arc` case burns a two-USDCx private record with a 0.10-USDC fee budget and
requires `BRIDGE_LIVE_ARC_RECIPIENT`; its Arc connection has no signer and it
verifies the exact destination transfer receipt and balance delta.
Without the explicit `BRIDGE_LIVE_MAINNET_EXECUTE` acknowledgment they only quote.
The tests never set any gate variables themselves.
