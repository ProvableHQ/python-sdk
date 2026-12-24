"""HYPE, PAXG, TSLAx, SPYx and QQQx warp routes, checked against recorded mainnet state.

_source: ProvableHQ/veil packages/bridge/test/registry/setB.test.ts, test/actions/{evmHyperlane,
registryCompatibility}.test.ts and test/fixtures/{hype,paxg,tslax,spyx,qqqx}-mainnet.json,
set-b-owner-metadata-2026-12-11.json @ a5a7f141a7086ef3748edd2e420c0633e54c546b (PR #240).
The fixtures are byte-identical copies: each route pins its file's SHA-256, so they carry no
``_source`` key of their own. Offsets follow the Borsh layout of hyperlane-monorepo 45c0988.
"""
import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from eth_account import Account
from web3 import Web3

from aleo_bridge import Bridge, _sealevel as sl
from aleo_bridge._base58 import b58encode
from aleo_bridge._registry_compatibility import (KNOWN_ROUTE_HASHES, PRE_SET_B_ROUTE_HASHES, PRE_SET_B_VERSION,
                                                 is_registry_version_compatible)
from aleo_bridge.encoding import aleo_address_to_bytes32
from aleo_bridge.errors import AmbiguousRouteError, InvalidAmountError
from aleo_bridge.eth import Ethereum
from aleo_bridge.freezelist import EMPTY_MERKLE_PROOF_PAIR, EMPTY_TREE_ROOT
from aleo_bridge.lifecycle import prepare
from aleo_bridge.registry import DEFAULT_REGISTRY as REG, Privacy, Registry
from aleo_bridge.types import Status
from tests.conftest import SIGNER, FakeAleo, default_mappings
from tests.fakes.fake_web3 import ZERO_ADDRESS, dispatch_id_log, fake_web3, make_bridge

FIXTURES = Path(__file__).parent / "fixtures"
OWNER_FIXTURE = FIXTURES / "set-b-owner-metadata-2026-12-11.json"
OWNER_METADATA = json.loads(OWNER_FIXTURE.read_text())
ALEO_DOMAIN, SOLANA_DOMAIN = 1634493807, 1399811149
SENDER = "D4jZ2sNktKgTrhWVMnjZb5BXP7MMh9N3y5ZLwkyKfozb"
EVM1 = "0x0000000000000000000000000000000000000001"
KEY = "0x" + "11" * 32
LEGS = {"hype": ["hyperevm"], "paxg": ["ethereum", "solana"], "tslax": ["solana"], "spyx": ["solana"], "qqqx": ["solana"]}
SYMBOLS = {"hype": "HYPE", "paxg": "PAXG", "tslax": "TSLAx", "spyx": "SPYx", "qqqx": "QQQx"}
ALEO_DECIMALS = {"hype": 18, "paxg": 18, "tslax": 8, "spyx": 8, "qqqx": 8}
SOLANA_KEYS = ["paxg", "tslax", "spyx", "qqqx"]
PAIRS = [(key, chain) for key, chains in LEGS.items() for chain in chains]
NEW_ROUTES = [route for key, chain in PAIRS
              for route in (f"hyperlane:{chain}/{key}->aleo/{key}", f"hyperlane:aleo/{key}->{chain}/{key}")]


def _snapshot(key: str) -> dict:
    return json.loads((FIXTURES / f"{key}-mainnet.json").read_text())


def _data(key: str, address: str) -> bytes:
    return base64.b64decode(_snapshot(key)["solana"]["accounts"][address]["data"][0])


def _pubkey(data: bytes, offset: int) -> str:
    return b58encode(data[offset:offset + 32])


def _u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def _u64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 8], "little")


def _compact(text: str) -> str:
    return "".join(text.split())


# ── registry shape ──

@pytest.mark.parametrize("key", LEGS)
def test_each_asset_lists_both_directions_of_every_leg_with_arc22_privacy(key):
    assert [r.id for r in REG.routes(symbol=key)] == [route for route in NEW_ROUTES if f"/{key}->" in route]
    aleo = REG.asset(f"aleo/{key}")
    assert (aleo.symbol, aleo.decimals, aleo.privacy) == (SYMBOLS[key], ALEO_DECIMALS[key], Privacy("arc22", f"shield_arc22_{key}.aleo"))
    assert (aleo.locator.value, aleo.locator.token_id) == (f"hyp_warp_token_{key}_v2.aleo", _snapshot(key)["aleo"]["programAddress"])
    snapshot_hash = hashlib.sha256((FIXTURES / f"{key}-mainnet.json").read_bytes()).hexdigest()
    for route in REG.routes(symbol=key):
        assert route.active and route.metadata["deploymentSnapshotSha256"] == snapshot_hash


def test_hyperevm_has_its_hyperlane_domain_and_hype_is_its_native_asset():
    assert REG.chain("hyperevm").protocol_domains == {"hyperlane": 999}
    hype = REG.asset("hyperevm/hype")
    assert (hype.kind, hype.decimals, hype.locator.kind) == ("native", 18, "native")


# ── Aleo withdrawals ──

@pytest.mark.parametrize("key,chain", PAIRS)
def test_withdrawal_inputs_match_the_published_owner_and_the_recorded_remote_router(bridge, key, chain):
    route = REG.route(f"hyperlane:aleo/{key}->{chain}/{key}")
    aleo, meta = _snapshot(key)["aleo"], route.metadata
    plan = prepare(REG, source_chain="aleo", source_asset=key, destination_chain=chain, destination_asset=key,
                   amount="0.000001", recipient=SENDER if chain == "solana" else EVM1)
    inputs = bridge.hyperlane.build_transfer_remote_inputs(
        route, recipient=plan.recipient, amount_atomic=plan.amount_atomic, gas_payment_microcredits=1,
        decimals=(meta["aleoLocalDecimals"], meta["aleoRemoteDecimals"]))
    assert meta["aleoRouterProgram"] == f"hyp_warp_token_{key}_v2.aleo" and meta["aleoPlaceholderConfiguration"] is False
    assert _compact(inputs[0]) == _compact(OWNER_METADATA[key]["appMetadata"]) == _compact(aleo["configuredAppMetadata"])
    assert meta["aleoTokenOwner"] == aleo["adminProgramAddress"]          # the admin program, not the earlier owner
    assert meta["aleoTokenOwnerSource"] == OWNER_METADATA[key]["ownerSource"]
    assert meta["aleoAppMetadataReviewedAt"] == OWNER_METADATA["reviewedAt"]
    assert meta["aleoOwnerMetadataSnapshotSha256"] == hashlib.sha256(OWNER_FIXTURE.read_bytes()).hexdigest()
    assert _compact(inputs[2]) == _compact(aleo["remoteRouters"][f"{meta['aleoDestinationDomain']}u32"])
    assert inputs[3] == f"{REG.chain(chain).protocol_domains['hyperlane']}u32"
    assert inputs[5] == f"{10 ** (ALEO_DECIMALS[key] - 6)}u128"
    assert (meta["aleoProgramSha256"], meta["aleoTokenProgramSha256"], meta["aleoTokenProgramEdition"]) == \
        (aleo["programSha256"], aleo["tokenProgramSha256"], aleo["tokenProgramEdition"])


def test_only_paxg_needs_the_route_to_name_its_withdrawal(bridge):
    with pytest.raises(AmbiguousRouteError, match="pass the route"):
        bridge.hyperlane.outbound_route("aleo/paxg")
    for key in ("hype", "tslax", "spyx", "qqqx"):
        assert bridge.hyperlane.outbound_route(f"aleo/{key}").id == f"hyperlane:aleo/{key}->{LEGS[key][0]}/{key}"


def test_solana_paxg_amounts_must_fit_six_decimals_and_ethereum_keeps_eighteen():
    for source, destination, recipient in (("solana", "aleo", SIGNER), ("aleo", "solana", SENDER)):
        with pytest.raises(InvalidAmountError):
            prepare(REG, source_chain=source, source_asset="paxg", destination_chain=destination,
                    destination_asset="paxg", amount="0.0000001", recipient=recipient)
        plan = prepare(REG, source_chain=source, source_asset="paxg", destination_chain=destination,
                       destination_asset="paxg", amount="0.000001", recipient=recipient)
        assert plan.amount_atomic == (1 if source == "solana" else 10 ** 12)
    assert prepare(REG, source_chain="ethereum", source_asset="paxg", destination_chain="aleo", destination_asset="paxg",
                   amount="0.000000000000000001", recipient=SIGNER).amount_atomic == 1


# ── Solana collateral ──

@pytest.mark.parametrize("key", SOLANA_KEYS)
def test_solana_route_matches_the_recorded_token_mint_and_escrow(key):
    inbound = REG.route(f"hyperlane:solana/{key}->aleo/{key}")
    solana = _snapshot(key)["solana"]
    addresses, accounts = solana["addresses"], solana["accounts"]
    metadata = sl.solana_route_metadata(inbound)
    token, plugin = _data(key, metadata.token_pda), solana["pluginOffset"]     # Borsh maps vary: PAXG also enrolls Ethereum
    assert metadata.router_type == "spl-collateral" and accounts[addresses["warpProgramAddress"]]["executable"] is True
    assert accounts[addresses["tokenPda"]]["owner"] == metadata.warp_program_address
    assert metadata.mailbox_program_address == _pubkey(token, 2)
    assert (token[67], token[68]) == (REG.asset(f"solana/{key}").decimals, ALEO_DECIMALS[key])
    assert metadata.spl_token_program_address == _pubkey(token, plugin) == "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
    assert metadata.collateral_mint_address == _pubkey(token, plugin + 32) == REG.asset(f"solana/{key}").locator.value
    assert metadata.escrow_pda == _pubkey(token, plugin + 64)
    mint, escrow = _data(key, metadata.collateral_mint_address), _data(key, metadata.escrow_pda)
    assert accounts[addresses["collateralMintAddress"]]["owner"] == metadata.spl_token_program_address
    assert accounts[addresses["escrowPda"]]["owner"] == metadata.spl_token_program_address
    assert (mint[44], mint[45]) == (REG.asset(f"solana/{key}").decimals, 1)          # decimals, initialized
    assert _pubkey(escrow, 0) == metadata.collateral_mint_address and _pubkey(escrow, 32) == metadata.escrow_pda
    assert escrow[108] == 1                                                         # initialized and unfrozen
    metas = sl.account_metas(metadata, SENDER, "11111111111111111111111111111111")
    assert [m.address for m in metas[-4:]] == [
        metadata.spl_token_program_address, metadata.collateral_mint_address,
        sl.derive_associated_token_address(SENDER, metadata.collateral_mint_address, metadata.spl_token_program_address),
        metadata.escrow_pda]
    assert (inbound.metadata["solanaSlot"], inbound.metadata["solanaGasSlot"]) == (solana["slot"], solana["gasSlot"])


@pytest.mark.parametrize("key", SOLANA_KEYS)
def test_solana_enrollments_gas_and_default_ism_match_the_account_bytes(key):
    inbound, outbound = REG.route(f"hyperlane:solana/{key}->aleo/{key}"), REG.route(f"hyperlane:aleo/{key}->solana/{key}")
    snapshot = _snapshot(key)
    addresses, token = snapshot["solana"]["addresses"], _data(key, inbound.metadata["tokenPda"])
    offset, gas = 173, {}
    for _ in range(_u32(token, 169)):
        gas[_u32(token, offset)] = _u64(token, offset + 4)
        offset += 12
    warp_address = snapshot["aleo"]["programAddress"]
    assert sl.decode_hyperlane_token_remote_routers(token)[ALEO_DOMAIN] == aleo_address_to_bytes32(warp_address)
    remote = snapshot["aleo"]["remoteRouters"][f"{SOLANA_DOMAIN}u32"]
    remote_bytes = bytes(int(part[:-2]) for part in remote.replace("[", " ").replace("]", " ").replace(",", " ").split()
                         if part.endswith("u8"))
    assert b58encode(remote_bytes) == addresses["warpProgramAddress"] == outbound.metadata["aleoRemoteRouterSolanaAddress"]
    assert token[102] == 0                                  # no route-specific ISM: the Mailbox default applies
    assert _pubkey(_data(key, addresses["mailboxInboxPda"]), 6) == addresses["mailboxDefaultIsm"]
    assert snapshot["solana"]["accounts"][addresses["mailboxDefaultIsm"]]["executable"] is True
    assert _pubkey(token, 104) == addresses["igpProgramAddress"] and token[136] == 1     # an OverheadIgp wraps the IGP
    assert _pubkey(token, 137) == addresses["igpOverheadAccount"]
    overhead = _data(key, addresses["igpOverheadAccount"])
    assert _pubkey(overhead, 75) == addresses["igpAccount"]
    overheads = {_u32(overhead, 111 + i * 12): _u64(overhead, 115 + i * 12) for i in range(_u32(overhead, 107))}
    assert overheads[ALEO_DOMAIN] == 400_000
    assert inbound.metadata["destinationGasAmount"] == str(gas[ALEO_DOMAIN] + 400_000) == "460000"
    assert outbound.metadata["aleoRemoteRouterGas"] == "300000"


@pytest.mark.parametrize("key", SOLANA_KEYS)
def test_token_2022_mint_has_no_active_transfer_hook_pause_or_fee(key):
    mint = _data(key, REG.route(f"hyperlane:solana/{key}->aleo/{key}").metadata["collateralMintAddress"])
    extensions, offset = {}, 166                            # Token-2022 TLVs follow the padded base layout and type byte
    while offset + 4 <= len(mint):
        kind, length = int.from_bytes(mint[offset:offset + 2], "little"), int.from_bytes(mint[offset + 2:offset + 4], "little")
        if kind == 0 and length == 0:
            break
        extensions[kind] = mint[offset + 4:offset + 4 + length]
        offset += 4 + length
    assert extensions[14][32:] == bytes(32)                 # TransferHook program unset
    if key == "paxg":                                       # TransferFeeConfig present, both schedules at zero basis points
        assert int.from_bytes(extensions[1][88:90], "little") == 0 and int.from_bytes(extensions[1][106:108], "little") == 0
    else:
        assert 1 not in extensions                          # no TransferFeeConfig
        assert extensions[6] == b"\x01"                     # DefaultAccountState: initialized, not frozen
        assert extensions[26][32] == 0                      # PausableConfig: not paused
        assert 25 in extensions                             # scaled UI amounts leave raw mint units unchanged


@pytest.mark.parametrize("key", SOLANA_KEYS)
def test_solana_quote_keeps_the_token_amount_out_of_the_sol_total(key):
    from tests.test_sol_quote import module
    mod, _ = module()
    quote = mod.quote_transfer_remote(SIGNER, amount="0.0001", sender=SENDER, asset=key)
    assert quote.plan.route_id == f"hyperlane:solana/{key}->aleo/{key}"
    assert quote.plan.amount_atomic == 10 ** (REG.asset(f"solana/{key}").decimals - 4)
    assert quote.total_lamports == quote.igp_lamports + quote.network_fee_lamports + quote.rent_lamports
    assert all(fee.asset_id == "solana/sol" for fee in quote.fees) and quote.amount_out == "0.0001"


@pytest.mark.parametrize("key", SOLANA_KEYS)
def test_an_uncreated_recipient_token_account_reads_as_zero(key):
    from aleo_bridge.lifecycle import _read_destination_balance, resolve_route
    from tests.fakes.fake_bridge import FakeBridge
    b = FakeBridge(solana=True)
    plan = prepare(b.registry, source_chain="aleo", source_asset=key, destination_chain="solana", destination_asset=key,
                   amount="0.0001", recipient=SENDER)
    assert _read_destination_balance(b, plan, resolve_route(b.registry, plan)) == 0
    assert b.calls[-1] == ("sol.balance", f"solana/{key}", SENDER)


# ── EVM legs ──

@pytest.mark.parametrize("key", ["hype", "paxg"])
def test_evm_router_matches_the_recorded_reciprocal_enrollment(key):
    snapshot = _snapshot(key)
    evm = snapshot["evm"]
    meta = REG.route(f"hyperlane:{evm['chain']}/{key}->aleo/{key}").metadata
    assert meta["sourceChainId"] == evm["chainId"] == REG.chain(evm["chain"]).protocol_domains["hyperlane"]
    assert (meta["routerAddress"].lower(), meta["mailboxAddress"], meta["interchainSecurityModule"]) == \
        (evm["routerAddress"], evm["mailboxAddress"], evm["interchainSecurityModule"])
    assert evm["remoteRouter"] == "0x" + aleo_address_to_bytes32(snapshot["aleo"]["programAddress"]).hex()
    assert meta["routerType"] == ("native" if key == "hype" else "collateral")
    assert REG.asset(f"{evm['chain']}/{key}").decimals == evm["decimals"]
    assert meta.get("tokenAddress") == evm.get("tokenAddress")
    outbound = REG.route(f"hyperlane:aleo/{key}->{evm['chain']}/{key}")
    assert outbound.metadata["aleoRemoteRouterEvmAddress"] == meta["routerAddress"]
    assert outbound.metadata["aleoRemoteRouterGas"] == ("44000" if key == "hype" else "68000")


@pytest.mark.parametrize("key,chain,chain_id", [("hype", "hyperevm", 999), ("paxg", "ethereum", 1)])
def test_quote_and_execute_dispatch_through_the_configured_evm_chain(key, chain, chain_id):
    meta = REG.route(f"hyperlane:{chain}/{key}->aleo/{key}").metadata
    router, token = meta["routerAddress"], meta.get("tokenAddress")
    quotes = [(ZERO_ADDRESS, 50_000), (token, 100)] if token else [(ZERO_ADDRESS, 50_100)]
    w3 = fake_web3(chain_id=chain_id, quotes={router: quotes})
    w3.provider.receipt_logs = lambda tx: (
        [dispatch_id_log(meta["mailboxAddress"], bytes.fromhex("ab" * 32), tx_hash=tx["hash"])]
        if tx["to"] == Web3.to_checksum_address(router) else [])
    bridge = make_bridge(evm={chain: Ethereum(w3=w3, private_key=KEY)})
    quote = bridge.quote(source_chain=chain, source_asset=key, destination_chain="aleo", amount_atomic=100,
                         recipient=SIGNER, sender=Account.from_key(KEY).address)
    assert quote.kind == "evm-hyperlane" and quote.plan.route_id == f"hyperlane:{chain}/{key}->aleo/{key}"
    assert (quote.native_value_atomic, quote.native_fee_atomic) == ((50_000, 50_000) if token else (50_100, 50_000))
    native = "hyperevm/hype" if chain == "hyperevm" else "ethereum/eth"
    assert [(fee.chain_id, fee.asset_id) for fee in quote.fees] == [(chain, native)]
    progress = bridge.execute(quote.plan, poll_seconds=0.001)
    sent = w3.provider.sent
    assert len(sent) == (2 if token else 1)                       # ERC-20 collateral approves first; native HYPE does not
    assert sent[-1]["to"] == Web3.to_checksum_address(router) and sent[-1]["value"] == quote.native_value_atomic
    assert progress.receipt.status == Status.DELIVERY_PENDING and progress.next == "wait"


def test_hyperevm_rpc_url_configures_a_read_only_connection(monkeypatch):
    from aleo_bridge import _evm_connections
    for variable in ("EVM_PRIVATE_KEY", "BRIDGE_EVM_PRIVATE_KEY", "ARC_RPC_URL", "BASE_RPC_URL", "ARBITRUM_RPC_URL", "BSC_RPC_URL"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HYPEREVM_RPC_URL", "http://127.0.0.1:1")
    connections = _evm_connections.from_env()
    assert set(connections) == {"hyperevm"} and connections["hyperevm"].can_sign is False
    assert REG.public_read_rpc_urls("hyperevm") == ("https://rpc.hyperliquid.xyz/evm",)


# ── pauses and privacy ──

@pytest.mark.parametrize("route_id", NEW_ROUTES)
def test_a_paused_arc22_token_stops_an_active_route(route_id):
    """Registry availability says the deployment is complete; the on-chain pause switches still gate it."""
    key = route_id.split("/")[1].split("->")[0]
    side = "source" if route_id.startswith("hyperlane:aleo/") else "destination"
    token = f"shield_arc22_{key}.aleo"

    def status(token_paused: bool):
        mappings = default_mappings()
        mappings[token] = {"pause__": {"false": "true"} if token_paused else {}}
        return Bridge(FakeAleo(mappings=mappings)).pause_status(route_id, sides=(side,))

    assert not status(False).paused and not status(False).unknown
    paused = status(True)
    assert paused.paused and {(s.locator, s.switch): s.state for s in paused.switches}[(token, "pause__[false]")] == "paused"
    assert REG.route(route_id).active


@pytest.mark.parametrize("key", LEGS)
def test_privacy_conversions_use_the_arc22_token_and_the_shared_freezelist(bridge, key):
    program, amount = f"shield_arc22_{key}.aleo", "0." + "0" * (ALEO_DECIMALS[key] - 1) + "1"
    record = f"{{ owner: {SIGNER}.private, amount: 5u128.private, _nonce: 9group.public }}"
    bridge.aleo.imports[program] = ["shield_arc22_freezelist.aleo", "shield_arc22_multisig_core.aleo"]   # as deployed
    bridge.aleo.mappings.setdefault("shield_arc22_freezelist.aleo", {})["freeze_list_root"] = {"1u8": f"{EMPTY_TREE_ROOT}field"}
    shield = bridge.privacy.shield(f"aleo/{key}", amount=amount)
    assert (shield.program_id, shield.function_name, shield.inputs) == (program, "transfer_public_to_private", [SIGNER, "1u128"])
    assert bridge.freezelist.freeze_list_program(program) == "shield_arc22_freezelist.aleo"
    unshield = bridge.privacy.unshield(f"aleo/{key}", amount=amount, record=record)
    assert (unshield.program_id, unshield.function_name) == (program, "transfer_private_to_public")
    assert unshield.inputs == [SIGNER, "1u128", record, EMPTY_MERKLE_PROOF_PAIR]


# ── saved plans and checkpoints ──

MIGRATED_USDT = {"hyperlane:ethereum/usdt->aleo/usdt", "hyperlane:aleo/usdt->ethereum/usdt"}


@pytest.mark.parametrize("route_id", sorted(PRE_SET_B_ROUTE_HASHES))
def test_december_7_checkpoints_keep_their_unchanged_routes(route_id):
    assert is_registry_version_compatible(REG, PRE_SET_B_VERSION, route_id) is (route_id not in MIGRATED_USDT)


def test_december_7_snapshot_covers_exactly_the_routes_that_preceded_this_registry():
    assert KNOWN_ROUTE_HASHES[PRE_SET_B_VERSION] is PRE_SET_B_ROUTE_HASHES
    assert set(PRE_SET_B_ROUTE_HASHES) == {r.id for r in REG.routes(include_unavailable=True)} - set(NEW_ROUTES)


@pytest.mark.parametrize("route_id", NEW_ROUTES)
@pytest.mark.parametrize("version", [PRE_SET_B_VERSION, "2026-12-09.hyperlane-set-b.1",
                                     "2026-12-10.hyperlane-set-b-onchain-owners.1"])
def test_a_new_route_cannot_use_an_earlier_registry_label(route_id, version):
    """The two later labels are veil-only snapshots that still named the pre-migration owner."""
    assert not is_registry_version_compatible(REG, version, route_id)


@pytest.mark.parametrize("version", sorted(KNOWN_ROUTE_HASHES))
def test_hyperevm_aleo_routes_keep_their_fingerprints_after_the_domain_was_added(version):
    for route_id in ("hyperlane:aleo/aleo->hyperevm/aleo", "hyperlane:hyperevm/aleo->aleo/aleo"):
        assert is_registry_version_compatible(REG, version, route_id)


def test_the_december_7_label_cannot_hide_a_changed_owner():
    route_id = "hyperlane:aleo/nvdax->solana/nvdax"
    changed = Registry(REG.version, REG.chains(), REG.assets(), [
        replace(r, metadata={**r.metadata, "aleoTokenOwner": SIGNER}) if r.id == route_id else r
        for r in REG.routes(include_unavailable=True)])
    assert not is_registry_version_compatible(changed, PRE_SET_B_VERSION, route_id)
