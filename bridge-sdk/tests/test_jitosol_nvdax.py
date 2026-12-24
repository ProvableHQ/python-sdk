"""jitoSOL and NVDAx between Solana and Aleo, checked against recorded mainnet accounts.

_source: ProvableHQ/veil packages/bridge/test/registry/{jitosol,nvdax}.test.ts and
test/fixtures/{jitosol,nvdax}-mainnet.json @ de7892293b5d125e9342085def3571a9d59bc6c1 (PR #231).
The fixtures are byte-identical copies: each route pins its file's SHA-256, so they carry no
``_source`` key of their own. Offsets follow the Borsh layout of hyperlane-monorepo 45c0988.
"""
import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from aleo_bridge import _sealevel as sl
from aleo_bridge._base58 import b58encode
from aleo_bridge._registry_compatibility import (
    PRE_JITOSOL_NVDAX_ROUTE_HASHES, PRE_OWNER_METADATA_ROUTE_HASHES,
    PRE_OWNER_METADATA_VERSION, is_registry_version_compatible,
)
from aleo_bridge.encoding import aleo_address_to_bytes32
from aleo_bridge.errors import InvalidAmountError, RegistryVersionMismatchError
from aleo_bridge.freezelist import EMPTY_MERKLE_PROOF_PAIR, EMPTY_TREE_ROOT
from aleo_bridge.lifecycle import prepare, recover, resolve_route
from aleo_bridge.registry import DEFAULT_REGISTRY as REG, Privacy, Registry
from aleo_bridge.sol import Solana
from tests.conftest import SIGNER
from tests.fakes.fake_bridge import FakeBridge
from tests.fakes.fake_solana import FakeSolanaClient
from tests.test_pause_status import make_bridge

FIXTURES = Path(__file__).parent / "fixtures"
APP_METADATA = json.loads((FIXTURES / "warp-route-app-metadata.json").read_text())
ALEO_DOMAIN, SOLANA_DOMAIN = 1634493807, 1399811149
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
NOVEMBER = "2026-11-04.verulink-bsc.1"
SOL_SYSTEM = "11111111111111111111111111111111"
SENDER = "D4jZ2sNktKgTrhWVMnjZb5BXP7MMh9N3y5ZLwkyKfozb"
ASSETS = [("jitosol", "jitoSOL", 9, TOKEN_PROGRAM), ("nvdax", "NVDAx", 8, TOKEN_2022_PROGRAM)]
NEW_ROUTES = [f"hyperlane:{a}/{key}->{b}/{key}" for key, *_ in ASSETS for a, b in (("solana", "aleo"), ("aleo", "solana"))]


def _snapshot(key: str) -> dict:
    return json.loads((FIXTURES / f"{key}-mainnet.json").read_text())


def _account(key: str, address: str) -> dict:
    solana = _snapshot(key)["solana"]
    for named in ("overheadIgp", "warpProgram"):          # the jitoSOL snapshot keeps these two beside ``accounts``
        if solana.get(named, {}).get("address") == address:
            return solana[named]
    return solana["accounts"][address]


def _data(key: str, address: str) -> bytes:
    return base64.b64decode(_account(key, address)["data"][0])


def _pubkey(data: bytes, offset: int) -> str:
    return b58encode(data[offset:offset + 32])


def _u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 4], "little")


def _u64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 8], "little")


def _routes(key: str):
    return REG.route(f"hyperlane:solana/{key}->aleo/{key}"), REG.route(f"hyperlane:aleo/{key}->solana/{key}")


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_both_directions_are_active_with_matching_decimals(key, symbol, decimals, token_program):
    inbound, outbound = _routes(key)
    assert [r.id for r in REG.routes(symbol=key.upper())] == [inbound.id, outbound.id]
    assert [(a.id, a.symbol, a.decimals) for a in REG.assets(symbol=key)] == \
        [(f"aleo/{key}", symbol, decimals), (f"solana/{key}", symbol, decimals)]
    assert inbound.active and outbound.active
    assert REG.asset(f"aleo/{key}").privacy == Privacy("arc22", f"shield_arc22_{key}.aleo")
    assert REG.asset(f"aleo/{key}").locator.value == f"hyp_warp_token_{key}_v2.aleo"
    with pytest.raises(InvalidAmountError):                # one digit finer than the mint allows
        prepare(REG, source_chain="solana", source_asset=key, destination_chain="aleo", destination_asset=key,
                amount="0." + "0" * decimals + "1", recipient=SIGNER)


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_solana_route_matches_the_recorded_token_mint_and_escrow(key, symbol, decimals, token_program):
    inbound, _ = _routes(key)
    metadata = sl.solana_route_metadata(inbound)
    token = _data(key, metadata.token_pda)
    assert metadata.router_type == "spl-collateral" and metadata.spl_token_program_address == token_program
    assert _account(key, metadata.token_pda)["owner"] == metadata.warp_program_address
    assert _account(key, metadata.warp_program_address)["executable"] is True
    assert metadata.mailbox_program_address == _pubkey(token, 2)
    assert (token[67], token[68]) == (decimals, decimals)
    assert token[102] == 0                                  # no route-specific ISM: the Mailbox default applies
    assert metadata.spl_token_program_address == _pubkey(token, 225)
    assert metadata.collateral_mint_address == _pubkey(token, 257) == REG.asset(f"solana/{key}").locator.value
    assert metadata.escrow_pda == _pubkey(token, 289)
    assert sl.find_program_address([b"hyperlane_token", b"-", b"escrow"], metadata.warp_program_address)[0] == metadata.escrow_pda
    mint, escrow = _data(key, metadata.collateral_mint_address), _data(key, metadata.escrow_pda)
    assert _account(key, metadata.collateral_mint_address)["owner"] == token_program
    assert _account(key, metadata.escrow_pda)["owner"] == token_program
    assert (mint[44], mint[45]) == (decimals, 1)             # decimals, initialized
    assert _pubkey(escrow, 0) == metadata.collateral_mint_address and _pubkey(escrow, 32) == metadata.escrow_pda
    # the SPL instruction ends with the token program, mint, sender's token account and escrow
    metas = sl.account_metas(metadata, SENDER, SOL_SYSTEM)
    assert [m.address for m in metas[-4:]] == [
        token_program, metadata.collateral_mint_address,
        sl.derive_associated_token_address(SENDER, metadata.collateral_mint_address, token_program), metadata.escrow_pda]


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_routers_are_enrolled_reciprocally_and_the_aleo_inputs_match_chain_state(bridge, key, symbol, decimals, token_program):
    inbound, outbound = _routes(key)
    aleo = _snapshot(key)["aleo"]
    token = _data(key, inbound.metadata["tokenPda"])
    warp_address = REG.asset(f"aleo/{key}").locator.token_id
    # the SDK's own pause-gate decoder reads the Aleo router out of the recorded Solana account
    assert sl.decode_hyperlane_token_remote_routers(token)[ALEO_DOMAIN] == aleo_address_to_bytes32(warp_address)
    assert _u32(token, 189) == ALEO_DOMAIN and token[193:225] == aleo_address_to_bytes32(warp_address)
    remote = bytes(int(part[:-2]) for part in aleo["remoteRouter"].replace(",", " ").split() if part.endswith("u8"))
    assert b58encode(remote) == inbound.metadata["warpProgramAddress"] == outbound.metadata["aleoRemoteRouterSolanaAddress"]
    assert outbound.metadata.get("aleoPlaceholderConfiguration") is False
    inputs = bridge.hyperlane.build_transfer_remote_inputs(
        outbound, recipient=SOL_SYSTEM, amount_atomic=1, gas_payment_microcredits=1, decimals=(decimals, decimals))
    current = APP_METADATA[f"hyp_warp_token_{key}_v2.aleo"]
    assert outbound.metadata["aleoAppMetadataReviewedAt"] == current["reviewedAt"]
    assert "".join(inputs[0].split()) == "".join(current["metadata"].split())
    assert "".join(inputs[2].split()) == "".join(aleo["remoteRouter"].split())
    assert inputs[3] == f"{SOLANA_DOMAIN}u32" and "1u128" in inputs[5:]
    assert bridge.hyperlane.outbound_route(f"aleo/{key}").id == outbound.id      # one withdrawal: the asset alone resolves


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_destination_gas_is_the_token_limit_plus_the_overhead_igp(key, symbol, decimals, token_program):
    inbound, outbound = _routes(key)
    token = _data(key, inbound.metadata["tokenPda"])
    assert inbound.metadata["igpProgramAddress"] == _pubkey(token, 104)
    assert token[136] == 1                                  # an OverheadIgp wraps the terminal IGP
    assert inbound.metadata["igpOverheadAccount"] == _pubkey(token, 137)
    assert _u32(token, 173) == ALEO_DOMAIN and _u64(token, 177) == 60_000
    overhead = _data(key, inbound.metadata["igpOverheadAccount"])
    assert _pubkey(overhead, 75) == inbound.metadata["igpAccount"]
    overheads = {_u32(overhead, 111 + i * 12): _u64(overhead, 115 + i * 12) for i in range(_u32(overhead, 107))}
    assert overheads[ALEO_DOMAIN] == 400_000
    assert inbound.metadata["destinationGasAmount"] == str(60_000 + 400_000)
    assert outbound.metadata["aleoRemoteRouterGas"] == "300000"


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_deployment_provenance_is_tied_to_the_captured_bytes(key, symbol, decimals, token_program):
    inbound, outbound = _routes(key)
    aleo = _snapshot(key)["aleo"]
    assert inbound.metadata["deploymentSnapshotSha256"] == hashlib.sha256((FIXTURES / f"{key}-mainnet.json").read_bytes()).hexdigest()
    assert outbound.metadata["aleoProgramSha256"] == aleo["programSha256"]
    assert outbound.metadata["aleoTokenProgramSha256"] == aleo["tokenProgramSha256"]
    assert outbound.metadata.get("aleoTokenProgramEdition") == aleo.get("tokenProgramEdition")
    assert (inbound.metadata["solanaSlot"], inbound.metadata["solanaGasSlot"]) == (_snapshot(key)["solana"]["slot"], _snapshot(key)["solana"]["gasSlot"])


def test_nvdax_mint_is_transferable_without_fees_or_an_active_transfer_hook():
    inbound, _ = _routes("nvdax")
    mint = _data("nvdax", inbound.metadata["collateralMintAddress"])
    extensions, offset = {}, 166                            # Token-2022 TLVs follow the padded base layout and type byte
    while offset + 4 <= len(mint):
        kind, length = int.from_bytes(mint[offset:offset + 2], "little"), int.from_bytes(mint[offset + 2:offset + 4], "little")
        if kind == 0 and length == 0:
            break
        extensions[kind] = mint[offset + 4:offset + 4 + length]
        offset += 4 + length
    assert 1 not in extensions                              # no TransferFeeConfig
    assert extensions[6] == b"\x01"                         # DefaultAccountState: initialized, not frozen
    assert extensions[14][32:] == bytes(32)                 # TransferHook program unset
    assert extensions[26][32] == 0                          # PausableConfig: not paused
    assert 25 in extensions                                 # scaled UI amounts leave raw mint units unchanged
    escrow = _data("nvdax", inbound.metadata["escrowPda"])
    assert escrow[108] == 1                                 # initialized and unfrozen


def test_nvdax_uses_the_recorded_mailbox_default_ism():
    inbound, _ = _routes("nvdax")
    assert _pubkey(_data("nvdax", inbound.metadata["mailboxInboxPda"]), 6) == inbound.metadata["mailboxDefaultIsm"]
    assert _account("nvdax", inbound.metadata["mailboxDefaultIsm"])["executable"] is True
    assert _snapshot("nvdax")["aleo"]["warpTokenRole"] == "3u16"       # the router is minter and burner


MIGRATED_USDT = {"hyperlane:ethereum/usdt->aleo/usdt", "hyperlane:aleo/usdt->ethereum/usdt"}


@pytest.mark.parametrize("route_id", sorted(PRE_JITOSOL_NVDAX_ROUTE_HASHES))
def test_november_checkpoints_keep_their_unchanged_routes(route_id):
    assert is_registry_version_compatible(REG, NOVEMBER, route_id) is (route_id not in MIGRATED_USDT)


def test_november_snapshot_covers_exactly_the_routes_that_preceded_this_registry():
    later = {r.id for r in REG.routes() if any(f"/{key}->" in r.id for key in ("hype", "paxg", "tslax", "spyx", "qqqx"))}
    assert set(PRE_JITOSOL_NVDAX_ROUTE_HASHES) == {r.id for r in REG.routes(include_unavailable=True)} - set(NEW_ROUTES) - later


@pytest.mark.parametrize("route_id", NEW_ROUTES)
def test_a_new_route_cannot_borrow_the_november_label(route_id):
    assert not is_registry_version_compatible(REG, NOVEMBER, route_id)


def test_the_november_label_cannot_hide_a_changed_deployment():
    route_id = "verulink:aleo/aleo->bsc/aleo"
    changed = Registry(REG.version, REG.chains(), REG.assets(), [
        replace(r, metadata={**r.metadata, "aleoTokenService": "changed.aleo"}) if r.id == route_id else r
        for r in REG.routes(include_unavailable=True)])
    assert not is_registry_version_compatible(changed, NOVEMBER, route_id)


@pytest.mark.parametrize("route_id", NEW_ROUTES)
def test_a_paused_arc22_token_stops_an_active_route(route_id):
    """Registry availability says the deployment is complete; the on-chain pause switches still gate it."""
    key = "nvdax" if "nvdax" in route_id else "jitosol"
    warp, token, token_pda = f"hyp_warp_token_{key}_v2.aleo", f"shield_arc22_{key}.aleo", REG.route(route_id).metadata["tokenPda"]
    router = {f"{SOLANA_DOMAIN}u32": "{ domain: 1399811149u32, recipient: [0u8], gas: 300000u128 }"}

    def status(token_paused: bool):
        b = make_bridge(ethereum=None, mappings={
            warp: {"pause__": {}, "remote_routers": router, "app_metadata": {}},
            token: {"pause__": {"false": "true"} if token_paused else {}}})
        b.solana = Solana(client=FakeSolanaClient(accounts={token_pda: _data(key, token_pda)}))   # the recorded account
        return b.pause_status(route_id)

    open_status = status(False)
    assert not open_status.paused and not open_status.unknown
    assert {(s.locator, s.switch): s.state for s in open_status.switches} == {
        (warp, "pause__[false]"): "open", (warp, f"remote_routers[{SOLANA_DOMAIN}u32]"): "open",
        (token, "pause__[false]"): "open", (token_pda, f"remote_routers[{ALEO_DOMAIN}]"): "open"}
    paused = status(True)
    assert paused.paused and {(s.locator, s.switch): s.state for s in paused.switches}[(token, "pause__[false]")] == "paused"
    assert REG.route(route_id).active


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_privacy_conversions_use_the_arc22_token_and_the_shared_freezelist(bridge, key, symbol, decimals, token_program):
    program, amount = f"shield_arc22_{key}.aleo", "0." + "0" * (decimals - 1) + "1"
    record = f"{{ owner: {SIGNER}.private, amount: 5u128.private, _nonce: 9group.public }}"
    bridge.aleo.imports[program] = ["shield_arc22_freezelist.aleo", "shield_arc22_multisig_core.aleo"]   # as deployed
    bridge.aleo.mappings.setdefault("shield_arc22_freezelist.aleo", {})["freeze_list_root"] = {"1u8": f"{EMPTY_TREE_ROOT}field"}
    shield = bridge.privacy.shield(f"aleo/{key}", amount=amount)
    assert (shield.program_id, shield.function_name, shield.inputs) == (program, "transfer_public_to_private", [SIGNER, "1u128"])
    assert bridge.freezelist.freeze_list_program(program) == "shield_arc22_freezelist.aleo"
    unshield = bridge.privacy.unshield(f"aleo/{key}", amount=amount, record=record)
    assert (unshield.program_id, unshield.function_name) == (program, "transfer_private_to_public")
    assert unshield.inputs == [SIGNER, "1u128", record, EMPTY_MERKLE_PROOF_PAIR]


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_solana_quote_keeps_the_token_amount_out_of_the_sol_total(key, symbol, decimals, token_program):
    from tests.test_sol_quote import module
    mod, _ = module()
    quote = mod.quote_transfer_remote(SIGNER, amount="0.0001", sender=SENDER, asset=key)
    assert quote.plan.route_id == f"hyperlane:solana/{key}->aleo/{key}" and quote.plan.amount_atomic == 10 ** (decimals - 4)
    assert quote.total_lamports == quote.igp_lamports + quote.network_fee_lamports + quote.rent_lamports
    assert all(fee.asset_id == "solana/sol" for fee in quote.fees) and quote.amount_out == "0.0001"


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_an_uncreated_recipient_token_account_reads_as_zero(key, symbol, decimals, token_program):
    from aleo_bridge.lifecycle import _read_destination_balance, resolve_route
    from tests.fakes.fake_bridge import FakeBridge
    b = FakeBridge(solana=True)
    plan = prepare(b.registry, source_chain="aleo", source_asset=key, destination_chain="solana", destination_asset=key,
                   amount="0.0001", recipient=SOL_SYSTEM)
    assert _read_destination_balance(b, plan, resolve_route(b.registry, plan)) == 0
    assert b.calls[-1] == ("sol.balance", f"solana/{key}", SOL_SYSTEM)


CHANGED_WITHDRAWALS = {f"hyperlane:aleo/{key}->solana/{key}" for key, *_ in ASSETS}


@pytest.mark.parametrize("route_id", sorted(set(PRE_OWNER_METADATA_ROUTE_HASHES) - CHANGED_WITHDRAWALS))
def test_previous_owner_snapshot_preserves_unchanged_routes(route_id):
    assert is_registry_version_compatible(REG, PRE_OWNER_METADATA_VERSION, route_id) is (route_id not in MIGRATED_USDT)


@pytest.mark.parametrize("key,symbol,decimals,token_program", ASSETS)
def test_stale_withdrawals_and_prepared_transactions_fail_before_network_or_signing(key, symbol, decimals, token_program):
    bridge = FakeBridge(ethereum=False, solana=True)
    plan = prepare(REG, source_chain="aleo", source_asset=key, destination_chain="solana", destination_asset=key,
                   amount="0.00000001", recipient=SOL_SYSTEM)
    stale = replace(plan, registry_version=PRE_OWNER_METADATA_VERSION)
    with pytest.raises(RegistryVersionMismatchError):
        resolve_route(REG, stale)
    serialized = json.dumps({"type": "execute", "id": "at1prepared", "fee": {}})
    checkpoint = {
        "version": 1,
        "intent": {"source": {"chain": "aleo", "asset": key}, "destination": {"chain": "solana", "asset": key},
                   "bridgeProtocol": "hyperlane", "amount": plan.amount, "recipient": plan.recipient},
        "route": {"id": plan.route_id, "registryVersion": stale.registry_version},
        "source": {"preparedTransaction": {"transactionId": "at1prepared", "serializedTransaction": serialized}},
    }
    with pytest.raises(RegistryVersionMismatchError):
        recover(bridge, checkpoint)
    assert bridge.calls == [] and bridge.submitted == []
