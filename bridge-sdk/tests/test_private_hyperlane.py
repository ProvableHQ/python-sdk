"""Private Hyperlane parity vectors for both remote families, local Aleo calls, and recovery/evidence edges."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest
from aleo.facade.errors import TransactionNotFound, UUIDError

from aleo_bridge import DEFAULT_REGISTRY as REG, TESTNET_ETH_REGISTRY as TESTNET
from aleo_bridge import Bridge, _private_hyperlane as hl, lifecycle
from aleo_bridge.checkpoint import Checkpoint, create_checkpoint
from aleo_bridge.errors import (BridgeError, CheckpointInvalidError, ConfigurationError,
                                RegistryVersionMismatchError, RoutePausedError)
from aleo_bridge.private_mint import derive_address_commitment
from aleo_bridge.registry import Registry
from aleo_bridge.types import PreparedTx, Receipt, Status
from tests.conftest import FakeAleo, SIGNER, USDCX_RECORD
from tests.fakes.fake_web3 import ZERO_ADDRESS, make_bridge
from tests.test_eth_hyperlane_execute import ACCT, ETH_ROUTER, setup
from tests.test_sol_quote import SENDER, module

ETH = "hyperlane:ethereum/eth->aleo/eth"
OUT = "hyperlane:aleo/usdt->ethereum/usdt"
ADDRESS = "0x" + "12" * 20
WARP = "hyp_warp_token_eth_v2.aleo"
HEX = derive_address_commitment(SIGNER, "57scalar", "mainnet")
PROOF = "[shield_arc22_freezelist.aleo/MerkleProof__1cblycBMUKU; 2u32].private"
PAIR = "[u128; 2u32].public"


def program(token):
    def function(name, inputs):
        return f"function {name}:\n" + "".join(f"    input r{i} as {t};\n" for i, t in enumerate(inputs))
    source = f"import {token};\n"
    source += "mapping claimable:\n key as [u128; 2u32].public;\n value as u128.public;\n"
    source += "mapping private_transfer_fee_bps__:\n key as boolean.public;\n value as u16.public;\n"
    source += "mapping bridge_pause:\n key as boolean.public;\n value as [boolean; 2u32].public;\n"
    source += function("claim_private", [PAIR, "u128.private", "address.private", "scalar.private", PROOF])
    source += function("transfer_remote_private", [
        token + "/Token.record", "credits.aleo/credits.record", "Metadata.public",
        "hyp_dispatch_proxy.aleo/MailboxState.public", "RemoteRouter.public", "u32.public", PAIR, "u128.public",
        "[hyp_dispatch_proxy.aleo/CreditAllowance; 4u32].public", PROOF, "u16.public"])
    return NS(source=source, mappings=lambda: ["pause", "pause__", "remote_routers", "bridge_pause"])


def mock_chain(b, route_id=ETH, *, registry=REG):
    route = registry.route(route_id)
    asset = registry.asset(next(a for a in [route.source_asset_id, route.destination_asset_id] if a.startswith("aleo")))
    b.program = lambda p: program(asset.privacy.program)
    b.pause_status = lambda *a, **kw: NS(paused=False, unknown=False)
    values = {}
    if route.source_asset_id == asset.id:
        inputs = b.hyperlane.build_transfer_remote_inputs(
            route, recipient=ADDRESS if "solana" not in route_id else SENDER, amount_atomic=1,
            gas_payment_microcredits=1, decimals=(asset.decimals, route.meta_int("aleoRemoteDecimals")))
        values.update(app_metadata=inputs[0], mailbox=inputs[1], remote_routers=inputs[2],
                      private_transfer_fee_bps__="25u16",
                      destination_gas_configs="{ gas_overhead: 100u128, exchange_rate: 10u128, gas_price: 1000000000u128 }")

    def read(p, name, key):
        if name == "hooks":
            return "4u8" if key == route.metadata["aleoMailboxDefaultHook"] else values.get("required", "3u8")
        return values.get(name)

    b.mapping_value = read
    return values


def deposit():
    return lifecycle.prepare(REG, route=ETH, amount_atomic=100, recipient=SIGNER, commitment_hex=HEX, sender=ACCT.address)


def make_withdrawal_call(tx_id="at1ok", *, fee_fn="fee_public", fee_inputs=None, on_submit=None):
    def call(program_id, function, inputs, build):
        slots = [dict(type="public", value=v) for v in inputs]
        slots[0] = dict(type="record", id="token-sn")
        slots[1] = dict(type="record", id="credits-sn")
        slots[9] = dict(type="private", value="ciphertext1proof")
        tx = dict(id=tx_id, type="execute", execution=dict(transitions=[
            dict(program=program_id, function=function, inputs=slots)]),
            fee=dict(transition=dict(program="credits.aleo", function=fee_fn,
                                     inputs=fee_inputs if fee_inputs is not None else [])))

        def submit(prepared, wait):
            if on_submit:
                on_submit(prepared)
            return build(prepared.transaction_id, [])

        return NS(prove=lambda **kw: PreparedTx(tx_id, json.dumps(tx)),
                  delegate_prepared=lambda **kw: PreparedTx(tx_id, json.dumps(tx)),
                  submit_prepared=submit)
    return call


def test_deposit_eth_uses_only_commitment_on_remote_chain():
    eth, w3 = setup(ETH_ROUTER, quotes={ETH_ROUTER: [(ZERO_ADDRESS, 110)]})
    b = eth.bridge
    values = mock_chain(b)
    q = b.quote(route=ETH, amount_atomic=100, recipient=SIGNER, commitment_hex=HEX, sender=ACCT.address)
    assert q.plan == deposit() and q.recipient_bytes32.hex() == HEX
    assert q.plan.steps[-2].id == "destination-claim"
    grants = b.hyperlane.private_grants(q.plan)
    assert [g["inputPosition"] for g in grants] == [3, 4]
    assert grants[0]["algorithm"] == "route-bound-commitment-secret"
    progress = b.execute(q.plan)
    assert w3.provider.sent[0]["data"][74:138] == HEX
    assert progress.receipt.status == Status.DELIVERY_PENDING
    values["claimable"] = "0u128"
    with pytest.raises(ConfigurationError, match="already been used"):
        b.execute(q.plan)
    assert len(w3.provider.sent) == 1
    with pytest.raises(ConfigurationError, match="already been used"):
        b.quote(route=ETH, amount_atomic=100, recipient=SIGNER, commitment_hex=HEX, sender=ACCT.address)


def test_sol_recipient_is_wallet_encoding():
    sol, fake = module()
    plan = lifecycle.prepare(REG, route="hyperlane:solana/sol->aleo/sol", amount="1",
                             sender=SENDER, recipient=SIGNER, commitment_hex=HEX)
    assert sol.quote_transfer_remote(plan=plan).plan == plan
    assert bytes.fromhex(HEX) in bytes(fake.fee_messages[0].instructions[1].data)


@pytest.mark.parametrize("kwargs", [dict(mint_mode="public", commitment_hex=HEX), dict(commitment_hex=HEX.upper()),
                                    dict(commitment_hex="01"), dict(mint_mode="private"), dict(private_transfer=True)])
def test_malformed_deposit_options(kwargs):
    with pytest.raises(BridgeError):
        lifecycle.prepare(REG, route=ETH, amount="1", recipient=SIGNER, **kwargs)


def test_not_live_or_public_only():
    b = make_bridge()
    with pytest.raises(ConfigurationError, match="supported claim_private"):
        b.quote(route=ETH, recipient=SIGNER, amount="1", commitment_hex=HEX)
    with pytest.raises(ConfigurationError):
        lifecycle.prepare(REG, route="hyperlane:ethereum/aleo->aleo/aleo", amount="1", recipient=SIGNER, commitment_hex=HEX)
    assert REG.asset("aleo/usdt").locator.value.endswith("usdt_v3.aleo")
    assert REG.asset("aleo/usdt").privacy.program == "shield_arc22_usdt.aleo"
    assert sum(bool(r.metadata.get("privateMintAbi") or r.metadata.get("aleoPrivateTransferAbi"))
               for r in REG.routes(environment="mainnet")) == 34
    assert TESTNET.asset("aleo-testnet/eth").privacy.kind == "arc22"


def test_scan_handles_unused_and_used_zero_and_validates_route_before_derive():
    b = make_bridge()
    called = []
    with pytest.raises(ConfigurationError, match="reviewed private claim metadata"):
        b.hyperlane.scan_address_encodings("hyperlane:ethereum/aleo->aleo/aleo",
                                           lambda i: (called.append(i), f"{i:064x}")[1])
    assert called == []
    values = iter([None, "0u128", "99u128"])
    b.mapping_value = lambda *args: next(values)
    scan = b.hyperlane.scan_address_encodings(ETH, lambda i: f"{i:064x}", start_counter=2, max_counters=3)
    assert scan["next_counter"] == 5
    assert [(e["counter"], e["claimable_amount"]) for e in scan["entries"]] == [(3, 0), (4, 99)]


def claim_tx(plan, tx_id="at1claim"):
    inputs = [dict(type="public", value=hl._key(plan))] + [dict(type="private", value="ciphertext1opaque")] * 4
    root = dict(program=WARP, function="claim_private", inputs=inputs)
    return dict(id=tx_id, type="execute", execution=dict(transitions=[root]))


def claim_checkpoint(plan):
    receipt = Receipt(HEX, "hyperlane", Status.DELIVERY_PENDING, protocol_state={"routeId": ETH})
    return create_checkpoint(plan, receipt, REG)


def test_claim_roundtrip_without_source_client_and_partial_recovery():
    b = make_bridge()
    values = mock_chain(b)
    cp = claim_checkpoint(deposit()).to_dict()
    cp.pop("receiptId", None)
    values["claimable"] = "50u128"
    assert b.recover(cp).next == "wait"
    values["claimable"] = "100u128"
    ready = b.recover(cp)
    assert ready.next == "complete"
    with pytest.raises(ConfigurationError, match="opening"):
        b.complete(ready, secret_nonce="3scalar")
    calls, saved = [], []

    def call(program_id, fn, inputs, build):
        calls.append((program_id, fn, inputs))
        tx = claim_tx(ready.plan, "at1claim" + str(len(calls)))
        return NS(prove=lambda: PreparedTx(tx["id"], json.dumps(tx)))

    b._call = call
    pending = b.complete(ready, proving="local", secret_nonce="57scalar", merkle_proof="sensitive",
                         on_checkpoint=saved.append)
    assert pending.next == "wait" and len(saved) == 2
    assert calls[0] == (WARP, "claim_private", [hl._key(deposit()), "100u128", SIGNER, "57scalar", "sensitive"])
    assert all("57scalar" not in c.to_json() and "sensitive" not in c.to_json() for c in saved)
    b.aleo.network.get_confirmed_transaction = lambda tx: None
    retry = b.recover(saved[0].to_json())
    assert retry.next == "complete"
    b.complete(retry)
    assert len(calls) == 1 and b.aleo.submitted[0] == b.aleo.submitted[1]
    b.aleo.network.get_confirmed_transaction = lambda tx: dict(status="accepted", type="execute", transaction=claim_tx(deposit(), tx))
    values["claimable"] = "60u128"
    partial = b.recover(saved[-1])
    assert partial.next == "complete" and partial.receipt.destination_tx_id is None
    assert "preparedDestinationTransaction" not in partial.receipt.protocol_state
    # External wallet partial-claim recovery: checkpoint without receiptId parses and adopts 2nd tx id!
    cp_partial = create_checkpoint(partial.plan, partial.receipt, REG)
    cp_partial_no_id = cp_partial.to_dict()
    cp_partial_no_id.pop("receiptId", None)
    assert Checkpoint.from_dict(cp_partial_no_id).receipt_id == HEX
    values["claimable"] = "0u128"
    assert b.recover(cp_partial, destination_tx_id="at1claim_external_2").next == "done"
    # Local second claim also works when balance remains positive
    values["claimable"] = "60u128"
    b.complete(partial, proving="local", secret_nonce="57scalar", merkle_proof="sensitive")
    assert calls[1][2][1] == "60u128"
    values["claimable"] = "0u128"
    assert b.recover(saved[-1]).next == "done"


def test_wait_after_complete_stays_confirming_while_in_mempool():
    b = make_bridge()
    values = mock_chain(b)
    values["claimable"] = "100u128"
    ready = b.recover(claim_checkpoint(deposit()))
    tx = claim_tx(ready.plan, "at1mempool")
    b._call = lambda *a: NS(prove=lambda: PreparedTx(tx["id"], json.dumps(tx)))
    pending = b.complete(ready, proving="local", secret_nonce="57scalar", merkle_proof="proof")
    assert pending.next == "wait" and pending.receipt.destination_tx_id == "at1mempool"
    # While in mempool: get_confirmed_transaction -> 404, get_transaction -> tx
    b.aleo.unconfirmed_transactions["at1mempool"] = tx
    st = b.get_status(pending.plan, pending.receipt)
    assert st.status == Status.DESTINATION_CONFIRMING and st.destination_tx_id == "at1mempool"
    # Once accepted & claimable == 0: wait() completes cleanly
    polls = [0]

    def confirmed(tx_id):
        polls[0] += 1
        if polls[0] < 2:
            raise TransactionNotFound(tx_id)
        values["claimable"] = "0u128"
        return dict(status="accepted", type="execute", transaction=tx)

    b.aleo.network.get_confirmed_transaction = confirmed
    done = b.wait(pending, poll_seconds=0, timeout_seconds=5)
    assert done.next == "done" and done.receipt.destination_tx_id == "at1mempool"


def test_bridge_pause_enforced_by_pause_status_and_prepared_claim_rebroadcast():
    b = make_bridge()
    values = mock_chain(b)
    values["claimable"] = "100u128"
    ready = b.recover(claim_checkpoint(deposit()))
    saved = []
    tx = claim_tx(ready.plan, "at1paused")
    b._call = lambda *a: NS(prove=lambda: PreparedTx(tx["id"], json.dumps(tx)))
    b.complete(ready, proving="local", secret_nonce="57scalar", merkle_proof="proof", on_checkpoint=saved.append)
    b.aleo.submitted.clear()
    # Restore real Bridge.pause_status and pause inbound direction via bridge_pause[true]
    b.pause_status = Bridge.pause_status.__get__(b, Bridge)
    values.update({"pause": "false", "pause__": "false", "remote_routers": "{ domain: 1u32 }",
                   "bridge_pause": "[true, false]"})
    ps_in = b.pause_status(ready.plan, sides=("destination",))
    assert ps_in.paused is True
    assert any(s.switch == "bridge_pause[true]" and s.state == "paused" for s in ps_in.switches)
    ps_out = b.pause_status(ready.plan, sides=("source",))
    assert not any(s.switch == "bridge_pause[true]" and s.state == "paused" for s in ps_out.switches)
    retry = b.recover(saved[0])
    assert retry.next == "complete"
    with pytest.raises(RoutePausedError):
        b.complete(retry)
    assert b.aleo.submitted == []
    # Even if pause_status is bypassed, _deployment in complete_private_claim blocks broadcast!
    b.pause_status = lambda *a, **kw: NS(paused=False, unknown=False)
    with pytest.raises(ConfigurationError, match="paused"):
        b.complete(retry)
    assert b.aleo.submitted == []


@pytest.mark.parametrize("field,value", [("function", "transfer_public"), ("program", "credits.aleo"), ("inputs", [])])
def test_unrelated_accepted_claim_is_not_completion(field, value):
    b = make_bridge()
    mock_chain(b)["claimable"] = "0u128"
    tx = claim_tx(deposit())
    tx["execution"]["transitions"][0][field] = value
    b.aleo.network.get_confirmed_transaction = lambda _: dict(status="accepted", type="execute", transaction=tx)
    assert b.recover(claim_checkpoint(deposit()), destination_tx_id=tx["id"]).next == "wait"


@pytest.mark.parametrize("route", [r.id for r in REG.routes(environment="mainnet")
                                   if r.metadata.get("aleoPrivateTransferAbi") and r.source_asset_id.startswith("aleo/")])
def test_private_outbound_pairs(route):
    b = make_bridge()
    mock_chain(b, route)
    dest = SENDER if "solana" in route else ADDRESS
    unquoted = lifecycle.prepare(REG, route=route, recipient=dest, amount="1", private_transfer=True)
    # prepare(..., private_transfer=True) is valid for resolve_route and private_grants!
    assert lifecycle.resolve_route(REG, unquoted).route.id == route
    assert b.hyperlane.private_grants(unquoted)[0]["inputPosition"] == 9
    q = b.quote(route=route, recipient=dest, amount="1", private_transfer=True)
    assert q.plan.private_fee_bps == 25 and q.amount_out == "0.9975"
    assert sum(q.plan.hook_payments) == q.payment_microcredits
    cp = create_checkpoint(q.plan, Receipt("at1withdraw", "hyperlane", Status.SOURCE_CONFIRMING,
                                          source_tx_id="at1withdraw", protocol_state={"routeId": route}), REG)
    assert lifecycle.progress_from_checkpoint(REG, cp.to_json()).plan == q.plan


def test_two_hooks_and_exact_authorization():
    b = make_bridge()
    values = mock_chain(b, OUT)
    values["required"] = "4u8"
    plan = b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).plan
    assert plan.dispatch_microcredits == 136200
    assert plan.hook_payments == (68100, 68100)
    credits = f"{{ owner: {SIGNER}.private, microcredits: 200000u64.private, _nonce: 5group.public }}"
    b._call = lambda p, f, inputs, build: (p, f, inputs)
    route = REG.route(OUT)
    prog, fn, inputs = hl.withdrawal_call(b, route, plan, USDCX_RECORD, credits, "proof")
    assert prog == "hyp_warp_token_usdt_v3.aleo" and fn == "transfer_remote_private"
    assert len(inputs) == 11 and inputs[:2] == [USDCX_RECORD, credits]
    assert inputs[7] == "1000000u128" and inputs[9:] == ["proof", "25u16"]
    assert inputs[8].count("68100u64") == 2
    slots = [dict(type="public", value=v) for v in inputs]
    slots[0], slots[1], slots[9] = dict(type="record", id="token"), dict(type="record", id="credits"), dict(type="private", value="ciphertext1p")
    tx = dict(id="at1ok", type="execute", execution=dict(transitions=[dict(program=prog, function=fn, inputs=slots)]))
    hl.validate_withdrawal(b, plan, json.dumps(tx), "at1ok")
    slots[7]["value"] = "1u128"
    with pytest.raises(CheckpointInvalidError):
        hl.validate_withdrawal(b, plan, json.dumps(tx), "at1ok")
    values["private_transfer_fee_bps__"] = "24u16"
    with pytest.raises(ConfigurationError, match="changed"):
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits)
    for invalid in ("-1u16", "7u128", "10000u16"):
        values["private_transfer_fee_bps__"] = invalid
        with pytest.raises(BridgeError):
            b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True)


def test_wallet_requests_and_fee_budget():
    b = make_bridge()
    values = mock_chain(b)
    values["claimable"] = "100u128"
    p = b.recover(claim_checkpoint(deposit()))
    request = b.hyperlane.private_wallet_call(p.plan, receipt=p.receipt)
    assert request["function"] == "claim_private"
    assert request["inputs"][3] == {"type": "derived", "algorithm": "route-bound-commitment-secret",
                                    "args": {"recipient": {"type": "address", "value": SIGNER},
                                             "commitment": {"type": "string", "value": HEX}}}
    assert request["inputs"][4]["args"]["address"]["value"] == SIGNER
    assert "57scalar" not in json.dumps(request)
    values["claimable"] = "0u128"
    with pytest.raises(ConfigurationError):
        b.hyperlane.private_wallet_call(p.plan, receipt=p.receipt)
    mock_chain(b, OUT)
    q = b.quote(route=OUT, recipient=ADDRESS, amount="1.000001", private_transfer=True)
    assert q.gross_amount_atomic == 1000001 and q.destination_amount_atomic == q.net_amount_atomic == 997501
    assert q.protocol_fee_atomic == 2500 and q.total_microcredits() is None
    assert q.total_microcredits(50) == q.payment_microcredits + 50
    request = b.hyperlane.private_wallet_call(q.plan)
    assert request["function"] == "transfer_remote_private"
    assert request["inputs"][0]["program"] == "shield_arc22_usdt.aleo"
    assert request["inputs"][1]["filters"] == {"microcredits": {"gte": "68100u64"}}
    assert request["inputs"][9]["args"] == {"freezelistProgram": {"type": "string", "value": hl.FREEZELIST}}


@pytest.mark.parametrize("key,scale", [("bat", 10**10), ("paxg", 10**12)])
def test_scaled_sol_amounts_truncate_only_after_fees(key, scale):
    route = REG.route(f"hyperlane:aleo/{key}->solana/{key}")
    gross = 1001 * scale + 1
    fee, amount = hl.net_amount(REG, route, gross, 25)
    assert (fee, amount) == (gross * 25 // 10000, 998)
    with pytest.raises(BridgeError):
        hl.net_amount(REG, route, scale, 25)


def test_private_outbound_execution_checkpoint_and_recovery(monkeypatch):
    b = make_bridge()
    state = mock_chain(b, OUT)
    plan = b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).plan
    credits = f"{{ owner: {SIGNER}.private, microcredits: 200000u64.private, _nonce: 5group.public }}"
    saved = []
    # Without a destination balance reader, private withdrawal refuses to execute!
    b._call = make_withdrawal_call("at1ok")
    with pytest.raises(ConfigurationError, match="destination balance reader"):
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, merkle_proof="sensitive", proving="local")
    balance = [20]
    monkeypatch.setattr(lifecycle, "_read_destination_balance", lambda *args: balance[0])
    b._call = make_withdrawal_call(
        "at1ok",
        on_submit=lambda prepared: None if saved[0].source["preparedTransaction"]["serializedTransaction"] == prepared.serialized else (_ for _ in ()).throw(AssertionError()),
    )
    p = b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, merkle_proof="sensitive",
                  proving="local", on_checkpoint=saved.append)
    assert p.next == "wait" and len(saved) == 2
    assert all("sensitive" not in cp.to_json() and "_nonce" not in cp.to_json() for cp in saved)
    assert saved[1].delivery_verification["expectedIncreaseAtomic"] == "997500"
    # Tampered deliveryVerification on prepared checkpoint is refused by resume()!
    tampered = saved[0].to_dict()
    tampered["deliveryVerification"] = {"balanceBeforeAtomic": "20", "expectedIncreaseAtomic": "1"}
    with pytest.raises(CheckpointInvalidError, match="net delivery verification"):
        b.resume(b.recover(tampered))
    # Fee drift blocks resume of an UNBROADCAST prepared tx
    state["private_transfer_fee_bps__"] = "28u16"
    with pytest.raises(ConfigurationError, match="changed"):
        b.resume(b.recover(saved[0]))
    assert not b.aleo.submitted
    # Once accepted on chain, recovering saved[0] (even after fee drift!) transitions cleanly to observation!
    b.aleo.network.get_confirmed_transaction = lambda tx: {"status": "accepted"}
    recovered_after_drift = b.recover(saved[0])
    assert recovered_after_drift.receipt.status == Status.DELIVERY_PENDING
    observing = b.recover(saved[-1])
    balance[0] += 997499
    assert b.get_status(plan, observing.receipt).status == Status.DELIVERY_PENDING
    balance[0] += 1
    assert b.get_status(plan, observing.receipt).status == Status.COMPLETED


def test_private_withdrawal_post_broadcast_error_preserves_checkpoint(monkeypatch):
    b = make_bridge()
    mock_chain(b, OUT)
    monkeypatch.setattr(lifecycle, "_read_destination_balance", lambda *args: 100)
    plan = b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).plan
    credits = f"{{ owner: {SIGNER}.private, microcredits: 200000u64.private, _nonce: 5group.public }}"
    b._call = make_withdrawal_call("at1sent")

    def fail_submitted(cp):
        if cp.source and cp.source.get("transactionId"):
            raise OSError("disk full")

    with pytest.raises(hl.PrivateHyperlaneSubmissionError) as err:
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, merkle_proof="proof",
                  proving="local", on_checkpoint=fail_submitted)
    assert err.value.checkpoint.source["transactionId"] == "at1sent"
    assert err.value.checkpoint.delivery_verification["expectedIncreaseAtomic"] == "997500"


def test_record_and_transaction_evidence_hardening(monkeypatch):
    b = make_bridge()
    values = mock_chain(b, OUT)
    monkeypatch.setattr(lifecycle, "_read_destination_balance", lambda *args: 100)
    plan = b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).plan
    credits = f"{{ owner: {SIGNER}.private, microcredits: 200000u64.private, _nonce: 5group.public }}"
    valid_fee = f"{{ owner: {SIGNER}.private, microcredits: 2000000u64.private, _nonce: 9group.public }}"

    # 1. Bound token record and u64 overflow rejected
    bound_token = f"{{ owner: {SIGNER}.private, amount: 5000000u128.private, recipient_bound: true.private, _nonce: 7group.public }}"
    with pytest.raises(ConfigurationError, match="bound"):
        hl.withdrawal_call(b, REG.route(OUT), plan, bound_token, credits, "proof")
    overflow_credits = f"{{ owner: {SIGNER}.private, microcredits: {2**64}u64.private, _nonce: 5group.public }}"
    with pytest.raises(ConfigurationError, match="malformed"):
        hl.withdrawal_call(b, REG.route(OUT), plan, USDCX_RECORD, overflow_credits, "proof")

    # 2. fee_record ownership/funding + fee_private transition + budget enforcement
    bad_fee = "{ owner: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc.private, microcredits: 0u64.private, _nonce: 9group.public }"
    with pytest.raises(ConfigurationError, match="owned by another account"):
        hl.withdrawal_call(b, REG.route(OUT), plan, USDCX_RECORD, credits, "proof", fee_record=bad_fee)
    b._call = make_withdrawal_call("at1pub", fee_fn="fee_public")
    with pytest.raises(CheckpointInvalidError, match="fee_private|private execution fee"):
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, fee_record=valid_fee, merkle_proof="proof", proving="local")
    b._call = make_withdrawal_call("at1emptyfee", fee_fn="fee_private", fee_inputs=[])
    with pytest.raises(CheckpointInvalidError, match="Malformed private fee"):
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, fee_record=valid_fee, merkle_proof="proof", proving="local")
    b._call = make_withdrawal_call("at1overbudget", fee_fn="fee_private", fee_inputs=[
        dict(type="record", id="fee-sn"), dict(type="public", value="2000000u64"), dict(type="public", value="1u64")])
    with pytest.raises(CheckpointInvalidError, match="does not cover"):
        b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, fee_record=valid_fee, merkle_proof="proof", proving="local")
    b._call = make_withdrawal_call("at1okfee", fee_fn="fee_private", fee_inputs=[
        dict(type="record", id="fee-sn"), dict(type="public", value="1000000u64"), dict(type="public", value="500000u64")])
    assert b.execute(plan, record=USDCX_RECORD, dispatch_record=credits, fee_record=valid_fee, merkle_proof="proof", proving="local").next == "wait"

    # 3. Auto-selection excludes fee_record by nonce even when whitespace differs, and converts UUIDError
    same_rec = f"{{ owner: {SIGNER}.private, microcredits: 100000u64.private, _nonce: 10group.public }}"
    same_rec_ws = f"{{  owner: {SIGNER}.private, microcredits: 100000u64.private, _nonce: 10group.public  }}"
    other_rec = f"{{ owner: {SIGNER}.private, microcredits: 200000u64.private, _nonce: 11group.public }}"
    b.aleo.records = NS(find=lambda *a, **kw: [{"record_plaintext": same_rec}, {"record_plaintext": other_rec}])
    b._call = lambda p, f, inputs, build: inputs
    selected_inputs = hl.withdrawal_call(b, REG.route(OUT), plan, USDCX_RECORD, None, "proof", fee_record=same_rec_ws)
    assert selected_inputs[1] == other_rec
    b.aleo.records = NS(find=lambda *a, **kw: (_ for _ in ()).throw(UUIDError("unregistered")))
    with pytest.raises(ConfigurationError, match="scanner"):
        hl.withdrawal_call(b, REG.route(OUT), plan, USDCX_RECORD, None, "proof")

    # 4. Plaintext in fee.transition and None input values raise CheckpointInvalidError (never AttributeError)
    tx_fee_leak = claim_tx(deposit(), "at1feeleak")
    tx_fee_leak["fee"] = {"transition": {"program": "credits.aleo", "function": "fee_private",
                                         "inputs": [{"type": "record", "id": "sn", "value": "{ owner: secret }"}], "outputs": []}}
    with pytest.raises(CheckpointInvalidError):
        hl.validate_claim(json.dumps(tx_fee_leak), "at1feeleak", REG.route(ETH), deposit())
    tx_none = claim_tx(deposit(), "at1none")
    tx_none["execution"]["transitions"][0]["inputs"][1]["value"] = None
    with pytest.raises(CheckpointInvalidError):
        hl.validate_claim(json.dumps(tx_none), "at1none", REG.route(ETH), deposit())

    # 5. Repeated-hook asymmetric hook_payments rejected; order-independent struct check accepts reordered & rejects junk mailbox
    route_rep = replace(REG.route(OUT), metadata={**REG.route(OUT).metadata,
                        "aleoMailboxRequiredHook": REG.route(OUT).metadata["aleoMailboxDefaultHook"]})
    bad_plan = replace(plan, private_fee_bps=0, dispatch_microcredits=200, hook_payments=(150, 50), amount_out="1")
    with pytest.raises(CheckpointInvalidError):
        hl.validate_plan(REG, route_rep, bad_plan)
    orig_app = values["app_metadata"]
    values["app_metadata"] = orig_app.replace("token_type: 1u8, token_owner:", "TMP").replace(
        "remote_decimals: 18u8 }", "remote_decimals: 18u8, token_type: 1u8 }").replace("TMP", "token_owner:")
    assert b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).amount_out == "0.9975"
    values["app_metadata"] = orig_app
    values["mailbox"] = f"junk_default_hook:{REG.route(OUT).meta_str('aleoMailboxDefaultHook')}EXTRA"
    with pytest.raises(ConfigurationError, match="differs from the registry"):
        b.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True)


def test_progress_from_checkpoint_folds_bad_private_destination():
    bad_cp = claim_checkpoint(deposit()).to_dict()
    bad_cp["destination"] = {"preparedTransaction": {"transactionId": "at1x", "serializedTransaction": "not-json"}}
    p = lifecycle.progress_from_checkpoint(REG, bad_cp)
    assert p.next == "failed" and p.receipt.status == Status.FAILED


def test_registry_compatibility_and_custom_injected_registry():
    # TESTNET_ETH_REGISTRY accepts unchanged DEFAULT_REGISTRY checkpoints (no dual-registry cliff!)
    xres_plan = lifecycle.prepare(REG, route="xreserve:ethereum/usdc->aleo/usdcx", amount="10", recipient=SIGNER)
    xres_cp = create_checkpoint(xres_plan, Receipt("0x" + "11" * 32, "xreserve", Status.SOURCE_CONFIRMING,
                                                   source_tx_id="0x" + "11" * 32,
                                                   protocol_state={"routeId": xres_plan.route_id}), REG)
    assert lifecycle.progress_from_checkpoint(TESTNET, xres_cp).plan.route_id == xres_plan.route_id
    # Previous 2026-12-10 snapshot stays compatible for unchanged routes, but rejects migrated USDT v2!
    from aleo_bridge._registry_compatibility import PRE_PRIVATE_HYPERLANE_VERSION, is_registry_version_compatible
    assert is_registry_version_compatible(REG, PRE_PRIVATE_HYPERLANE_VERSION, ETH)
    assert not is_registry_version_compatible(REG, PRE_PRIVATE_HYPERLANE_VERSION, OUT)
    assert not is_registry_version_compatible(REG, PRE_PRIVATE_HYPERLANE_VERSION, "hyperlane:ethereum/usdt->aleo/usdt")
    # Custom reviewed injected registry works without any hardcoded _REVIEWED allowlist!
    custom = Registry("2026-12-23.custom-reviewed.1", REG.chains(), REG.assets(), REG.routes(include_unavailable=True))
    b_custom = Bridge(FakeAleo(network_name="mainnet"), registry=custom)
    mock_chain(b_custom, OUT, registry=custom)
    assert b_custom.quote(route=OUT, recipient=ADDRESS, amount="1", private_transfer=True).plan.registry_version == custom.version
    # Testnet Sepolia ETH works end-to-end with TESTNET_ETH_REGISTRY
    b_test = Bridge(FakeAleo(network_name="testnet"), registry=TESTNET)
    mock_chain(b_test, "hyperlane:aleo-testnet/eth->sepolia/eth", registry=TESTNET)
    qt = b_test.quote(route="hyperlane:aleo-testnet/eth->sepolia/eth", recipient=ADDRESS, amount="0.001", private_transfer=True)
    assert qt.plan.private_fee_bps == 25 and qt.amount_out == "0.0009975"


def test_rejected_and_unindexed_claims():
    b = make_bridge()
    mock_chain(b)["claimable"] = "100u128"
    cp = claim_checkpoint(deposit())
    b.aleo.network.get_confirmed_transaction = lambda tx: None
    pending = b.recover(cp, destination_tx_id="at1pending")
    assert pending.next == "wait"
    b.aleo.network.get_confirmed_transaction = lambda tx: {"status": "rejected"}
    assert b.get_status(pending.plan, pending.receipt).status == Status.DESTINATION_ACTION_REQUIRED


def test_sepolia_legacy_hook_leaves_preserve_pause_checks(monkeypatch):
    from aleo_bridge import pause
    hooks = ["0x4917a9746A7B6E0A57159cCb7F5a6744247f2d0d", "0x13AC3349Cb159fE86A22cf42DdA803D9f7309DB5"]

    def read(w3, address, fn, *args, **kwargs):
        if address in hooks:
            raise ConfigurationError("legacy hook")
        if fn in ("defaultHook", "requiredHook"):
            return "0x10" if fn == "defaultHook" else hooks[1]
        if fn == "hookType":
            return pause.HOOK_AGGREGATION if address == "0x10" else pause.HOOK_PAUSABLE
        return [hooks[0], "0x11"] if fn == "hooks" else True

    monkeypatch.setattr(pause, "_evm_call", read)
    flags = pause.read_mailbox_hook_pauses(None, chain_id="sepolia", side="source", mailbox="0x12", far_domain=1)
    assert len(flags) == 1 and flags[0].state == "paused"
    with pytest.raises(ConfigurationError, match="legacy hook"):
        pause.read_mailbox_hook_pauses(None, chain_id="ethereum", side="source", mailbox="0x12", far_domain=1)


def test_commitment_becomes_used_during_erc20_approval():
    from tests.test_eth_hyperlane_execute import WBTC, WBTC_ROUTER
    eth, w3 = setup(WBTC_ROUTER, quotes={WBTC_ROUTER: [(ZERO_ADDRESS, 50_000), (WBTC, 100_000)]})
    b = eth.bridge
    route = "hyperlane:ethereum/wbtc->aleo/wbtc"
    values = mock_chain(b, route)
    q = b.quote(route=route, amount_atomic=100_000, recipient=SIGNER, commitment_hex=HEX, sender=ACCT.address)
    with pytest.raises(ConfigurationError, match="already been used"):
        b.execute(q.plan, on_checkpoint=lambda cp: values.update(claimable="0u128"), poll_seconds=0.001)
    assert len(w3.provider.sent) == 1 and w3.provider.sent[0]["to"].lower() == WBTC.lower()


def test_claim_error_preserves_checkpoint_after_broadcast():
    b = make_bridge()
    mock_chain(b)["claimable"] = "100u128"
    ready = b.recover(claim_checkpoint(deposit()))
    tx = claim_tx(ready.plan)
    b._call = lambda *a: NS(prove=lambda: PreparedTx(tx["id"], json.dumps(tx)))

    def fail_submitted(cp):
        if cp.destination.get("transactionId"):
            raise OSError("save failed")

    with pytest.raises(hl.PrivateHyperlaneSubmissionError) as error:
        b.complete(ready, proving="local", secret_nonce="57scalar", merkle_proof="proof", on_checkpoint=fail_submitted)
    destination = error.value.checkpoint.destination
    assert destination["transactionId"] == "at1claim"
    assert destination["preparedTransaction"]["serializedTransaction"] == b.aleo.submitted[0]


@pytest.mark.parametrize("route", [r.id for r in REG.routes(environment="mainnet")
                                   if r.metadata.get("privateMintProgram")])
def test_every_deposit_uses_its_reviewed_warp(route):
    b = make_bridge()
    values = mock_chain(b, route)
    plan = lifecycle.prepare(REG, route=route, amount="1", recipient=SIGNER, commitment_hex=HEX)
    grant = b.hyperlane.private_grants(plan)[0]
    assert grant["program"] == REG.asset(plan.destination_asset_id).locator.value
    hl.bind_deposit(b, REG.route(route), plan)
    values["bridge_pause"] = "[true, false]"
    with pytest.raises(ConfigurationError, match="paused"):
        hl.bind_deposit(b, REG.route(route), plan)
