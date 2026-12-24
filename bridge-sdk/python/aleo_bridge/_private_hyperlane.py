"""Private Hyperlane plan bindings, contract checks and Aleo transaction validation."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from . import encoding, private_mint
from .errors import CheckpointInvalidError, ConfigurationError, InvalidAmountError
from .registry import Registry, Route
from ._private_registry import PRIVATE_HYPERLANE_REGISTRY, reviewed_route
from .types import PrivateHyperlaneQuote, Fee, Plan, Receipt, Status
from .units import format_decimal_amount, parse_decimal_amount

FREEZELIST = "shield_arc22_freezelist.aleo"
CLAIM = "hyperlane-private-claim"


def inbound(plan: Plan) -> bool:
    return plan.protocol == "hyperlane" and plan.mint_mode == "private"


def _compact(value: str) -> str:
    return "".join(value.split())


def _deployment(bridge: Any, route: Route, *, deposit: bool) -> tuple[str, str]:
    route = reviewed_route(bridge.registry, route)
    asset = PRIVATE_HYPERLANE_REGISTRY.asset(route.destination_asset_id if deposit else route.source_asset_id)
    if (not route.metadata.get("privateHyperlane") or not route.active or route.environment != bridge.network
            or not asset.privacy or not asset.locator or route.metadata.get("aleoPlaceholderConfiguration")):
        raise ConfigurationError("Private Hyperlane is unavailable on this route or network")
    program, token = asset.locator.value, asset.privacy.program
    source = bridge.program(program).source
    function = "claim_private" if deposit else "transfer_remote_private"
    body = re.search(rf"(?m)^function {function}:\s*((?:input r\d+ as [^\n]+\s*)+)", source)
    inputs = re.findall(r"input r\d+ as (.+);", body[1]) if body else []
    proof = rf"\[{re.escape(FREEZELIST)}/MerkleProof\w*; 2(?:u32)?\]\.private"
    pair = r"\[u128; 2(?:u32)?\]\.public"
    expected = ([pair, r"u128\.private", r"address\.private", r"scalar\.private", proof] if deposit else
                [re.escape(token) + r"/Token\.record", r"credits\.aleo/credits\.record", r"Metadata\.public",
                 r"\w+\.aleo/MailboxState\.public", r"RemoteRouter\.public", r"u32\.public", pair,
                 r"u128\.public", r"\[\w+\.aleo/CreditAllowance; 4(?:u32)?\]\.public", proof, r"u16\.public"])
    mapping = ("mappingclaimable:keyas[u128;2u32].public;valueasu128.public;" if deposit else
               "mappingprivate_transfer_fee_bps__:keyasboolean.public;valueasu16.public;")
    declarations = _compact(source.split("function ", 1)[0]).replace(";2]", ";2u32]")
    if (len(inputs) != len(expected) or not all(re.fullmatch(p, i) for p, i in zip(expected, inputs))
            or mapping not in declarations or f"import {token};" not in source
            or "mappingbridge_pause:keyasboolean.public;valueas[boolean;2u32].public;" not in declarations):
        raise ConfigurationError(f"{program} has no supported {function} deployment")
    pause = bridge.mapping_value(program, "bridge_pause", "true")
    if pause is not None:
        flags = re.fullmatch(r"\[(true|false),(true|false)\]", _compact(pause))
        if not flags or flags[1 if deposit else 2] != "false":
            raise ConfigurationError("Private Hyperlane direction is paused or pause state is invalid")
    return program, token


def recipient_bytes(plan: Plan) -> bytes:
    if not inbound(plan):
        if plan.commitment_hex is not None:
            raise ConfigurationError("Unexpected Hyperlane commitment on a public route")
        return encoding.aleo_address_to_bytes32(plan.recipient)
    if not isinstance(plan.commitment_hex, str) or not re.fullmatch("[0-9a-f]{64}", plan.commitment_hex):
        raise ConfigurationError("A private deposit requires a quoted commitment")
    encoding.aleo_address_to_bytes32(plan.recipient)
    return bytes.fromhex(plan.commitment_hex)


def _key(plan: Plan) -> str:
    return encoding.u128_pair_literal(encoding.bytes32_to_u128_limbs(recipient_bytes(plan)))


def bind_deposit(bridge: Any, route: Route, plan: Plan) -> None:
    """Refuse any previously observed identity, even a fully claimed one."""
    if not inbound(plan) or not plan.commitment_hex:
        raise ConfigurationError("Expected a private Hyperlane deposit")
    _deployment(bridge, route, deposit=True)
    if claimable(bridge, route, plan.commitment_hex) is not None:
        raise ConfigurationError("This Hyperlane commitment has already been used")


def net_amount(registry: Registry, route: Route, gross: int, bps: int) -> tuple[int, int]:
    """Return protocol fee in local units and net amount in destination units."""
    local = registry.asset(route.source_asset_id).decimals
    destination = registry.asset(route.destination_asset_id).decimals
    wire = route.meta_int("aleoRemoteDecimals")
    if (type(bps) is not int or not 0 <= bps < 10000 or type(gross) is not int or not 0 < gross < 2**128
            or local != route.meta_int("aleoLocalDecimals") or not 0 <= wire <= 255
            or max(abs(wire - local), abs(wire - destination)) > 18):
        raise InvalidAmountError("Invalid private Hyperlane amount, precision or fee")
    fee = gross * bps // 10000
    message = (gross - fee) * 10**wire // 10**local
    received = message * 10**destination // 10**wire
    if not 0 < message < 2**256 or not 0 < received < 2**256:
        raise InvalidAmountError("Private Hyperlane output is below one destination unit or overflows")
    return fee, received


def validate_plan(registry: Registry, route: Route, plan: Plan) -> None:
    deposit = inbound(plan)
    withdrawal = plan.private_transfer
    if deposit or withdrawal:
        route = reviewed_route(registry, route)
        to_aleo = registry.chain(registry.asset(route.destination_asset_id).chain_id).family == "aleo"
        if deposit != to_aleo or withdrawal == to_aleo:
            raise CheckpointInvalidError("Wrong direction for private Hyperlane transfer")
        if format_decimal_amount(plan.amount_atomic, registry.asset(plan.source_asset_id).decimals) != plan.amount:
            raise CheckpointInvalidError("Inconsistent private Hyperlane amount")
    if (type(withdrawal) is not bool or deposit != (plan.commitment_hex is not None)
            or withdrawal != (plan.private_fee_bps is not None) or withdrawal != (plan.dispatch_microcredits is not None)
            or withdrawal != (plan.hook_payments is not None)
            or withdrawal != (plan.amount_out is not None) or route.environment != plan.environment):
        raise CheckpointInvalidError("Hyperlane quote bindings do not match the selected deployment")
    if deposit:
        recipient_bytes(plan)
        destination = registry.asset(route.destination_asset_id)
        if not 0 < parse_decimal_amount(plan.amount, destination.decimals) < 2**128:
            raise InvalidAmountError("Private claim must fit a positive u128")
    if withdrawal:
        assert plan.private_fee_bps is not None
        _, net = net_amount(registry, route, plan.amount_atomic, plan.private_fee_bps)
        if (type(plan.dispatch_microcredits) is not int or not 0 <= plan.dispatch_microcredits < 2**64
                or not plan.hook_payments or len(plan.hook_payments) != 2
                or any(type(v) is not int or v < 0 for v in plan.hook_payments)
                or sum(plan.hook_payments) != plan.dispatch_microcredits
                or plan.amount_out != format_decimal_amount(net, registry.asset(route.destination_asset_id).decimals)):
            raise CheckpointInvalidError("Invalid private Hyperlane quote amounts")


def public_inputs(bridge: Any, plan: Plan, route: Route) -> list[str]:
    assert plan.dispatch_microcredits is not None
    assert plan.hook_payments
    base = bridge.hyperlane.build_transfer_remote_inputs(
        route, recipient=plan.recipient, amount_atomic=plan.amount_atomic,
        gas_payment_microcredits=max(plan.dispatch_microcredits, 1),
        decimals=(route.meta_int("aleoLocalDecimals"), route.meta_int("aleoRemoteDecimals")))
    allowances = dict(zip(_hooks(route), plan.hook_payments))
    slots = [f"{{ spender: {hook}, amount: {value}u64 }}" for hook, value in allowances.items()]
    slots.extend([f"{{ spender: {_ZERO}, amount: 0u64 }}"] * (4 - len(slots)))
    return [*base[:6], "[" + ", ".join(slots) + "]"]


_ZERO = "aleo1" + "q" * 52 + "3ljyzc"


def _hooks(route: Route) -> tuple[str, str]:
    custom = route.meta_str("aleoHook")
    effective = route.meta_str("aleoMailboxDefaultHook") if custom == _ZERO else custom
    return effective, route.meta_str("aleoMailboxRequiredHook")


def _payments(bridge: Any, route: Route) -> tuple[tuple[int, int], dict[str, int]]:
    from .hyperlane import parse_gas_config
    manager = route.meta_str("aleoHookManagerProgram")
    domain = route.meta_int("aleoDestinationDomain")
    hooks = _hooks(route)
    costs: dict[str, int] = {}
    config = dict(gas_overhead=0, gas_price=0, exchange_rate=0)
    limit = int(route.meta_str("aleoRemoteRouterGas")) or 50_000
    for hook in dict.fromkeys(hooks):
        kind = bridge.mapping_value(manager, "hooks", hook)
        if kind in ("0u8", "3u8"):
            costs[hook] = 0
            continue
        if kind != "4u8":
            raise ConfigurationError("Unsupported private Hyperlane dispatch hook")
        key = f"{{ igp: {hook}, destination: {domain}u32 }}"
        literal = bridge.mapping_value(manager, "destination_gas_configs", key)
        if not literal:
            raise ConfigurationError("Missing private Hyperlane gas configuration")
        config = parse_gas_config(literal)
        gas = limit + config["gas_overhead"]
        priced = gas * config["gas_price"]
        converted = priced * config["exchange_rate"]
        if max(*config.values(), gas, priced, converted) >= 2**128:
            raise ConfigurationError("Private Hyperlane gas calculation exceeds u128")
        costs[hook] = converted // 10**10
    payments = costs[hooks[0]], costs[hooks[1]]
    if sum(payments) >= 2**64:
        raise ConfigurationError("Private Hyperlane dispatch exceeds u64")
    return payments, dict(config, gas_limit=limit)


def quote_withdrawal(bridge: Any, route: Route, plan: Plan) -> PrivateHyperlaneQuote:
    route = reviewed_route(bridge.registry, route)
    program, _ = _deployment(bridge, route, deposit=False)
    read = bridge.mapping_value
    literal = read(program, route.meta_str("aleoPrivateTransferFeeMapping"), route.meta_str("aleoPrivateTransferFeeKey"))
    match = re.fullmatch(r"([0-9]+)u16", "0u16" if literal is None else literal.strip())
    if not match:
        raise ConfigurationError("Malformed private Hyperlane fee")
    bps = int(match[1])
    fee, received = net_amount(bridge.registry, route, plan.amount_atomic, bps)
    default, required = route.meta_str("aleoMailboxDefaultHook"), route.meta_str("aleoMailboxRequiredHook")
    if route.meta_str("aleoRouterProgram") != program:
        raise ConfigurationError("Private Hyperlane deployment mismatch")
    payments, gas = _payments(bridge, route)
    source = bridge.registry.asset(plan.source_asset_id)
    out = format_decimal_amount(received, bridge.registry.asset(plan.destination_asset_id).decimals)
    bound = replace(plan, private_fee_bps=bps, dispatch_microcredits=sum(payments), hook_payments=payments, amount_out=out)
    app, _, router, domain, *_ = public_inputs(bridge, bound, route)
    box = _compact(read(route.meta_str("aleoMailboxProgram"), "mailbox", "true") or "")
    if (_compact(read(program, "app_metadata", "true") or "") != _compact(app)
            or _compact(read(program, "remote_routers", domain) or "") != _compact(router)
            or f"default_hook:{default}" not in box or f"required_hook:{required}" not in box):
        raise ConfigurationError("Live private Hyperlane deployment differs from the registry")
    fees = (Fee("protocol", source.chain_id, source.id, format_decimal_amount(fee, source.decimals), False),
            Fee("dispatch", source.chain_id, source.chain_id + "/aleo",
                format_decimal_amount(sum(payments), 6), True))
    return PrivateHyperlaneQuote(gross_amount_atomic=plan.amount_atomic, protocol_fee_atomic=fee,
                              net_amount_atomic=plan.amount_atomic - fee, destination_amount_atomic=received,
                              kind="aleo-hyperlane", plan=bound, fees=fees, amount_out=out,
                              gas_limit=gas["gas_limit"], gas_overhead=gas["gas_overhead"],
                              gas_price=gas["gas_price"], exchange_rate=gas["exchange_rate"],
                              payment_microcredits=sum(payments))


def claimable(bridge: Any, route: Route, commitment: str) -> int | None:
    route = reviewed_route(bridge.registry, route)
    asset = PRIVATE_HYPERLANE_REGISTRY.asset(route.destination_asset_id)
    if (not asset.privacy or not asset.locator or route.environment != bridge.network or not route.active
            or not isinstance(commitment, str) or not re.fullmatch("[0-9a-f]{64}", commitment)):
        raise ConfigurationError("Expected a private inbound route and a 32-byte lowercase hex commitment")
    key = encoding.u128_pair_literal(encoding.bytes32_to_u128_limbs(bytes.fromhex(commitment)))
    value = bridge.mapping_value(asset.locator.value, route.meta_str("privateMintMapping"), key)
    if value is None:
        return None
    if not re.fullmatch(r"[0-9]+u128", value.strip()) or int(value.strip()[:-4]) >= 2**128:
        raise ConfigurationError("Invalid Hyperlane claimable balance")
    return int(value.strip()[:-4])


def _inputs(tx: Any, tx_id: str, program: str, function: str) -> list[dict]:
    if not isinstance(tx, dict) or tx.get("type") != "execute" or not tx_id or tx.get("id") != tx_id:
        return []
    execution = tx.get("execution")
    transitions = execution.get("transitions") if isinstance(execution, dict) else None
    if not isinstance(transitions, list) or not transitions or not all(isinstance(t, dict) for t in transitions):
        return []
    root = transitions[-1]
    calls = [t for t in transitions if t.get("program") == program and t.get("function") == function]
    inputs = root.get("inputs")
    if calls != [root] or not isinstance(inputs, list) or not all(isinstance(i, dict) for i in inputs):
        return []
    return inputs


def _matches_claim(tx: Any, tx_id: str, program: str, plan: Plan, *, prepared: bool = False) -> bool:
    inputs = _inputs(tx, tx_id, program, "claim_private")
    return (len(inputs) == 5 and inputs[0].get("type") == "public"
            and isinstance(inputs[0].get("value"), str) and _compact(inputs[0]["value"]) == _compact(_key(plan))
            and all(i.get("type") == "private" and (not prepared or i.get("value", "").startswith("ciphertext1"))
                    for i in inputs[1:]))


def _prepared(serialized: str) -> dict:
    try:
        tx = json.loads(serialized)
        for t in tx["execution"]["transitions"]:
            for field in [*t["inputs"], *t.get("outputs", [])]:
                if field.get("type") in ("record", "external_record", "private") and field.get("value") is not None:
                    if not field["value"].startswith(("record1", "ciphertext1")):
                        raise ValueError
        return tx
    except (ValueError, KeyError, TypeError, AttributeError):
        raise CheckpointInvalidError("Invalid encrypted Hyperlane transaction") from None


def validate_claim(serialized: str, tx_id: str, route: Route, plan: Plan) -> None:
    program = route.meta_str("aleoRouterProgram")
    if not _matches_claim(_prepared(serialized), tx_id, program, plan, prepared=True):
        raise CheckpointInvalidError("Prepared transaction does not match the reviewed private claim")


def claim_status(bridge: Any, plan: Plan, route: Route, receipt: Receipt) -> Receipt:
    """A matching accepted execution and an empty mapping are both required for finality."""
    from aleo.facade.errors import TransactionNotFound
    assert plan.commitment_hex is not None
    state = dict(receipt.protocol_state)
    saved = state.get("preparedDestinationTransaction")
    tx_id = receipt.destination_tx_id or (receipt.id if saved else None)
    if saved:
        validate_claim(saved, receipt.id, route, plan)
        if tx_id != receipt.id:
            raise CheckpointInvalidError("Conflicting private claim transaction identifiers")
    matched = False
    if tx_id:
        try:
            result = bridge.aleo.network.get_confirmed_transaction(tx_id)
        except TransactionNotFound:
            result = None
        if result is None and not saved:
            return receipt.replace(status=Status.DESTINATION_CONFIRMING, next_action=None)
        if result is not None:
            if result.get("status") not in ("accepted", "rejected"):
                return receipt.replace(status=Status.DESTINATION_CONFIRMING, next_action=None)
            matched = (result["status"] == "accepted" and result.get("type") == "execute"
                       and _matches_claim(result.get("transaction"), tx_id, route.meta_str("aleoRouterProgram"), plan))
            state.pop("preparedDestinationTransaction", None)
            saved = None
    remaining = claimable(bridge, route, plan.commitment_hex)
    if matched and remaining == 0:
        return receipt.replace(status=Status.COMPLETED, next_action=None, destination_tx_id=tx_id, protocol_state=state)
    if remaining is None and not tx_id and receipt.status != Status.DESTINATION_ACTION_REQUIRED:
        return receipt
    planned = parse_decimal_amount(plan.amount, bridge.registry.asset(plan.destination_asset_id).decimals)
    if saved and remaining and remaining < int(state.get("preparedClaimAmountAtomic", planned)):
        raise CheckpointInvalidError("Claimable amount fell below the prepared claim. Recover its transaction id")
    if matched and remaining:
        state["partialClaimTxId"] = tx_id
    if remaining and (matched or remaining >= planned or "partialClaimTxId" in state or saved):
        state["remainingClaimableAtomic"] = str(remaining)
        return receipt.replace(status=Status.DESTINATION_ACTION_REQUIRED, destination_tx_id=None, protocol_state=state,
                               next_action={"kind": CLAIM, "chainId": plan.destination_asset_id.split("/")[0]})
    return receipt.replace(status=Status.DESTINATION_CONFIRMING if matched or saved else Status.DELIVERY_PENDING,
                           destination_tx_id=tx_id if matched or saved else None, next_action=None, protocol_state=state)


def claim_call(bridge: Any, route: Route, plan: Plan, balance: int, nonce: str | None, proof: str | None) -> Any:
    program, _ = _deployment(bridge, route, deposit=True)
    if not isinstance(nonce, str) or not re.fullmatch(r"[1-9][0-9]*scalar", nonce):
        raise ConfigurationError("Supply the original nonzero secret_nonce to claim")
    try:
        commitment = private_mint.derive_address_commitment(plan.recipient, nonce, bridge.network)
    except Exception:
        raise ConfigurationError("Invalid private claim opening") from None
    if commitment != plan.commitment_hex:
        raise ConfigurationError("The supplied opening does not match the private Hyperlane deposit")
    amount = parse_decimal_amount(plan.amount, bridge.registry.asset(plan.destination_asset_id).decimals)
    if proof is not None and not proof.strip():
        raise ConfigurationError("Empty private Hyperlane recipient proof")
    proof = proof or bridge.freezelist.exclusion_proof(plan.recipient, FREEZELIST)
    return bridge._call(program, "claim_private", [_key(plan), f"{min(amount, balance)}u128", plan.recipient,
                                                    nonce, proof], lambda tx_id, _: tx_id)


def recheck(bridge: Any, route: Route, plan: Plan) -> None:
    if quote_withdrawal(bridge, route, plan).plan != plan:
        raise ConfigurationError("Private Hyperlane fees changed. Review a fresh quote")


def withdrawal_call(bridge: Any, route: Route, plan: Plan, record: str | None, dispatch: str | None,
                    proof: str | None, fee_record: Any = None) -> Any:
    from .privacy import record_amount
    from .types import DispatchReceipt
    recheck(bridge, route, plan)
    owner = bridge.aleo_address()
    program = route.meta_str("aleoRouterProgram")
    asset = PRIVATE_HYPERLANE_REGISTRY.asset(plan.source_asset_id)
    assert asset.privacy and plan.dispatch_microcredits is not None
    token = record or bridge.privacy.select_record(asset.privacy.program, plan.amount_atomic)
    if not dispatch:
        rows = bridge.aleo.records.find(None, program="credits.aleo", record="credits")
        candidates = []
        for row in rows:
            raw = row.get("record_plaintext") if isinstance(row, dict) else getattr(row, "record_plaintext", None)
            value = re.search(r"\bmicrocredits:\s*(\d+)u64", raw or "")
            if value and int(value[1]) >= plan.dispatch_microcredits and raw != str(fee_record):
                candidates.append((int(value[1]), raw))
        if not candidates:
            raise ConfigurationError("Supply a funded private dispatch_record")
        dispatch = min(candidates)[1]
    if not isinstance(dispatch, str):
        raise ConfigurationError("Missing private dispatch credits")
    credits = re.search(r"\bmicrocredits:\s*(\d+)u64", dispatch)
    if (not credits or int(credits[1]) < plan.dispatch_microcredits or (record_amount(token) or 0) < plan.amount_atomic
            or any(f"owner:{owner}.private" not in _compact(r) for r in (token, dispatch))):
        raise ConfigurationError("Private transfer requires funded token and dispatch records owned by the signer")
    records = [token, dispatch] + ([str(fee_record)] if fee_record is not None else [])
    nonces = [re.search(r"\b_nonce:\s*(\d+group)\b", text) for text in records]
    if len({match[1] for match in nonces if match}) != len(records):
        raise ConfigurationError("Token, dispatch and execution fee records must have distinct nonces")
    if proof is not None and not proof.strip():
        raise ConfigurationError("Empty private Hyperlane signer proof")
    proof = proof or bridge.freezelist.exclusion_proof(owner, FREEZELIST)
    inputs = [token, dispatch, *public_inputs(bridge, plan, route), proof, f"{plan.private_fee_bps}u16"]
    recheck(bridge, route, plan)

    def build(tx_id: str, _: list[str]) -> DispatchReceipt:
        receipt = Receipt(tx_id, "hyperlane", Status.SOURCE_CONFIRMING, source_tx_id=tx_id,
                          protocol_state={"routeId": route.id, "sourceProgram": program,
                                          "sourceFunction": "transfer_remote_private"})
        return DispatchReceipt(transaction_id=tx_id, route_id=route.id, message_id=None,
                               amount_atomic=plan.amount_atomic, receipt=receipt)

    return bridge._call(program, "transfer_remote_private", inputs, build)


def validate_withdrawal(bridge: Any, plan: Plan, serialized: str, tx_id: str) -> None:
    route = reviewed_route(bridge.registry, bridge.registry.route(plan.route_id))
    tx = _prepared(serialized)
    inputs = _inputs(tx, tx_id, route.meta_str("aleoRouterProgram"), "transfer_remote_private")
    expected = public_inputs(bridge, plan, route)
    if (len(inputs) != 11 or inputs[9].get("type") != "private"
            or any(inputs[i].get("type") not in ("record", "external_record") for i in (0, 1))):
        raise CheckpointInvalidError("Expected a private Hyperlane withdrawal")
    for i, literal in [*enumerate(expected, 2), (10, f"{plan.private_fee_bps}u16")]:
        if inputs[i].get("type") != "public" or _compact(inputs[i].get("value", "")) != _compact(literal):
            raise CheckpointInvalidError("Private withdrawal public inputs differ from the reviewed quote")
    ids = [inputs[i].get("id") for i in (0, 1)]
    fee = (tx.get("fee") or {}).get("transition") or {}
    if fee.get("function") == "fee_private":
        ids.append(fee["inputs"][0].get("id"))
    if not all(ids) or len(set(ids)) != len(ids):
        raise CheckpointInvalidError("Expected distinct record serial numbers")
    recheck(bridge, route, plan)


class PrivateHyperlaneSubmissionError(ConfigurationError):
    """The transaction may have been broadcast. Recover from the attached checkpoint."""

    def __init__(self, checkpoint: Any) -> None:
        super().__init__("Private Hyperlane submission needs recovery. Inspect the attached checkpoint")
        self.checkpoint = checkpoint
