"""Private Hyperlane plan bindings, contract checks, transaction evidence, and lifecycle orchestration."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Callable

from . import encoding, private_mint
from .checkpoint import Checkpoint, create_checkpoint
from .errors import CheckpointInvalidError, ConfigurationError, InvalidAmountError, NotResumableError
from .registry import Registry, Route
from .types import Fee, Plan, PrivateHyperlaneQuote, Progress, Receipt, Status, to_progress
from .units import format_decimal_amount, parse_decimal_amount

FREEZELIST = "shield_arc22_freezelist.aleo"
CLAIM = "hyperlane-private-claim"
_ZERO = "aleo1" + "q" * 52 + "3ljyzc"
_PROGRAM_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*\.aleo$")
_IDENT_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")
_FIELD_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_U64_RE = re.compile(r"^(\d+)u64$")
_U128_RE = re.compile(r"^(\d+)u128$")
_NONCE_RE = re.compile(r"^(\d+group)\.(public|private)$")
_GAS_KEYS = ("gas_overhead", "exchange_rate", "gas_price")


def inbound(plan: Plan) -> bool:
    return plan.protocol == "hyperlane" and plan.mint_mode == "private"


def _compact(value: str) -> str:
    return "".join(value.split())


def _parse_aleo_struct(literal: str, label: str = "Aleo struct") -> dict[str, str]:
    """Parse a top-level Aleo struct/record literal into ``{key: compacted_value}`` without duplicate keys."""
    if not isinstance(literal, str):
        raise ConfigurationError(f"Malformed {label}")
    text = literal.strip()
    if len(text) < 2 or not (text.startswith("{") and text.endswith("}")):
        raise ConfigurationError(f"Malformed {label}")
    body = text[1:-1].strip()
    if not body:
        return {}
    fields: dict[str, str] = {}
    depth = 0
    start = 0
    parts: list[str] = []
    for idx, ch in enumerate(body):
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if depth < 0:
                raise ConfigurationError(f"Malformed {label}")
        elif ch == "," and depth == 0:
            parts.append(body[start:idx])
            start = idx + 1
    if depth != 0:
        raise ConfigurationError(f"Malformed {label}")
    parts.append(body[start:])
    for part in parts:
        entry = part.strip()
        if not entry or ":" not in entry:
            raise ConfigurationError(f"Malformed {label}")
        key, raw_val = entry.split(":", 1)
        key = key.strip()
        val = _compact(raw_val)
        if not _FIELD_KEY_RE.fullmatch(key) or not val or key in fields:
            raise ConfigurationError(f"Malformed {label}")
        fields[key] = val
    return fields


def _parse_gas_config_strict(literal: str) -> dict[str, int]:
    """Parse a ``destination_gas_configs`` struct strictly: exact keys, no duplicates, u128 bounds."""
    fields = _parse_aleo_struct(literal, "private Hyperlane gas configuration")
    out: dict[str, int] = {}
    for key in _GAS_KEYS:
        raw = fields.get(key)
        match = _U128_RE.fullmatch(raw) if raw is not None else None
        if not match:
            raise ConfigurationError(f"Invalid private Hyperlane gas configuration field {key}")
        value = int(match[1])
        if value >= 2**128:
            raise ConfigurationError(f"Private Hyperlane gas configuration {key} exceeds u128")
        out[key] = value
    return out


def _parse_record(plaintext: Any, *, field: str, minimum: int, owner: str | None) -> tuple[str, int]:
    """Validate Aleo record plaintext funding, ownership, bounds, and unbound status without echoing it."""
    width = 128 if field == "amount" else 64
    label = "token" if field == "amount" else "credits"
    try:
        if not isinstance(plaintext, str):
            raise ValueError
        fields = _parse_aleo_struct(plaintext, "record")
        if owner is not None and fields.get("owner") != f"{owner}.private":
            raise ValueError
        if (fields.get("recipient_bound") or "").startswith("true."):
            raise ValueError
        amount_raw = fields.get(field)
        match = re.fullmatch(rf"(\d+)u{width}\.(private|public)", amount_raw or "")
        if not match:
            raise ValueError
        value = int(match[1])
        if value < minimum or value >= 2**width:
            raise ValueError
        nonce_match = _NONCE_RE.fullmatch(fields.get("_nonce") or "")
        if not nonce_match:
            raise ValueError
        return nonce_match[1], value
    except (ValueError, ConfigurationError):
        raise ConfigurationError(
            f"Private Hyperlane {label} record is malformed, underfunded, bound, or owned by another account"
        ) from None


def private_mint_metadata(registry: Registry, route: Route) -> dict[str, str]:
    """Validate reviewed inbound private-claim metadata directly on *registry*/*route*."""
    m = route.metadata
    src_chain = registry.chain(registry.asset(route.source_asset_id).chain_id)
    dst_asset = registry.asset(route.destination_asset_id)
    dst_chain = registry.chain(dst_asset.chain_id)
    program = m.get("privateMintProgram")
    mapping = m.get("privateMintMapping")
    freezelist = m.get("privateMintFreezelistProgram")
    commit = m.get("privateMintCommit")
    dest_router = m.get("destinationRouter")
    mailbox = m.get("aleoMailboxProgram")
    if (route.protocol != "hyperlane" or not route.active
            or dst_chain.family != "aleo" or src_chain.family not in ("evm", "solana")
            or m.get("privateMintEncoding") != "address_commitment_v1"
            or m.get("privateMintAbi") != "claim_private_v1"
            or not isinstance(program, str) or not _PROGRAM_RE.fullmatch(program)
            or not isinstance(mapping, str) or not _IDENT_RE.fullmatch(mapping)
            or not isinstance(freezelist, str) or not _PROGRAM_RE.fullmatch(freezelist)
            or not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit)
            or not isinstance(dest_router, str) or dest_router.split("/")[0] != program
            or not isinstance(mailbox, str) or not _PROGRAM_RE.fullmatch(mailbox)
            or not dst_asset.privacy or not dst_asset.locator or dst_asset.locator.value != program):
        raise ConfigurationError(f"Hyperlane route lacks reviewed private claim metadata: {route.id}")
    return {"program": program, "mapping": mapping, "freezelist": freezelist,
            "mailbox": mailbox, "token": dst_asset.privacy.program}


def private_transfer_metadata(registry: Registry, route: Route) -> dict[str, str]:
    """Validate reviewed outbound private-transfer metadata directly on *registry*/*route*."""
    m = route.metadata
    src_asset = registry.asset(route.source_asset_id)
    src_chain = registry.chain(src_asset.chain_id)
    dst_chain = registry.chain(registry.asset(route.destination_asset_id).chain_id)
    program = m.get("aleoRouterProgram")
    commit = m.get("aleoPrivateTransferCommit")
    fee_mapping = m.get("aleoPrivateTransferFeeMapping")
    fee_key = m.get("aleoPrivateTransferFeeKey")
    token = m.get("aleoPrivateTransferTokenProgram")
    freezelist = m.get("aleoPrivateTransferFreezelistProgram")
    mailbox = m.get("aleoMailboxProgram")
    pause_mapping = m.get("aleoPrivateTransferPauseMapping")
    pause_key = m.get("aleoPrivateTransferPauseKey")
    if (route.protocol != "hyperlane" or not route.active
            or src_chain.family != "aleo" or dst_chain.family not in ("evm", "solana")
            or m.get("aleoPlaceholderConfiguration") is True
            or m.get("aleoPrivateTransferExecutionVerified") is not True
            or m.get("aleoPrivateTransferAbi") != "transfer_remote_private_v1"
            or not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit)
            or not isinstance(fee_mapping, str) or not _IDENT_RE.fullmatch(fee_mapping)
            or fee_key not in ("true", "false")
            or not isinstance(token, str) or not _PROGRAM_RE.fullmatch(token) or token == "credits.aleo"
            or not src_asset.privacy or src_asset.privacy.program != token
            or not src_asset.locator or not isinstance(program, str) or src_asset.locator.value != program
            or not isinstance(freezelist, str) or not _PROGRAM_RE.fullmatch(freezelist)
            or not isinstance(mailbox, str) or not _PROGRAM_RE.fullmatch(mailbox)
            or not isinstance(pause_mapping, str) or not _IDENT_RE.fullmatch(pause_mapping)
            or pause_key not in ("true", "false")):
        raise ConfigurationError(f"Hyperlane route lacks reviewed private withdrawal metadata: {route.id}")
    return {"program": program, "token": token, "freezelist": freezelist, "mailbox": mailbox,
            "fee_mapping": fee_mapping, "fee_key": str(fee_key),
            "pause_mapping": pause_mapping, "pause_key": str(pause_key)}


def _deployment(bridge: Any, route: Route, *, deposit: bool) -> dict[str, str]:
    meta = (private_mint_metadata(bridge.registry, route) if deposit
            else private_transfer_metadata(bridge.registry, route))
    if route.environment != bridge.network:
        raise ConfigurationError("Private Hyperlane route environment does not match the Aleo client network")
    program, token, freezelist = meta["program"], meta["token"], meta["freezelist"]
    source = bridge.program(program).source
    function = "claim_private" if deposit else "transfer_remote_private"
    body = re.search(rf"(?m)^function {function}:\s*((?:input r\d+ as [^\n]+\s*)+)", source)
    inputs = re.findall(r"input r\d+ as (.+);", body[1]) if body else []
    proof = rf"\[{re.escape(freezelist)}/MerkleProof\w*; 2(?:u32)?\]\.private"
    pair = r"\[u128; 2(?:u32)?\]\.public"
    expected = ([pair, r"u128\.private", r"address\.private", r"scalar\.private", proof] if deposit else
                [re.escape(token) + r"/Token\.record", r"credits\.aleo/credits\.record", r"Metadata\.public",
                 r"\w+\.aleo/MailboxState\.public", r"RemoteRouter\.public", r"u32\.public", pair,
                 r"u128\.public", r"\[\w+\.aleo/CreditAllowance; 4(?:u32)?\]\.public", proof, r"u16\.public"])
    mapping = (f"mapping{meta['mapping']}:keyas[u128;2u32].public;valueasu128.public;" if deposit else
               f"mapping{meta['fee_mapping']}:keyasboolean.public;valueasu16.public;")
    pause_mapping = "bridge_pause" if deposit else meta["pause_mapping"]
    pause_key = "true" if deposit else meta["pause_key"]
    declarations = _compact(source.split("function ", 1)[0]).replace(";2]", ";2u32]")
    if (len(inputs) != len(expected) or not all(re.fullmatch(p, i) for p, i in zip(expected, inputs))
            or mapping not in declarations or f"import {token};" not in source
            or f"mapping{pause_mapping}:keyasboolean.public;valueas[boolean;2u32].public;" not in declarations):
        raise ConfigurationError(f"{program} has no supported {function} deployment")
    pause = bridge.mapping_value(program, pause_mapping, pause_key)
    if pause is not None:
        flags = re.fullmatch(r"\[(true|false),(true|false)\]", _compact(pause))
        if not flags or flags[1 if deposit else 2] != "false":
            raise ConfigurationError("Private Hyperlane direction is paused or pause state is invalid")
    return meta


def recipient_bytes(plan: Plan) -> bytes:
    if not inbound(plan):
        if plan.commitment_hex is not None:
            raise ConfigurationError("Unexpected Hyperlane commitment on a public route")
        return encoding.aleo_address_to_bytes32(plan.recipient)
    if not isinstance(plan.commitment_hex, str) or not _HEX64_RE.fullmatch(plan.commitment_hex):
        raise ConfigurationError("A private deposit requires a quoted commitment")
    encoding.aleo_address_to_bytes32(plan.recipient)
    return bytes.fromhex(plan.commitment_hex)


def _key(plan: Plan) -> str:
    return encoding.u128_pair_literal(encoding.bytes32_to_u128_limbs(recipient_bytes(plan)))


def bind_deposit(bridge: Any, route: Route, plan: Plan) -> None:
    """Refuse any previously observed identity, even a fully claimed one."""
    if not inbound(plan) or not plan.commitment_hex:
        raise ConfigurationError("Expected a private Hyperlane deposit")
    meta = _deployment(bridge, route, deposit=True)
    if _read_claimable(bridge, meta["program"], meta["mapping"], plan.commitment_hex) is not None:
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


def _hooks(route: Route) -> tuple[str, str]:
    custom = route.meta_str("aleoHook")
    effective = route.meta_str("aleoMailboxDefaultHook") if custom == _ZERO else custom
    return effective, route.meta_str("aleoMailboxRequiredHook")


def validate_plan(registry: Registry, route: Route, plan: Plan, *, require_quoted: bool = True) -> None:
    deposit = inbound(plan)
    withdrawal = plan.private_transfer
    if type(withdrawal) is not bool or deposit != (plan.commitment_hex is not None) or route.environment != plan.environment:
        raise CheckpointInvalidError("Hyperlane quote bindings do not match the selected deployment")
    quote_fields = (plan.private_fee_bps, plan.dispatch_microcredits, plan.hook_payments, plan.amount_out)
    has_any_quote = any(v is not None for v in quote_fields)
    has_all_quote = all(v is not None for v in quote_fields)
    if not withdrawal:
        if has_any_quote:
            raise CheckpointInvalidError("Hyperlane quote bindings do not match the selected deployment")
    else:
        if has_any_quote != has_all_quote or (require_quoted and not has_all_quote):
            raise CheckpointInvalidError("Hyperlane quote bindings do not match the selected deployment")
    if deposit or withdrawal:
        to_aleo = registry.chain(registry.asset(route.destination_asset_id).chain_id).family == "aleo"
        if deposit != to_aleo or withdrawal == to_aleo:
            raise CheckpointInvalidError("Wrong direction for private Hyperlane transfer")
        if format_decimal_amount(plan.amount_atomic, registry.asset(plan.source_asset_id).decimals) != plan.amount:
            raise CheckpointInvalidError("Inconsistent private Hyperlane amount")
        if deposit:
            private_mint_metadata(registry, route)
        else:
            private_transfer_metadata(registry, route)
    if deposit:
        recipient_bytes(plan)
        destination = registry.asset(route.destination_asset_id)
        if not 0 < parse_decimal_amount(plan.amount, destination.decimals) < 2**128:
            raise InvalidAmountError("Private claim must fit a positive u128")
    if withdrawal and has_all_quote:
        assert plan.private_fee_bps is not None
        _, net = net_amount(registry, route, plan.amount_atomic, plan.private_fee_bps)
        hooks = _hooks(route)
        if (type(plan.dispatch_microcredits) is not int or not 0 <= plan.dispatch_microcredits < 2**64
                or not plan.hook_payments or len(plan.hook_payments) != 2
                or any(type(v) is not int or v < 0 for v in plan.hook_payments)
                or (hooks[0] == hooks[1] and plan.hook_payments[0] != plan.hook_payments[1])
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
    hooks = _hooks(route)
    if hooks[0] == hooks[1] and plan.hook_payments[0] != plan.hook_payments[1]:
        raise CheckpointInvalidError("Repeated Hyperlane dispatch hook must carry identical payments")
    allowances = dict(zip(hooks, plan.hook_payments))
    slots = [f"{{ spender: {hook}, amount: {value}u64 }}" for hook, value in allowances.items()]
    slots.extend([f"{{ spender: {_ZERO}, amount: 0u64 }}"] * (4 - len(slots)))
    return [*base[:6], "[" + ", ".join(slots) + "]"]


def _payments(bridge: Any, route: Route) -> tuple[tuple[int, int], dict[str, int]]:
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
        config = _parse_gas_config_strict(literal)
        gas = limit + config["gas_overhead"]
        priced = gas * config["gas_price"]
        converted = priced * config["exchange_rate"]
        if max(gas, priced, converted) >= 2**128:
            raise ConfigurationError("Private Hyperlane gas calculation exceeds u128")
        payment = converted // 10**10
        if payment >= 2**64:
            raise ConfigurationError("Private Hyperlane dispatch hook payment exceeds u64")
        costs[hook] = payment
    payments = costs[hooks[0]], costs[hooks[1]]
    if sum(payments) >= 2**64:
        raise ConfigurationError("Private Hyperlane dispatch exceeds u64")
    return payments, dict(config, gas_limit=limit)


def quote_withdrawal(bridge: Any, route: Route, plan: Plan) -> PrivateHyperlaneQuote:
    meta = _deployment(bridge, route, deposit=False)
    program = meta["program"]
    read = bridge.mapping_value
    literal = read(program, meta["fee_mapping"], meta["fee_key"])
    match = re.fullmatch(r"([0-9]+)u16", "0u16" if literal is None else literal.strip())
    if not match:
        raise ConfigurationError("Malformed private Hyperlane fee")
    bps = int(match[1])
    fee, received = net_amount(bridge.registry, route, plan.amount_atomic, bps)
    default, required = route.meta_str("aleoMailboxDefaultHook"), route.meta_str("aleoMailboxRequiredHook")
    payments, gas = _payments(bridge, route)
    source = bridge.registry.asset(plan.source_asset_id)
    out = format_decimal_amount(received, bridge.registry.asset(plan.destination_asset_id).decimals)
    bound = replace(plan, private_fee_bps=bps, dispatch_microcredits=sum(payments), hook_payments=payments, amount_out=out)
    app, _, router, domain, *_ = public_inputs(bridge, bound, route)
    live_app = read(program, "app_metadata", "true")
    live_router = read(program, "remote_routers", domain)
    live_box = read(meta["mailbox"], "mailbox", "true")
    if live_app is None or live_router is None or live_box is None:
        raise ConfigurationError("Missing live private Hyperlane route configuration")
    try:
        parsed_app = _parse_aleo_struct(live_app, "app_metadata")
        parsed_router = _parse_aleo_struct(live_router, "remote_routers")
        parsed_box = _parse_aleo_struct(live_box, "mailbox")
    except ConfigurationError as exc:
        raise ConfigurationError("Live private Hyperlane deployment differs from the registry") from exc
    if (parsed_app != _parse_aleo_struct(app)
            or parsed_router != _parse_aleo_struct(router)
            or parsed_box.get("default_hook") != default
            or parsed_box.get("required_hook") != required):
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


def _read_claimable(bridge: Any, program: str, mapping: str, commitment: str) -> int | None:
    if not isinstance(commitment, str) or not _HEX64_RE.fullmatch(commitment):
        raise ConfigurationError("Expected a 32-byte lowercase hex commitment")
    key = encoding.u128_pair_literal(encoding.bytes32_to_u128_limbs(bytes.fromhex(commitment)))
    value = bridge.mapping_value(program, mapping, key)
    if value is None:
        return None
    match = _U128_RE.fullmatch(value.strip())
    if not match or int(match[1]) >= 2**128:
        raise ConfigurationError("Invalid Hyperlane claimable balance")
    return int(match[1])


def claimable(bridge: Any, route: Route, commitment: str) -> int | None:
    meta = private_mint_metadata(bridge.registry, route)
    if route.environment != bridge.network:
        raise ConfigurationError("Expected an inbound private route on the client network")
    return _read_claimable(bridge, meta["program"], meta["mapping"], commitment)


def _tx_lookup(bridge: Any, tx_id: str) -> tuple[str, dict[str, Any] | None]:
    """Return ``("confirmed", envelope)``, ``("pending", None)``, or ``("not_found", None)``."""
    from aleo.facade.errors import TransactionNotFound
    try:
        confirmed = bridge.aleo.network.get_confirmed_transaction(tx_id)
    except TransactionNotFound:
        confirmed = None
    if isinstance(confirmed, dict):
        return "confirmed", confirmed
    get_tx = getattr(bridge.aleo.network, "get_transaction", None)
    if callable(get_tx):
        try:
            unconfirmed = get_tx(tx_id)
        except TransactionNotFound:
            unconfirmed = None
        if unconfirmed is not None:
            return "pending", None
    return "not_found", None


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
            and all(i.get("type") == "private"
                    and (not prepared or (isinstance(i.get("value"), str) and i["value"].startswith("ciphertext1")))
                    for i in inputs[1:]))


def _check_transition_encrypted(transition: Any) -> None:
    if not isinstance(transition, dict):
        raise ValueError
    inputs = transition.get("inputs")
    outputs = transition.get("outputs", [])
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise ValueError
    for field in [*inputs, *outputs]:
        if not isinstance(field, dict):
            raise ValueError
        if field.get("type") in ("record", "external_record", "private") and field.get("value") is not None:
            if not isinstance(field["value"], str) or not field["value"].startswith(("record1", "ciphertext1")):
                raise ValueError


def _prepared(serialized: str) -> dict:
    try:
        tx = json.loads(serialized)
        if not isinstance(tx, dict):
            raise ValueError
        transitions = tx["execution"]["transitions"]
        if not isinstance(transitions, list) or not transitions:
            raise ValueError
        for t in transitions:
            _check_transition_encrypted(t)
        fee = tx.get("fee")
        if isinstance(fee, dict) and fee.get("transition") is not None:
            _check_transition_encrypted(fee["transition"])
        return tx
    except (ValueError, KeyError, TypeError, AttributeError):
        raise CheckpointInvalidError("Invalid encrypted Hyperlane transaction") from None


def validate_claim(serialized: str, tx_id: str, route: Route, plan: Plan) -> None:
    program = route.meta_str("privateMintProgram")
    if not _matches_claim(_prepared(serialized), tx_id, program, plan, prepared=True):
        raise CheckpointInvalidError("Prepared transaction does not match the reviewed private claim")


def claim_status(bridge: Any, plan: Plan, route: Route, receipt: Receipt) -> Receipt:
    """A matching accepted execution and an empty mapping are both required for finality."""
    assert plan.commitment_hex is not None
    meta = private_mint_metadata(bridge.registry, route)
    state = dict(receipt.protocol_state)
    saved = state.get("preparedDestinationTransaction")
    tx_id = receipt.destination_tx_id or (receipt.id if saved else None)
    if saved:
        validate_claim(saved, receipt.id, route, plan)
        if tx_id != receipt.id:
            raise CheckpointInvalidError("Conflicting private claim transaction identifiers")
    matched = False
    if tx_id:
        tx_state, result = _tx_lookup(bridge, tx_id)
        if tx_state == "pending":
            return receipt.replace(status=Status.DESTINATION_CONFIRMING, destination_tx_id=tx_id, next_action=None)
        if tx_state == "not_found" and not saved:
            return receipt.replace(status=Status.DESTINATION_CONFIRMING, destination_tx_id=tx_id, next_action=None)
        if tx_state == "confirmed" and result is not None:
            if result.get("status") not in ("accepted", "rejected"):
                return receipt.replace(status=Status.DESTINATION_CONFIRMING, destination_tx_id=tx_id, next_action=None)
            matched = (result["status"] == "accepted" and result.get("type") == "execute"
                       and _matches_claim(result.get("transaction"), tx_id, meta["program"], plan))
            state.pop("preparedDestinationTransaction", None)
            state.pop("preparedClaimAmountAtomic", None)
            saved = None
    remaining = claimable(bridge, route, plan.commitment_hex)
    if matched and remaining == 0:
        state.pop("remainingClaimableAtomic", None)
        state.pop("partialClaimTxId", None)
        return receipt.replace(status=Status.COMPLETED, next_action=None, destination_tx_id=tx_id, protocol_state=state)
    if remaining is None and not tx_id and receipt.status != Status.DESTINATION_ACTION_REQUIRED:
        return receipt
    planned = parse_decimal_amount(plan.amount, bridge.registry.asset(plan.destination_asset_id).decimals)
    if saved and remaining:
        raw_prepared = state.get("preparedClaimAmountAtomic")
        if raw_prepared is not None:
            if not isinstance(raw_prepared, str) or not raw_prepared.isdigit():
                raise CheckpointInvalidError("Invalid preparedClaimAmountAtomic in private claim checkpoint")
            expected_prepared = int(raw_prepared)
        else:
            expected_prepared = planned
        if remaining < expected_prepared:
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
    meta = _deployment(bridge, route, deposit=True)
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
    proof = proof or bridge.freezelist.exclusion_proof(plan.recipient, meta["freezelist"])
    return bridge._call(meta["program"], "claim_private", [_key(plan), f"{min(amount, balance)}u128", plan.recipient,
                                                           nonce, proof], lambda tx_id, _: tx_id)


def recheck(bridge: Any, route: Route, plan: Plan) -> None:
    if quote_withdrawal(bridge, route, plan).plan != plan:
        raise ConfigurationError("Private Hyperlane fees changed. Review a fresh quote")


def _select_dispatch_record(bridge: Any, minimum: int, owner: str, excluded_nonce: str | None) -> str:
    account = getattr(bridge.aleo, "default_account", None)
    try:
        rows = bridge.aleo.records.find(account, program="credits.aleo", record="credits")
    except Exception as exc:
        if type(exc).__name__ != "UUIDError":
            raise
        raise ConfigurationError(
            f"The hosted record scanner has no registration for this account ({exc}). Register it explicitly "
            "or pass dispatch_record= yourself."
        ) from exc
    candidates: list[tuple[int, str]] = []
    for row in rows:
        raw = row.get("record_plaintext") if isinstance(row, dict) else getattr(row, "record_plaintext", None)
        if not isinstance(raw, str):
            continue
        try:
            nonce, value = _parse_record(raw, field="microcredits", minimum=minimum, owner=owner)
        except ConfigurationError:
            continue
        if excluded_nonce is not None and nonce == excluded_nonce:
            continue
        candidates.append((value, raw))
    if not candidates:
        raise ConfigurationError("Supply a funded private dispatch_record")
    return min(candidates)[1]


def withdrawal_call(bridge: Any, route: Route, plan: Plan, record: str | None, dispatch: str | None,
                    proof: str | None, fee_record: Any = None) -> Any:
    from .types import DispatchReceipt
    validate_plan(bridge.registry, route, plan, require_quoted=True)
    recheck(bridge, route, plan)
    owner = bridge.aleo_address()
    meta = private_transfer_metadata(bridge.registry, route)
    assert plan.dispatch_microcredits is not None
    fee_nonce: str | None = None
    if fee_record is not None:
        fee_nonce, _ = _parse_record(str(fee_record), field="microcredits", minimum=1, owner=owner)
    token = record or bridge.privacy.select_record(meta["token"], plan.amount_atomic)
    if dispatch is None:
        dispatch = _select_dispatch_record(bridge, plan.dispatch_microcredits, owner, fee_nonce)
    token_nonce, _ = _parse_record(token, field="amount", minimum=plan.amount_atomic, owner=owner)
    dispatch_nonce, _ = _parse_record(dispatch, field="microcredits", minimum=plan.dispatch_microcredits, owner=owner)
    nonces = [token_nonce, dispatch_nonce] + ([fee_nonce] if fee_nonce is not None else [])
    if len(set(nonces)) != len(nonces):
        raise ConfigurationError("Token, dispatch and execution fee records must have distinct nonces")
    if proof is not None and not proof.strip():
        raise ConfigurationError("Empty private Hyperlane signer proof")
    proof = proof or bridge.freezelist.exclusion_proof(owner, meta["freezelist"])
    inputs = [token, dispatch, *public_inputs(bridge, plan, route), proof, f"{plan.private_fee_bps}u16"]
    recheck(bridge, route, plan)

    def build(tx_id: str, _: list[str]) -> DispatchReceipt:
        receipt = Receipt(tx_id, "hyperlane", Status.SOURCE_CONFIRMING, source_tx_id=tx_id,
                          protocol_state={"routeId": route.id, "sourceProgram": meta["program"],
                                          "sourceFunction": "transfer_remote_private"})
        return DispatchReceipt(transaction_id=tx_id, route_id=route.id, message_id=None,
                               amount_atomic=plan.amount_atomic, receipt=receipt)

    return bridge._call(meta["program"], "transfer_remote_private", inputs, build)


def validate_withdrawal(bridge: Any, plan: Plan, serialized: str, tx_id: str, *,
                        expected_net: str | None = None, fee_record: Any = None) -> None:
    route = bridge.registry.route(plan.route_id)
    validate_plan(bridge.registry, route, plan, require_quoted=True)
    meta = private_transfer_metadata(bridge.registry, route)
    tx = _prepared(serialized)
    inputs = _inputs(tx, tx_id, meta["program"], "transfer_remote_private")
    expected = public_inputs(bridge, plan, route)
    if (len(inputs) != 11 or inputs[9].get("type") != "private"
            or any(inputs[i].get("type") not in ("record", "external_record") for i in (0, 1))):
        raise CheckpointInvalidError("Expected a private Hyperlane withdrawal")
    for i, literal in [*enumerate(expected, 2), (10, f"{plan.private_fee_bps}u16")]:
        val = inputs[i].get("value")
        if inputs[i].get("type") != "public" or not isinstance(val, str) or _compact(val) != _compact(literal):
            raise CheckpointInvalidError("Private withdrawal public inputs differ from the reviewed quote")
    ids = [inputs[i].get("id") for i in (0, 1)]
    fee = (tx.get("fee") or {}).get("transition") if isinstance(tx.get("fee"), dict) else None
    fee_fn = fee.get("function") if isinstance(fee, dict) else None
    if fee_record is not None and fee_fn != "fee_private":
        raise CheckpointInvalidError("Prepared transaction does not use the selected private execution fee")
    if fee_fn == "fee_private":
        assert isinstance(fee, dict)
        fee_inputs = fee.get("inputs")
        if not isinstance(fee_inputs, list) or len(fee_inputs) < 1 or not isinstance(fee_inputs[0], dict):
            raise CheckpointInvalidError("Malformed private fee transition inputs")
        ids.append(fee_inputs[0].get("id"))
        if fee_record is not None:
            _, fee_budget = _parse_record(str(fee_record), field="microcredits", minimum=1, owner=None)
            if len(fee_inputs) < 3 or any(not isinstance(fee_inputs[k], dict) for k in (1, 2)):
                raise CheckpointInvalidError("Malformed private fee transition amounts")
            fee_total = 0
            for k in (1, 2):
                m = _U64_RE.fullmatch((fee_inputs[k].get("value") or "").strip()) if isinstance(fee_inputs[k].get("value"), str) else None
                if not m:
                    raise CheckpointInvalidError("Malformed private fee transition amount")
                fee_total += int(m[1])
            if fee_total > fee_budget:
                raise CheckpointInvalidError("Private execution fee record does not cover the prepared fee")
    if not all(ids) or len(set(ids)) != len(ids):
        raise CheckpointInvalidError("Expected distinct record serial numbers")
    if expected_net is not None:
        assert plan.amount_out is not None
        net = parse_decimal_amount(plan.amount_out, bridge.registry.asset(plan.destination_asset_id).decimals)
        if not isinstance(expected_net, str) or expected_net != str(net):
            raise CheckpointInvalidError("Prepared private Hyperlane recovery is missing or mismatches net delivery verification")
    recheck(bridge, route, plan)


# ── Protocol-owned lifecycle orchestration (keeps lifecycle.py lean) ─────────

def private_receipt(cp: Checkpoint, resolved: Any) -> Receipt:
    """Offline reconstruction of a private inbound Hyperlane receipt (keeps partialClaimTxId in protocol_state)."""
    from .lifecycle import _apply_destination_overlay
    state: dict[str, Any] = {"routeId": resolved.route.id}
    destination = cp.destination or {}
    if isinstance(destination.get("partialClaimTxId"), str) and destination["partialClaimTxId"]:
        state["partialClaimTxId"] = destination["partialClaimTxId"]
    if destination.get("preparedTransaction") and isinstance(destination.get("preparedClaimAmountAtomic"), str):
        state["preparedClaimAmountAtomic"] = destination["preparedClaimAmountAtomic"]
    receipt = Receipt(cp.receipt_id, "hyperlane", Status.DELIVERY_PENDING,
                      source_tx_id=(cp.source or {}).get("transactionId"), protocol_state=state)
    return _apply_destination_overlay(resolved, cp, receipt)


def recover_private_claim(bridge: Any, plan: Plan, resolved: Any, cp: Checkpoint, *,
                          destination_tx_id: str | None = None) -> Receipt | None:
    """Observe a private inbound claim from Aleo state; return None to fall back to source recovery."""
    receipt = private_receipt(cp, resolved)
    if destination_tx_id:
        if receipt.destination_tx_id is not None and receipt.destination_tx_id != destination_tx_id:
            raise CheckpointInvalidError("Conflicting private Hyperlane claim identifiers")
        if receipt.protocol_state.get("preparedDestinationTransaction") and receipt.id != destination_tx_id:
            raise CheckpointInvalidError("Conflicting private Hyperlane claim identifiers")
        receipt = receipt.replace(status=Status.DESTINATION_CONFIRMING, destination_tx_id=destination_tx_id)
    observed = claim_status(bridge, plan, resolved.route, receipt)
    if observed is not receipt or cp.destination or destination_tx_id or not cp.source:
        return observed
    return None


def complete_private_claim(bridge: Any, plan: Plan, receipt: Receipt, route: Route, nonce: str | None,
                           proof: str | None, proving: str, on_checkpoint: Callable | None) -> Progress:
    from .lifecycle import _Emitter, _prepare_aleo, submit_serialized
    if receipt.status != Status.DESTINATION_ACTION_REQUIRED or (receipt.next_action or {}).get("kind") != CLAIM:
        raise NotResumableError("Expected an actionable private Hyperlane claim")
    _deployment(bridge, route, deposit=True)
    observed = claim_status(bridge, plan, route, receipt)
    if observed.status != Status.DESTINATION_ACTION_REQUIRED:
        return to_progress(plan, observed)
    state = dict(observed.protocol_state)
    balance = int(state.get("remainingClaimableAtomic", 0))
    if not balance or observed is receipt:
        raise NotResumableError("No private Hyperlane balance to claim")
    serialized = state.get("preparedDestinationTransaction")
    tx_id = observed.id
    if serialized:
        if receipt.protocol_state.get("remainingClaimableAtomic") not in (None, str(balance)):
            raise NotResumableError("Balance changed. Recover the saved claim before rebroadcast")
    else:
        call = claim_call(bridge, route, plan, balance, nonce, proof)
        prepared = _prepare_aleo(call, proving)
        serialized, tx_id = prepared.serialized, prepared.transaction_id
    validate_claim(serialized, tx_id, route, plan)
    emit = _Emitter(bridge, plan, on_checkpoint)
    emit.supersede(receipt.id)
    state.pop("partialClaimTxId", None)
    if not state.get("preparedDestinationTransaction"):
        state["preparedClaimAmountAtomic"] = str(min(balance, parse_decimal_amount(
            plan.amount, bridge.registry.asset(plan.destination_asset_id).decimals)))
    pending = observed.replace(id=tx_id, protocol_state={**state, "preparedDestinationTransaction": serialized})
    emit(pending)
    try:
        submit_serialized(bridge, serialized, tx_id)
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, pending, bridge.registry)) from exc
    submitted = pending.replace(status=Status.DESTINATION_CONFIRMING, next_action=None, destination_tx_id=tx_id)
    try:
        emit(submitted)
        emit.finalize()
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, submitted, bridge.registry)) from exc
    return to_progress(plan, submitted)


def execute_private_withdrawal(bridge: Any, plan: Plan, resolved: Any, *, mode: str | None,
                               gas_payment_microcredits: int | None, record: str | None,
                               dispatch_record: str | None, merkle_proof: str | None,
                               fee_record: Any, proving: str, emit: Any) -> Progress:
    from .lifecycle import _prepare_aleo, _read_destination_balance
    if mode not in (None, "private") or gas_payment_microcredits is not None:
        raise ConfigurationError("Private Hyperlane execution requires the exact quoted dispatch fee and mode")
    validate_plan(bridge.registry, resolved.route, plan, require_quoted=True)
    call = withdrawal_call(bridge, resolved.route, plan, record, dispatch_record, merkle_proof, fee_record)
    assert plan.amount_out is not None
    net = parse_decimal_amount(plan.amount_out, resolved.destination_asset.decimals)
    before = _read_destination_balance(bridge, plan, resolved)
    if before is None:
        raise ConfigurationError(
            f"Private Hyperlane execution requires a configured destination balance reader for {resolved.destination_chain.id} "
            "for recoverable net delivery verification"
        )
    verification = {"destinationBalanceBeforeAtomic": str(before), "expectedDestinationIncreaseAtomic": str(net)}
    prepared = _prepare_aleo(call, proving, fee_record)
    validate_withdrawal(bridge, plan, prepared.serialized, prepared.transaction_id,
                        expected_net=str(net), fee_record=fee_record)
    pending = Receipt(id=prepared.transaction_id, protocol=plan.protocol, status=Status.SOURCE_SUBMISSION_PENDING,
                      protocol_state={"routeId": plan.route_id, "preparedTransaction": prepared.serialized,
                                      **verification})
    emit(pending)
    recheck(bridge, resolved.route, plan)
    try:
        result = call.submit_prepared(prepared, wait=False)
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, pending, bridge.registry)) from exc
    submitted = result.receipt.replace(
        id=prepared.transaction_id, status=Status.SOURCE_CONFIRMING, source_tx_id=prepared.transaction_id,
        protocol_state={**result.receipt.protocol_state, "routeId": plan.route_id, **verification})
    try:
        emit(submitted)
        emit.finalize()
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, submitted, bridge.registry)) from exc
    return to_progress(plan, submitted)


def recover_prepared_withdrawal(bridge: Any, plan: Plan, receipt: Receipt) -> Receipt:
    """If a prepared private withdrawal already reached the node, observe it instead of blocking on resume."""
    from .lifecycle import get_status
    tx_state, _ = _tx_lookup(bridge, receipt.id)
    if tx_state == "not_found":
        return receipt
    state = {k: v for k, v in receipt.protocol_state.items() if k != "preparedTransaction"}
    submitted = Receipt(id=receipt.id, protocol=plan.protocol, status=Status.SOURCE_CONFIRMING,
                        source_tx_id=receipt.id, protocol_state=state)
    return get_status(bridge, plan, submitted)


def resume_private_withdrawal(bridge: Any, plan: Plan, receipt: Receipt, *, serialized: str, tx_id: str,
                              emit: Any) -> Progress:
    from .lifecycle import get_status, submit_serialized
    state = receipt.protocol_state
    new_state: dict[str, Any] = {"routeId": plan.route_id}
    for key in ("destinationBalanceBeforeAtomic", "expectedDestinationIncreaseAtomic"):
        if isinstance(state.get(key), str):
            new_state[key] = state[key]
    tx_state, _ = _tx_lookup(bridge, tx_id)
    if tx_state != "not_found":
        submitted = Receipt(id=tx_id, protocol=plan.protocol, status=Status.SOURCE_CONFIRMING,
                            source_tx_id=tx_id, protocol_state=new_state)
        observed = get_status(bridge, plan, submitted)
        try:
            emit(observed)
            emit.finalize()
        except Exception as exc:
            raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, observed, bridge.registry)) from exc
        return to_progress(plan, observed)
    expected_net = new_state.get("expectedDestinationIncreaseAtomic")
    if expected_net is None or "destinationBalanceBeforeAtomic" not in new_state:
        raise CheckpointInvalidError("Prepared private Hyperlane recovery is missing net delivery verification")
    validate_withdrawal(bridge, plan, serialized, tx_id, expected_net=expected_net)
    try:
        submit_serialized(bridge, serialized, tx_id)
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, receipt, bridge.registry)) from exc
    submitted = Receipt(id=tx_id, protocol=plan.protocol, status=Status.SOURCE_CONFIRMING,
                        source_tx_id=tx_id, protocol_state=new_state)
    try:
        emit(submitted)
        emit.finalize()
    except Exception as exc:
        raise PrivateHyperlaneSubmissionError(create_checkpoint(plan, submitted, bridge.registry)) from exc
    return to_progress(plan, submitted)


class PrivateHyperlaneSubmissionError(ConfigurationError):
    """The transaction may have been broadcast. Recover from the attached checkpoint."""

    def __init__(self, checkpoint: Any) -> None:
        super().__init__("Private Hyperlane submission needs recovery. Inspect the attached checkpoint")
        self.checkpoint = checkpoint
