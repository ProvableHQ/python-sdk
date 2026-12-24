"""Aleo-origin Hyperlane warp routes (port of veil protocols/hyperlane/aleo.ts and utils/hyperlaneDelivery.ts).

Seven-input ``transfer_remote`` with allowance slot 0 = live IGP payment; IGP quote from
``hyp_hook_manager.aleo/destination_gas_configs``; delivery read from ``hyp_mailbox.aleo/deliveries``.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Callable

from . import encoding as enc
from ._calls import AleoCall
from .errors import (AmbiguousRouteError, ConfigurationError, InvalidAmountError, InvalidRecipientError,
                     RouteNotFoundError, RouteUnavailableError, UnsupportedRouteError)
from .registry import Asset, Route
from .types import DispatchReceipt, GasQuote, Receipt, Status
from .units import format_decimal_amount, parse_decimal_amount, resolve_amount

if TYPE_CHECKING:  # pragma: no cover
    from .client import Bridge
    from .types import Plan

MAX_U64 = (1 << 64) - 1
GAS_QUOTE_SCALE = 10_000_000_000          # fixed by hyp_hook_manager.aleo post_dispatch
ZERO_GAS_LIMIT_FALLBACK = 50_000
_GAS_FIELDS = ("gas_overhead", "exchange_rate", "gas_price")
_GAS_FIELD_RE = re.compile(r"\b(gas_overhead|exchange_rate|gas_price)\s*:\s*(\d+)u128")


def parse_gas_config(literal: str) -> dict[str, int]:
    """``{ gas_overhead: 159337u128, exchange_rate: 402u128, gas_price: 1000000000u128 }`` → ints."""
    found = {m.group(1): int(m.group(2)) for m in _GAS_FIELD_RE.finditer(literal)}
    missing = [f for f in _GAS_FIELDS if f not in found]
    if missing:
        raise ConfigurationError(f"Hyperlane destination gas configuration is malformed (missing {missing}): {literal!r}")
    return found


def gas_config_key(route: Route) -> str:
    """The ``destination_gas_configs`` key the hook manager reads at finalization."""
    return f"{{ igp: {route.meta_str('aleoMailboxDefaultHook')}, destination: {route.meta_int('aleoDestinationDomain')}u32 }}"


def compute_gas_payment(*, gas_limit: int, gas_overhead: int, gas_price: int, exchange_rate: int) -> int:
    """Exact integer formula asserted on chain: ``(limit + overhead) * price * rate // 10^10`` as a positive u64."""
    payment = ((gas_limit + gas_overhead) * gas_price * exchange_rate) // GAS_QUOTE_SCALE
    if payment <= 0 or payment > MAX_U64:
        raise ConfigurationError(f"Hyperlane hook payment does not fit a positive u64: {payment}")
    return payment


def _allowance(route: Route, index: int, amount: int | None) -> str:
    value = str(amount) if amount is not None else route.meta_str(f"aleoAllowanceAmount{index}")
    return f"{{ spender: {route.meta_str(f'aleoAllowanceSpender{index}')}, amount: {value}u64 }}"


class HyperlaneModule:
    """``bridge.hyperlane`` — Aleo-side Hyperlane reads and the ``transfer_remote`` write."""

    def __init__(self, bridge: "Bridge") -> None:
        self._bridge = bridge

    # ── route resolution ──
    def _aleo_asset(self, asset: Any) -> Asset:
        resolved = self._bridge.registry.asset(asset)
        if resolved.chain_id != self._bridge.aleo_chain().id:
            raise UnsupportedRouteError(
                f"{resolved.id} is not an Aleo asset on {self._bridge.environment}; Aleo-origin Hyperlane transfers "
                "start from an Aleo warp asset such as aleo/eth, aleo/wbtc, aleo/usdt, aleo/sol, aleo/bat, aleo/usdg, "
                "aleo/zec, aleo/jitosol, aleo/nvdax or aleo/hype (use bridge.eth / bridge.evm / bridge.sol for other origins)")
        return resolved

    def _route_for(self, asset_or_route: Any) -> Route:
        """The executable Aleo-origin route behind an asset ref, a ``Route``, or a route id
        (``"hyperlane:aleo/bat->solana/bat"``). An asset with ONE active withdrawal (ETH, WBTC, USDT,
        SOL, ZEC, jitoSOL, NVDAx, HYPE, TSLAx, SPYx, QQQx) resolves by asset alone; BAT, USDG and PAXG leave Aleo
        towards both Ethereum and Solana, so they must be named by route (or its id)."""
        if isinstance(asset_or_route, str) and ":" in asset_or_route:
            asset_or_route = self._bridge.registry.route(asset_or_route)
        if isinstance(asset_or_route, Route):
            # Re-resolve by id: a Route cached from an earlier registry (or edited) must not carry stale
            # availability or deployment metadata past the checks below. Lifecycle callers pass the live
            # registry's own object, for which this is the identity lookup.
            route = self._bridge.registry.route(asset_or_route.id)
            if route.protocol != "hyperlane":
                raise UnsupportedRouteError(f"Not a Hyperlane route: {route.id}")
            self._aleo_asset(route.source_asset_id)
            if not route.active or route.metadata.get("aleoPlaceholderConfiguration") is True:
                raise RouteUnavailableError(f"Hyperlane route is not executable ({route.availability}): {route.id}")
            return route
        return self.outbound_route(asset_or_route)

    def outbound_route(self, asset: Any) -> Route:
        """The single active, non-placeholder Hyperlane route leaving this Aleo asset. BAT, USDG and PAXG have
        two (Ethereum and Solana): pass the ``Route`` or its id to ``transfer_remote``/``quote_gas_payment``
        instead."""
        source = self._aleo_asset(asset)
        candidates = [r for r in self._bridge.registry.routes(bridge_protocol="hyperlane", include_unavailable=True,
                                                             environment=self._bridge.environment)
                      if r.source_asset_id == source.id]
        if not candidates:
            raise RouteNotFoundError(f"No Hyperlane route leaves {source.id}")
        executable = [r for r in candidates if r.active and r.metadata.get("aleoPlaceholderConfiguration") is not True]
        if not executable:
            detail = ", ".join(f"{r.id} ({r.availability})" for r in candidates)
            raise RouteUnavailableError(f"Hyperlane routes from {source.id} are not executable: {detail}")
        if len(executable) > 1:
            raise AmbiguousRouteError(f"Several active Hyperlane routes leave {source.id}: {[r.id for r in executable]}"
                                      " — pass the route (or its id) instead of the asset")
        return executable[0]

    # ── reads ──
    def quote_gas_payment(self, asset: Any) -> GasQuote:
        """Live relayer payment for the route (the exact u64 the hook asserts); quote right before proving.
        ``asset`` is an asset ref, a ``Route`` or a route id (BAT/USDG/PAXG need the route: two destinations)."""
        route = self._route_for(asset)
        literal = self._bridge.mapping_value(route.meta_str("aleoHookManagerProgram"), "destination_gas_configs",
                                             gas_config_key(route))
        if literal is None:
            raise ConfigurationError(f"Hyperlane destination gas configuration is missing on chain: {route.id}")
        config = parse_gas_config(literal)
        if config["exchange_rate"] == 0 or config["gas_price"] == 0:
            raise ConfigurationError(f"Hyperlane destination gas configuration is unpriced: {route.id}")
        gas_limit = int(route.meta_str("aleoRemoteRouterGas")) or ZERO_GAS_LIMIT_FALLBACK
        payment = compute_gas_payment(gas_limit=gas_limit, gas_overhead=config["gas_overhead"],
                                      gas_price=config["gas_price"], exchange_rate=config["exchange_rate"])
        return GasQuote(route.id, gas_limit, config["gas_overhead"], config["gas_price"], config["exchange_rate"], payment)

    def _mailbox_program(self) -> str:
        for route in self._bridge.registry.routes(bridge_protocol="hyperlane", include_unavailable=True, environment=self._bridge.environment):
            program = route.metadata.get("aleoMailboxProgram")
            if isinstance(program, str) and program:
                return program
        raise ConfigurationError(f"No Aleo Hyperlane mailbox program is configured for {self._bridge.environment}")

    def is_delivered(self, message_id: "str | bytes") -> bool:
        """Whether ``hyp_mailbox.aleo/deliveries`` holds the message (mapping presence is the acceptance signal)."""
        try:
            raw = enc.hex_to_bytes(message_id, 32)
        except (ValueError, InvalidRecipientError) as exc:
            raise ConfigurationError("Hyperlane delivery requires a 32-byte message id") from exc
        return self._bridge.mapping_value(self._mailbox_program(), "deliveries", enc.hyperlane_delivery_key(raw)) is not None

    def claimable_amount(self, route: str, commitment_hex: str) -> int | None:
        """Return destination atomic units, including zero for a previously claimed encoding."""
        from ._private_hyperlane import claimable
        return claimable(self._bridge, self._bridge.registry.route(route), commitment_hex)

    def scan_address_encodings(self, route: str, derive: Callable[[int], str], *, start_counter: int = 0,
                               max_counters: int = 100, cancelled: Callable[[], bool] | None = None) -> dict[str, Any]:
        """Read existing public encodings. The callback must never reserve a new identity."""
        from ._private_hyperlane import _read_claimable, private_mint_metadata
        if (type(start_counter) is not int or not 0 <= start_counter < 2**32
                or type(max_counters) is not int or not 1 <= max_counters <= 100_000
                or not callable(derive)):
            raise ConfigurationError("Expected a u32 start counter and 1 through 100000 checks")
        resolved = self._bridge.registry.route(route)
        if resolved.environment != self._bridge.network:
            raise ConfigurationError("Expected an inbound private route on the client network")
        meta = private_mint_metadata(self._bridge.registry, resolved)
        found = []
        counter = start_counter
        while counter < min(start_counter + max_counters, 2**32):
            if cancelled and cancelled():
                break
            commitment = derive(counter)
            if cancelled and cancelled():
                break
            amount = _read_claimable(self._bridge, meta["program"], meta["mapping"], commitment)
            if amount is not None:
                found.append(dict(counter=counter, commitment_hex=commitment, claimable_amount=amount))
            counter += 1
        return dict(entries=found, next_counter=counter if counter < 2**32 else None)

    def private_grants(self, plan: "Plan") -> list[dict[str, Any]]:
        """Return the exact wallet adapter algorithm grants for a reviewed private plan."""
        from . import _private_hyperlane as private
        from .lifecycle import resolve_route
        route = resolve_route(self._bridge.registry, plan).route
        if not (plan.private_transfer or plan.commitment_hex):
            raise ConfigurationError("Expected a private Hyperlane plan")
        meta = (private.private_transfer_metadata(self._bridge.registry, route) if plan.private_transfer
                else private.private_mint_metadata(self._bridge.registry, route))
        function = "transfer_remote_private" if plan.private_transfer else "claim_private"
        target = {"program": meta["program"], "function": function}
        grants = [] if plan.private_transfer else [
            dict(target, algorithm="route-bound-commitment-secret", inputPosition=3)]
        return [*grants, dict(target, algorithm="program-freezelist-exclusion-proof",
                              inputPosition=9 if plan.private_transfer else 4,
                              argConstraints={"freezelistProgram": [meta["freezelist"]]})]

    def private_wallet_call(self, plan: "Plan", *, receipt: "Receipt | None" = None) -> dict[str, Any]:
        """Build a wallet adapter request with derived inputs. Never includes plaintext records or a nonce."""
        from . import _private_hyperlane as private
        from .lifecycle import _check_receipt, _require_unpaused, resolve_route
        route = resolve_route(self._bridge.registry, plan).route
        grants = self.private_grants(plan)
        freezelist = grants[-1]["argConstraints"]["freezelistProgram"][0]
        proof_args: dict[str, Any] = {"freezelistProgram": {"type": "string", "value": freezelist}}
        proof = dict(type="derived", algorithm=grants[-1]["algorithm"], args=proof_args)
        inputs: list[Any]
        if plan.private_transfer:
            private.validate_plan(self._bridge.registry, route, plan, require_quoted=True)
            _require_unpaused(self._bridge, route)
            private.recheck(self._bridge, route, plan)
            token = dict(type="record", program=route.meta_str("aleoPrivateTransferTokenProgram"), recordname="Token",
                         filters={"amount": {"gte": f"{plan.amount_atomic}u128"}})
            credits = dict(type="record", program="credits.aleo", recordname="credits",
                           filters={"microcredits": {"gte": f"{plan.dispatch_microcredits}u64"}})
            inputs = [token, credits, *private.public_inputs(self._bridge, plan, route), proof, f"{plan.private_fee_bps}u16"]
        else:
            if not receipt or receipt.status != Status.DESTINATION_ACTION_REQUIRED:
                raise ConfigurationError("Wait for a funded private Hyperlane claim")
            _check_receipt(plan, receipt)
            if receipt.destination_tx_id or receipt.protocol_state.get("preparedDestinationTransaction"):
                raise ConfigurationError("Recover the saved transaction before requesting another claim")
            _require_unpaused(self._bridge, route, sides=("destination",))
            private._deployment(self._bridge, route, deposit=True)
            fresh = private.claim_status(self._bridge, plan, route, receipt)
            if fresh.status != Status.DESTINATION_ACTION_REQUIRED:
                raise ConfigurationError("The private claim is no longer funded")
            amount = parse_decimal_amount(plan.amount, self._bridge.registry.asset(plan.destination_asset_id).decimals)
            amount = min(amount, int(fresh.protocol_state["remainingClaimableAtomic"]))
            address = {"type": "address", "value": plan.recipient}
            proof_args["address"] = address
            secret = dict(type="derived", algorithm=grants[0]["algorithm"],
                          args={"commitment": {"type": "string", "value": plan.commitment_hex}, "recipient": address})
            inputs = [private._key(plan), f"{amount}u128", plan.recipient, secret, proof]
        return dict(program=grants[0]["program"], function=grants[0]["function"], inputs=inputs)

    # ── transfer_remote ──
    def build_transfer_remote_inputs(self, route: Route, *, recipient: str, amount_atomic: int,
                                     gas_payment_microcredits: int, decimals: tuple[int, int]) -> list[str]:
        """The seven ``transfer_remote`` literals (brief §3.3). Pure; works for placeholder routes too (inspection only)."""
        if isinstance(gas_payment_microcredits, bool) or not isinstance(gas_payment_microcredits, int) \
                or not (0 < gas_payment_microcredits <= MAX_U64):
            raise ConfigurationError(f"gas_payment_microcredits must be a positive u64: {gas_payment_microcredits}")
        if amount_atomic <= 0:
            raise InvalidAmountError("Bridge transfer amount must be greater than zero")
        registry = self._bridge.registry
        destination = registry.asset(route.destination_asset_id)
        destination_chain = registry.chain(destination.chain_id)
        if not destination.matches_address(recipient):
            raise InvalidRecipientError(f"Recipient does not match the {destination.chain_id} address format: {recipient}")
        if destination_chain.family == "evm":
            limbs = enc.evm_address_to_hyperlane_recipient(recipient)
        elif destination_chain.family == "solana":
            limbs = enc.solana_address_to_hyperlane_recipient(recipient)
        else:
            raise UnsupportedRouteError(f"Unsupported Hyperlane destination family {destination_chain.family!r}: {route.id}")
        local_decimals, remote_decimals = decimals
        domain = route.meta_int("aleoDestinationDomain")
        app_metadata = (f"{{ token_type: {route.meta_str('aleoTokenType')}u8, token_owner: {route.meta_str('aleoTokenOwner')}, "
                        f"ism: {route.meta_str('aleoIsm')}, hook: {route.meta_str('aleoHook')}, "
                        f"token_id: {route.meta_str('aleoTokenId')}, local_decimals: {local_decimals}u8, "
                        f"remote_decimals: {remote_decimals}u8 }}")
        mailbox_state = (f"{{ default_hook: {route.meta_str('aleoMailboxDefaultHook')}, "
                         f"required_hook: {route.meta_str('aleoMailboxRequiredHook')} }}")
        remote_router = (f"{{ domain: {domain}u32, recipient: {route.meta_str('aleoRemoteRouterRecipient')}, "
                         f"gas: {route.meta_str('aleoRemoteRouterGas')}u128 }}")
        allowances = "[" + ", ".join(_allowance(route, i, gas_payment_microcredits if i == 0 else None) for i in range(4)) + "]"
        return [app_metadata, mailbox_state, remote_router, f"{domain}u32", enc.u128_pair_literal(limbs),
                f"{amount_atomic}u128", allowances]

    def transfer_remote(self, asset: Any, recipient: str, *, amount: Any = None, amount_atomic: int | None = None,
                        as_signer: bool = False, gas_payment_microcredits: int | None = None) -> AleoCall[DispatchReceipt]:
        """Withdraw an Aleo warp asset to Ethereum, HyperEVM or Solana. ``asset`` is an asset ref (``"aleo/eth"``), or — for
        BAT, USDG and PAXG, which leave Aleo towards both Ethereum and Solana — the ``Route`` or its id
        (``"hyperlane:aleo/bat->solana/bat"``). Quotes the IGP payment now unless pinned; the
        lifecycle layer (plan 4) re-quotes at the last responsible moment by calling this again."""
        route = self._route_for(asset)
        registry = self._bridge.registry
        source, destination = registry.asset(route.source_asset_id), registry.asset(route.destination_asset_id)
        atomic = resolve_amount(amount=amount, amount_atomic=amount_atomic, decimals=source.decimals)
        parse_decimal_amount(format_decimal_amount(atomic, source.decimals), destination.decimals)  # veil prepare(): representable on both sides
        payment = gas_payment_microcredits if gas_payment_microcredits is not None \
            else self.quote_gas_payment(route).payment_microcredits
        decimals = (route.meta_int("aleoLocalDecimals", source.decimals), route.meta_int("aleoRemoteDecimals", destination.decimals))
        inputs = self.build_transfer_remote_inputs(route, recipient=recipient, amount_atomic=atomic,
                                                   gas_payment_microcredits=payment, decimals=decimals)
        program = route.meta_str("aleoRouterProgram")
        function = "transfer_remote_as_signer" if as_signer else "transfer_remote"

        def build(tx_id: str, _outputs: list[str]) -> DispatchReceipt:
            receipt = Receipt(id=tx_id, protocol="hyperlane", status=Status.SOURCE_CONFIRMING, source_tx_id=tx_id,
                              protocol_state={"routeId": route.id, "sourceProgram": program, "sourceFunction": function,
                                              "amountAtomic": str(atomic), "recipient": recipient,
                                              "gasPaymentMicrocredits": str(payment)})
            return DispatchReceipt(transaction_id=tx_id, route_id=route.id, message_id=None, amount_atomic=atomic, receipt=receipt)

        return self._bridge._call(program, function, inputs, build)


__all__ = ["GAS_QUOTE_SCALE", "MAX_U64", "ZERO_GAS_LIMIT_FALLBACK", "HyperlaneModule", "compute_gas_payment",
           "gas_config_key", "parse_gas_config"]
