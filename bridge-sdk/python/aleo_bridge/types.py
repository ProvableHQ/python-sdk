"""Typed results shared by every module (contract §types.py). Atomic amounts are ``int``; human amounts are ``str``."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from collections.abc import Mapping

from .errors import ConfigurationError


class Status(str, Enum):
    PREPARED = "PREPARED"
    SOURCE_APPROVAL_PENDING = "SOURCE_APPROVAL_PENDING"
    SOURCE_SUBMISSION_PENDING = "SOURCE_SUBMISSION_PENDING"
    SOURCE_CONFIRMING = "SOURCE_CONFIRMING"
    ATTESTATION_PENDING = "ATTESTATION_PENDING"
    DESTINATION_ACTION_REQUIRED = "DESTINATION_ACTION_REQUIRED"
    DELIVERY_PENDING = "DELIVERY_PENDING"
    DESTINATION_CONFIRMING = "DESTINATION_CONFIRMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"

    def __str__(self) -> str:  # json.dumps and f-strings print the bare name
        return self.value


TERMINAL = {Status.COMPLETED, Status.FAILED, Status.EXPIRED}
CALLER_BOUNDARIES = {Status.SOURCE_SUBMISSION_PENDING, Status.DESTINATION_ACTION_REQUIRED,
                     Status.COMPLETED, Status.FAILED, Status.EXPIRED}

# brief §2.5
_NEXT_BY_STATUS = {
    Status.SOURCE_SUBMISSION_PENDING: "resume",
    Status.DESTINATION_ACTION_REQUIRED: "complete",
    Status.COMPLETED: "done",
    Status.FAILED: "failed",
    Status.EXPIRED: "failed",
}


@dataclass(frozen=True)
class Step:
    id: str
    kind: str          # approve|deposit|burn|dispatch|wait-attestation|mint|withdraw|wait-delivery|confirm-delivery
    executor: str      # aleo-wallet|evm-wallet|solana-wallet|protocol
    irreversible: bool


@dataclass(frozen=True)
class Fee:
    kind: str
    chain_id: str
    asset_id: str | None
    amount: str | None
    estimated: bool


@dataclass(frozen=True)
class CctpOptions:
    """Choose CCTP delivery speed, forwarding, and the maximum deduction in USDC.

    Forwarding delivers without a destination signer and can spend the full fee
    ceiling. Manual delivery requires destination gas and a call to ``complete``.
    An omitted ceiling is fixed by the quote, never raised during execution.
    """
    speed: str = "standard"
    forwarding: bool = True
    max_fee: str | None = None

    def __post_init__(self) -> None:
        from .units import parse_decimal_amount, format_decimal_amount
        if self.speed not in ("standard", "fast"):
            raise ConfigurationError("CCTP speed must be standard or fast")
        if type(self.forwarding) is not bool:
            raise ConfigurationError("CCTP forwarding must be a boolean")
        if self.max_fee is not None:
            if not isinstance(self.max_fee, str):
                raise ConfigurationError("CCTP max_fee must be a decimal USDC string")
            atomic = parse_decimal_amount(self.max_fee, 6)
            if atomic >= 2**256:
                raise ConfigurationError("CCTP max_fee must fit uint256")
            object.__setattr__(self, "max_fee", format_decimal_amount(atomic, 6))


def normalize_cctp(value: Any) -> CctpOptions:
    if value is None:
        return CctpOptions()
    if isinstance(value, CctpOptions):
        return value
    if isinstance(value, Mapping):
        try:
            return CctpOptions(**value)
        except TypeError as exc:
            raise ConfigurationError("Invalid CCTP options; use speed, forwarding, max_fee") from exc
    raise ConfigurationError("CCTP options must be CctpOptions or a mapping")


@dataclass(frozen=True)
class Plan:
    route_id: str
    registry_version: str
    protocol: str
    environment: str
    source_asset_id: str
    destination_asset_id: str
    amount: str
    amount_atomic: int
    recipient: str
    sender: str | None
    mint_mode: str     # "public" | "record" | "private"
    steps: tuple[Step, ...]
    #: Local recovery identity, allocated by execute; does not change the quoted transfer.
    journal_id: str | None = field(default=None, compare=False)
    transfer_id: str | None = field(default=None, compare=False)
    cctp: CctpOptions | None = None
    # Private Hyperlane quote bindings. No opening or plaintext record belongs in a plan.
    private_transfer: bool = False
    commitment_hex: str | None = None
    private_fee_bps: int | None = None
    dispatch_microcredits: int | None = None
    hook_payments: tuple[int, int] | None = None
    #: Net output approved by a Verulink or private Hyperlane quote.
    amount_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["steps"] = [dataclasses.asdict(s) for s in self.steps]
        if not self.private_transfer:
            del d["private_transfer"]
        for key in ("commitment_hex", "private_fee_bps", "dispatch_microcredits", "hook_payments"):
            if d[key] is None:
                del d[key]
        if self.amount_out is None:
            d.pop("amount_out")
        if self.transfer_id is None:
            d.pop("transfer_id")
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Plan":
        data = dict(d)
        data["steps"] = tuple(Step(**s) for s in data.get("steps", ()))
        if data.get("hook_payments") is not None:
            data["hook_payments"] = tuple(data["hook_payments"])
        if data.get("cctp") is not None:
            data["cctp"] = normalize_cctp(data["cctp"])
        return cls(**data)


@dataclass(frozen=True)
class Quote:
    kind: str          # evm-hyperlane | solana-hyperlane | aleo-hyperlane | evm-xreserve | aleo-xreserve
    plan: Plan
    fees: tuple[Fee, ...]
    amount_out: str | None


@dataclass(frozen=True)
class VerulinkQuote(Quote):
    """Current Verulink fee and public ALEO output; network gas is unpriced."""
    amount_atomic: int
    fee_atomic: int
    rate: int


@dataclass(frozen=True)
class EvmCctpQuote(Quote):
    """Report the CCTP deduction and receive amount in exact USDC base units."""
    amount_atomic: int
    amount_out_atomic: int
    protocol_fee_atomic: int
    forwarding_fee_atomic: int
    max_fee_atomic: int
    min_finality_threshold: int
    forwarding: bool


@dataclass(frozen=True)
class EvmHyperlaneQuote(Quote):
    recipient_bytes32: bytes
    native_value_atomic: int
    native_fee_atomic: int
    approval_required: bool | None


@dataclass(frozen=True)
class SolanaHyperlaneQuote(Quote):
    """What a Solana-origin Hyperlane transfer costs. ``plan.amount_atomic`` is the source amount in the
    source asset's atomic units (lamports for SOL, mint units for an SPL-collateral token); the four
    lamport fields are always SOL. ``total_lamports`` is the SOL the sender must hold: it includes the
    amount on the native SOL route and excludes it on an SPL-collateral route (BAT, USDG, ZEC), whose
    amount leaves the sender's associated token account instead."""
    igp_lamports: int
    network_fee_lamports: int
    rent_lamports: int
    total_lamports: int
    unique_message_address: str


@dataclass(frozen=True)
class AleoHyperlaneQuote(Quote):
    gas_limit: int
    gas_overhead: int
    gas_price: int
    exchange_rate: int
    payment_microcredits: int


@dataclass(frozen=True)
class PrivateHyperlaneQuote(AleoHyperlaneQuote):
    """Exact private token spend and dispatch budget. Execution fees are priced separately."""
    gross_amount_atomic: int
    protocol_fee_atomic: int
    net_amount_atomic: int
    destination_amount_atomic: int

    def total_microcredits(self, execution_fee_microcredits: int | None = None) -> int | None:
        """Combine the hook payments with a separately authorized execution fee, when known."""
        if execution_fee_microcredits is None:
            return None
        if type(execution_fee_microcredits) is not int or not 0 <= execution_fee_microcredits < 2**64:
            raise ConfigurationError("Expected a u64 execution fee in microcredits")
        return self.payment_microcredits + execution_fee_microcredits


@dataclass(frozen=True)
class EvmXReserveQuote(Quote):
    hook_data: bytes
    remote_recipient_bytes32: bytes
    balance_atomic: int
    allowance_atomic: int
    approval_required: bool
    max_fee_atomic: int


@dataclass(frozen=True)
class AleoXReserveQuote(Quote):
    withdrawal_fee_atomic: int
    status: str = "not-queried"


@dataclass
class Receipt:
    id: str
    protocol: str
    status: Status
    source_tx_id: str | None = None
    destination_tx_id: str | None = None
    protocol_state: dict[str, Any] = field(default_factory=dict)   # MUST include "routeId"
    next_action: dict[str, Any] | None = None                      # {"kind": "xreserve-private-mint", "chainId": ...}

    def __post_init__(self) -> None:
        self.status = Status(self.status)

    def replace(self, **changes: Any) -> "Receipt":
        # Copy the mutable fields (never alias self's dicts) so mutating the returned Receipt
        # can never reach back into the one it was derived from.
        changes.setdefault("protocol_state", dict(self.protocol_state))
        changes.setdefault("next_action", None if self.next_action is None else dict(self.next_action))
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Progress:
    next: str          # "wait" | "resume" | "complete" | "done" | "failed"
    plan: Plan
    receipt: Receipt
    error: str | None = None


def to_progress(plan: Plan, receipt: Receipt) -> Progress:
    """brief §2.5: SOURCE_SUBMISSION_PENDING→resume, DESTINATION_ACTION_REQUIRED→complete, COMPLETED→done,
    FAILED|EXPIRED→failed, everything else→wait. For FAILED|EXPIRED, derive error from protocol_state."""
    if "routeId" not in receipt.protocol_state:
        raise ConfigurationError("Receipt.protocol_state must carry routeId")
    status = Status(receipt.status)
    next_val = _NEXT_BY_STATUS.get(status, "wait")

    # Derive error for terminal failure states
    error = None
    if status in {Status.FAILED, Status.EXPIRED}:
        error = (receipt.protocol_state.get("destinationError") or
                 receipt.protocol_state.get("sourceError") or
                 f"Bridge transfer ended in {status.value}")

    return Progress(next_val, plan, receipt, error=error)


@dataclass(frozen=True)
class GasQuote:
    route_id: str
    gas_limit: int
    gas_overhead: int
    gas_price: int
    exchange_rate: int
    payment_microcredits: int


@dataclass(frozen=True)
class Attestation:
    payload: bytes         # 305 bytes
    message_hash: bytes    # 32 bytes
    attestation: bytes     # 65 bytes
    status: str            # "complete"


@dataclass(frozen=True)
class DispatchReceipt:
    transaction_id: str
    route_id: str
    message_id: str | None
    amount_atomic: int
    receipt: Receipt


@dataclass(frozen=True)
class BurnReceipt:
    transaction_id: str
    route_id: str
    mode: str
    amount_atomic: int
    receipt: Receipt


@dataclass(frozen=True)
class MintReceipt:
    transaction_id: str
    route_id: str
    receipt: Receipt


@dataclass(frozen=True)
class DepositReceipt:
    transaction_id: str
    route_id: str
    message_hash: str
    nonce: str
    receipt: Receipt


@dataclass(frozen=True)
class PrivacyReceipt:
    transaction_id: str
    asset_id: str
    amount: str
    amount_atomic: int
    direction: str         # "shield" | "unshield"


@dataclass(frozen=True)
class PreparedTx:
    transaction_id: str
    serialized: str        # Transaction JSON; rebroadcast via network.submit_transaction(serialized)


@dataclass
class ChainStatus:
    chain_id: str
    address: str | None
    can_sign: bool
    balances: dict[str, int]   # asset_id -> atomic


@dataclass
class BridgeStatus:
    environment: str
    registry_version: str
    chains: list[ChainStatus]
    #: One entry per stored checkpoint. A record that could be reconstructed is a ``Progress``; one
    #: the client could not interpret at all, and a file the store could not read back, is a dict
    #: ``{"next": "failed", "error", "error_type"}`` naming its ``checkpoint_id`` or ``path`` —
    #: never dropped, because an unreadable record may still be a transfer holding somebody's funds.
    pending: list[Progress | dict]


@dataclass(frozen=True)
class PauseSwitch:
    """One operator pause switch on one end of a route, as read right now (never cached)."""
    chain_id: str
    side: str                  # "source" | "destination"
    locator: str               # program id, contract address or account pubkey
    switch: str                # "pause[true]", "paused()", "remote_routers[1634493807]", ...
    state: str                 # "open" | "paused" | "unknown"
    detail: str | None = None  # the raw value read, or the last error for "unknown"


@dataclass(frozen=True)
class PauseStatus:
    """Every switch governing a route, read live; ``paused`` or ``unknown`` means the route must not be used."""
    route_id: str
    switches: tuple[PauseSwitch, ...]

    @property
    def paused(self) -> bool:
        return any(s.state == "paused" for s in self.switches)

    @property
    def unknown(self) -> bool:
        return any(s.state == "unknown" for s in self.switches)

    @property
    def reason(self) -> str:
        for state in ("paused", "unknown"):
            for s in self.switches:
                if s.state == state:
                    detail = f" ({s.detail})" if s.detail else ""
                    return f"{s.switch} on {s.locator} ({s.chain_id}, {s.side} side) is {state}{detail}"
        return f"every pause switch on {self.route_id} is open"


__all__ = [
    "CALLER_BOUNDARIES", "TERMINAL", "AleoHyperlaneQuote", "PrivateHyperlaneQuote", "AleoXReserveQuote", "Attestation", "BridgeStatus",
    "BurnReceipt", "ChainStatus", "DepositReceipt", "DispatchReceipt", "EvmHyperlaneQuote", "EvmXReserveQuote",
    "Fee", "GasQuote", "MintReceipt", "PauseStatus", "PauseSwitch", "Plan", "PreparedTx", "PrivacyReceipt",
    "Progress", "Quote", "Receipt", "SolanaHyperlaneQuote", "Status", "Step", "to_progress", "CctpOptions",
    "EvmCctpQuote",
]
