"""Bridge — the web3.py-style client for moving assets to and from Aleo.

    bridge = Bridge(aleo)                    # Aleo legs: hyperlane / xreserve / privacy / freezelist
    bridge = Bridge.from_env()               # BRIDGE_PRIVATE_KEY, ALEO_ENDPOINT, ALEO_NETWORK, …
    bridge = Bridge.from_profile()           # $ALEO_BRIDGE_HOME or ~/.aleo-bridge

Reads return values; Aleo writes return an AleoCall — nothing touches the network until a verb runs.
Ethereum/Solana connections (plans 2/3), lifecycle verbs and checkpoints (plan 4) plug into the
constructor parameters reserved here.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable

from . import lifecycle as _lifecycle
from . import _evm_connections
from . import private_mint as _private_mint
from ._calls import AleoCall
from ._context import bridge_context, new_transfer_id
from .cctp import CctpModule
from .verulink import VerulinkModule
from .errors import BridgeError, ConfigurationError, UnsupportedRouteError
from .eth import Ethereum, EthModule
from .freezelist import ComplianceProofs, FreezeList
from .hyperlane import HyperlaneModule
from .privacy import PrivacyModule
from .profile import DEFAULT_ENDPOINT, Profile
from .registry import DEFAULT_REGISTRY, Asset, Chain, Registry, validate_registry
from .sol import Solana, SolModule
from .types import BridgeStatus, ChainStatus, PauseStatus, PrivacyReceipt
from .units import format_decimal_amount, parse_decimal_amount
from .xreserve import XReserveModule

if TYPE_CHECKING:  # pragma: no cover
    from .types import Progress

NETWORKS = ("mainnet", "testnet")
BALANCE_MAPPING = "balances"
_UINT_LITERAL_RE = re.compile(r"^(\d+)u\d+$")


def parse_uint_literal(value: str) -> int:
    """``"2392443u64"`` → 2392443 (any ``uN`` suffix)."""
    match = _UINT_LITERAL_RE.match(value.strip())
    if not match:
        raise ConfigurationError(f"Expected an unsigned Aleo integer literal, got {value!r}")
    return int(match.group(1))


def balance_program(asset: Asset) -> str | None:
    """Program whose ``balances`` mapping holds *asset*'s public balance (None for ALEO credits / no locator)."""
    # Verified on chain 2026-09-17: the warp/xreserve programs mint/burn via arc20_<sym>.aleo's
    # mint_public/burn_public, so this IS the ledger transfer_remote (and xreserve burns) spend.
    if asset.locator is None or asset.locator.kind != "aleo-program" or asset.locator.value == "credits.aleo":
        return None
    return asset.privacy.program if asset.privacy is not None else asset.locator.value


def build_aleo(endpoint: str, network: str, private_key: str, *, api_key: str | None = None,
               consumer_id: str | None = None) -> Any:
    """An ``aleo.Aleo`` facade bound to *endpoint*/*network* with *private_key* as the default account (local only)."""
    from aleo import Aleo, HTTPProvider
    kwargs: dict[str, Any] = {"network": network}
    if api_key:
        kwargs["api_key"] = api_key
    if consumer_id:
        kwargs["consumer_id"] = consumer_id
    aleo = Aleo(HTTPProvider(endpoint, **kwargs))
    aleo.default_account = aleo.account.from_private_key(private_key)
    return aleo


def ethereum_from_env() -> Any:
    """``Ethereum(ETHEREUM_RPC_URL, private_key=EVM_PRIVATE_KEY)``; the URL alone is read-only; neither → None."""
    return Ethereum.from_env()


def _coerce_ethereum(value: Any) -> Ethereum | None:
    """Accept an ``Ethereum`` or a bare ``web3.Web3`` (wrapped; signs only via ``eth.default_account``)."""
    if value is None or isinstance(value, Ethereum):
        return value
    if hasattr(value, "eth") and hasattr(value, "provider"):
        return Ethereum(w3=value)
    raise ConfigurationError("ethereum= must be an aleo_bridge.Ethereum connection or a web3.Web3 instance")


def _coerce_solana(value: Any) -> Solana | None:
    """Accept a ``Solana``, an RPC URL string, or a bare solana-py ``Client`` (wrapped read-only).

    Mirrors :func:`_coerce_ethereum`: anything else is a configuration mistake caught here rather
    than as an ``AttributeError`` from the first RPC read.
    """
    if value is None or isinstance(value, Solana):
        return value
    if isinstance(value, str):
        return Solana(rpc_url=value)
    if callable(getattr(value, "get_latest_blockhash", None)) and callable(getattr(value, "get_account_info", None)):
        return Solana(client=value)                   # spec §3: a bare client is a read-only connection
    raise ConfigurationError(
        "solana= must be an aleo_bridge.Solana connection, an RPC URL string, or a solana-py Client "
        "(an object with get_latest_blockhash and get_account_info)")


def solana_from_env() -> Any:
    """``Solana.from_env()``: SOLANA_PRIVATE_KEY/BRIDGE_SOLANA_PRIVATE_KEY (+ SOLANA_RPC_URL/
    BRIDGE_LIVE_SOLANA_RPC_URL) or None; a key alone signs, a URL alone is read-only, neither → None."""
    return Solana.from_env()


def checkpoints_from_env() -> Any:
    """``FileCheckpointStore(BRIDGE_CHECKPOINT_DIR)`` or None."""
    directory = os.environ.get("BRIDGE_CHECKPOINT_DIR")
    if not directory:
        return None
    from .checkpoint import FileCheckpointStore
    return FileCheckpointStore(directory)


def _checkpoints_for_profile(profile: Profile) -> Any:
    from .checkpoint import FileCheckpointStore
    return FileCheckpointStore(profile.checkpoint_dir)


def _checkpoint_subject(checkpoint: Any) -> dict[str, Any]:
    data = checkpoint.to_dict() if hasattr(checkpoint, "to_dict") else checkpoint
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return {}
    if not isinstance(data, dict):
        return {}
    intent, route = data.get("intent"), data.get("route")
    protocol = intent.get("bridgeProtocol") if isinstance(intent, dict) else None
    route_id = route.get("id") if isinstance(route, dict) else None
    return {"protocol": protocol if isinstance(protocol, str) else None,
            "route_id": route_id if isinstance(route_id, str) else None,
            "transfer_id": data.get("transferId")}


class Bridge:
    """Typed bridge client over the Aleo facade (and, from plans 2/3, Ethereum/Solana connections)."""

    def __init__(self, aleo: Any, *, ethereum: Any = None, solana: Any = None, environment: str | None = None,
                 registry: Registry | None = None, checkpoints: Any = None, evm: Any = None,
                 private_mint_identities: Any = None) -> None:
        network = getattr(aleo, "network_name", None)
        if network not in NETWORKS:
            raise ConfigurationError(f"The aleo facade must report network_name mainnet or testnet, got {network!r}")
        environment = environment if environment is not None else network
        if environment not in NETWORKS:
            raise ConfigurationError(f"environment must be mainnet or testnet, got {environment!r}")
        if environment != network:
            raise ConfigurationError(f"Bridge environment {environment!r} does not match the facade network {network!r}")
        self.aleo = aleo
        self.environment: str = environment
        self.network: str = network
        self.registry: Registry = validate_registry(registry if registry is not None else DEFAULT_REGISTRY)
        if not self.registry.chains(environment=environment):
            raise ConfigurationError(f"Registry {self.registry.version} has no chains for {environment}")
        self.checkpoints = checkpoints
        #: Where derived private-mint nonces live: the given store, or a hidden file beside a bound
        #: ``FileCheckpointStore`` journal, or None (then a private mint needs ``secret_nonce=``).
        self.private_mint_identities: Any = (private_mint_identities if private_mint_identities is not None
                                             else _private_mint.default_identity_store(checkpoints))
        self.ethereum: Ethereum | None = _coerce_ethereum(ethereum)
        self._evm_connections = _evm_connections.normalize(self.registry, environment, evm, self.ethereum)
        self._evm_modules: dict[str, EthModule] = {}
        self.ethereum = self._evm_connections.get("ethereum" if environment == "mainnet" else "sepolia")
        self.solana: Solana | None = _coerce_solana(solana)
        solana = self.solana
        self._sol: SolModule | None = SolModule(self, solana) if solana is not None else None
        self.profile: Profile | None = None
        self._eth: EthModule | None = None
        self._programs: dict[str, Any] = {}
        self.hyperlane = HyperlaneModule(self)
        self.xreserve = XReserveModule(self)
        self.cctp = CctpModule(self)
        self.verulink = VerulinkModule(self)
        self.freezelist = FreezeList(self)
        self.privacy = PrivacyModule(self)

    def __repr__(self) -> str:
        return f"Bridge(environment={self.environment!r}, registry={self.registry.version!r})"

    # ── side-chain namespaces (plan 3 supplies the Solana module) ──
    @property
    def eth(self) -> EthModule:
        """Ethereum-origin actions (Hyperlane transferRemote, xReserve deposit, status, recovery)."""
        if self.ethereum is None:
            raise ConfigurationError(
                "Pass ethereum=Ethereum(...) to Bridge(...) or set EVM_PRIVATE_KEY + ETHEREUM_RPC_URL")
        if self._eth is None:
            self._eth = EthModule(self, self.ethereum)
        return self._eth

    @property
    def sol(self) -> SolModule:
        """Solana-origin module (spec §6). Requires a Solana connection."""
        if self._sol is None:
            raise ConfigurationError(
                "Solana is not configured: pass solana=Solana(rpc_url, private_key=...) or a solana-py Client to Bridge(), "
                "or set SOLANA_PRIVATE_KEY (and optionally SOLANA_RPC_URL) for Bridge.from_env()")
        return self._sol

    def evm(self, chain_id: str) -> EthModule:
        """Use the configured EVM provider for a registry chain, such as ``arc`` or ``base``.

        Reads need an RPC connection; sending also needs that connection's signer.
        ``bridge.eth`` remains the Ethereum/Sepolia shortcut.
        """
        chain = self.registry.chain(chain_id)
        if chain.id == ("ethereum" if self.environment == "mainnet" else "sepolia"):
            return self.eth
        conn = self._evm_connections.get(chain.id)
        if conn is None:
            raise ConfigurationError(f"Configure evm={{'{chain.id}': Ethereum(...)}} or {chain.id.upper()}_RPC_URL")
        if chain.id not in self._evm_modules:
            self._evm_modules[chain.id] = EthModule(self, conn, chain_id=chain.id)
        return self._evm_modules[chain.id]

    # ── identity / registry helpers ──
    def aleo_chain(self) -> Chain:
        chains = [c for c in self.registry.chains(environment=self.environment) if c.family == "aleo"]
        if len(chains) != 1:
            raise ConfigurationError(f"Registry must define exactly one Aleo chain for {self.environment}")
        return chains[0]

    def solana_chain(self) -> Chain | None:
        """The environment's Solana chain, or None — only mainnet has one."""
        chains = [c for c in self.registry.chains(environment=self.environment) if c.family == "solana"]
        return chains[0] if chains else None

    def aleo_address(self) -> str:
        account = getattr(self.aleo, "default_account", None)
        if not account:
            raise ConfigurationError("aleo.default_account is not set; assign aleo.account.from_private_key(...) first")
        return str(account.address)

    def to_atomic(self, amount: Any, asset: Any) -> int:
        return parse_decimal_amount(amount, self.registry.asset(asset).decimals)

    def from_atomic(self, atomic: int, asset: Any) -> str:
        return format_decimal_amount(atomic, self.registry.asset(asset).decimals)

    # ── facade seams used by every module ──
    def program(self, program_id: str) -> Any:
        """Facade ``Program`` for *program_id*, fetched once per client."""
        if program_id not in self._programs:
            self._programs[program_id] = self.aleo.programs.get(program_id)
        return self._programs[program_id]

    def mapping_value(self, program_id: str, mapping: str, key: str) -> str | None:
        """Mapping value as a string, or None when the key is absent/null, or *program_id* does not exist.

        A missing program is reported through the return value here, not an exception, so status()/freezelist
        reads over a program that may not be deployed (yet) degrade to "no data" instead of raising. Callers
        that want the error can still get it from ``program(program_id)`` directly.
        """
        from aleo.facade.errors import ProgramNotFound
        try:
            value = self.program(program_id).mapping(mapping).get(key)
        except ProgramNotFound:
            return None
        if value is None:
            return None
        text = str(value).strip().strip('"')
        return None if text in ("", "null", "None") else text

    def _import_sources(self, program_id: str) -> dict[str, str]:
        """``{program_id: source}`` for every transitive import (dependencies first) and the root last."""
        ordered: dict[str, str] = {}

        def visit(pid: str) -> None:
            if pid in ordered:
                return
            program = self.program(pid)
            for dep in program.imports:
                visit(str(dep))
            ordered[pid] = str(program.source)

        visit(program_id)
        return ordered

    def _call(self, program_id: str, function: str, inputs: list[str], build_result: Callable[[str, list[str]], Any]) -> AleoCall:
        bound = self.program(program_id).functions[function](*inputs)
        return AleoCall(self.aleo, bound, build_result, imports=self._import_sources(program_id))

    # ── privacy shortcuts ──
    def shield(self, asset: Any, *, amount: Any = None, amount_atomic: int | None = None,
               recipient: str | None = None) -> AleoCall[PrivacyReceipt]:
        return self.privacy.shield(asset, amount=amount, amount_atomic=amount_atomic, recipient=recipient)

    def unshield(self, asset: Any, *, amount: Any = None, amount_atomic: int | None = None, record: str | None = None,
                 compliance_proofs: ComplianceProofs = None, merkle_proof: str | None = None,
                 recipient: str | None = None) -> AleoCall[PrivacyReceipt]:
        """Move a private record into the public balance; see ``privacy.unshield``.

        An ARC-22 token (USDCx) needs a freeze-list exclusion proof for the
        signer: computed and cached by the SDK when ``compliance_proofs`` is
        unset, or taken as given from one ``[MerkleProof; 2]`` bundle.
        """
        return self.privacy.unshield(asset, amount=amount, amount_atomic=amount_atomic, record=record,
                                     compliance_proofs=compliance_proofs, merkle_proof=merkle_proof, recipient=recipient)

    # ── status ──
    def _public_balance(self, asset: Asset, address: str) -> int:
        if asset.locator is not None and asset.locator.value == "credits.aleo":
            value = self.mapping_value("credits.aleo", "account", address)
        else:
            program = balance_program(asset)
            if program is None:
                return 0
            value = self.mapping_value(program, BALANCE_MAPPING, address)
        return parse_uint_literal(value) if value is not None else 0

    def _aleo_chain_status(self) -> ChainStatus:
        chain = self.aleo_chain()
        account = getattr(self.aleo, "default_account", None)
        address = str(account.address) if account else None
        balances = {asset.id: (self._public_balance(asset, address) if address else 0)
                    for asset in self.registry.assets(chain=chain.id)}
        return ChainStatus(chain.id, address, address is not None, balances)

    def status(self) -> BridgeStatus:
        """Read-only re-orientation: addresses and public balances of every registry asset per configured chain.

        ``pending`` is every in-flight transfer of the bound checkpoint store, reconstructed offline by
        :meth:`pending` — no chain is read for it, and a malformed record comes back as a ``Progress``
        with ``next == "failed"`` instead of hiding the others. A record this client cannot interpret at
        all (an unknown route, a registry version it did not write) and a file the store could not read
        back are dict entries instead — ``{"next": "failed", "error", "error_type"}`` plus the
        ``checkpoint_id`` or ``path`` that names them — so nothing is ever dropped silently. It is empty
        when no store is bound. Finish any entry with ``recover`` → ``wait`` / ``resume`` / ``complete``,
        never by starting a new transfer.
        """
        chains = [self._aleo_chain_status()]
        if self.ethereum is not None:
            chains.append(self.eth.chain_status())
        for chain_id in self._evm_connections:
            if chain_id not in ("ethereum", "sepolia"):
                chains.append(self.evm(chain_id).chain_status())
        solana_chain = self.solana_chain()
        if self.solana is not None and solana_chain is not None:
            # Chain id and asset id come from the registry, not literals: a testnet client (no Solana
            # chain at all) reports no Solana row rather than one naming a chain this environment lacks.
            balances: dict[str, int] = {}
            if self.solana.address is not None:
                for asset in self.registry.assets(chain=solana_chain.id):
                    if asset.locator is None or asset.locator.kind not in ("native", "solana-mint"):
                        continue
                    try:
                        balances[asset.id] = self.sol.balance(asset.id)
                    except UnsupportedRouteError:
                        continue            # a mint no reviewed route pins a token program for
            chains.append(ChainStatus(chain_id=solana_chain.id, address=self.solana.address,
                                      can_sign=self.solana.can_sign, balances=balances))
        pending: list["Progress | dict"] = self.pending()
        return BridgeStatus(environment=self.environment, registry_version=self.registry.version,
                            chains=chains, pending=pending)

    # ── Tier 1: the lifecycle ──────────────────────────────────────────────

    def routes(self, *, source_chain: str | None = None, source_asset: str | None = None,
               destination_chain: str | None = None, destination_asset: str | None = None,
               bridge_protocol: str | None = None, symbol: str | None = None, include_unavailable: bool = False):
        """The routes of this client's environment, filtered like veil's ``getRoutes``:
        ``source_chain`` / ``destination_chain`` (chain ids such as ``"ethereum"``, ``"solana"``,
        ``"aleo"``), ``bridge_protocol`` (``"xreserve"`` or ``"hyperlane"``), ``symbol``, and
        ``source_asset`` / ``destination_asset`` (asset keys such as ``"usdc"``) to narrow a chain
        pair to one asset. Pass a result to ``quote(route=...)``. Reads only the pinned registry."""
        return self.registry.routes(source_chain=source_chain, source_asset=source_asset,
                                    destination_chain=destination_chain, destination_asset=destination_asset,
                                    bridge_protocol=bridge_protocol, symbol=symbol,
                                    include_unavailable=include_unavailable, environment=self.environment)

    def pause_status(self, route, *, sides=("source", "destination")) -> PauseStatus:
        """Read every operator pause switch governing ``route`` (a ``Route``, its id, or a ``Plan``), live.

        Both ends are read unless ``sides`` narrows it: the ``pause`` mapping and enrolled router of the
        Aleo warp program (plus the ARC-20 token's ``pause__``), the USDCx bridge and stablecoin pauses,
        ``paused()`` on xReserve and the CCTP transmitter, any ``PausableHook`` / ``PausableIsm`` in the
        Ethereum Mailbox's trees, the Solana token PDA's enrolled router, and Verulink's Aleo bridge/service
        settings and BSC bridge/service pauses. Nothing is cached and the
        result never raises for a pause: ``status.paused`` / ``status.unknown`` say so and
        ``status.reason`` names the switch. ``quote``, ``execute``, ``resume`` and ``complete`` run this same
        check and refuse with ``RoutePausedError`` or ``PauseCheckError``. A far-side EVM chain with no
        configured connection is read over the profile's ``rpc_urls`` or the registry's public endpoints.
        """
        from .pause import PauseReader
        route_id = getattr(route, "route_id", None) or getattr(route, "id", None) or route
        resolved = self.registry.route(route_id)
        with bridge_context("route-status", protocol=resolved.protocol, route_id=resolved.id):
            if (getattr(route, "metadata", {}).get("privateHyperlane") or getattr(route, "private_transfer", False)
                    or getattr(route, "commitment_hex", None)):
                from ._private_registry import reviewed_route
                resolved = reviewed_route(self.registry, resolved)
            return PauseReader(self).status(resolved, sides=tuple(sides))

    def quote(self, *, source_chain: str | None = None, source_asset: str | None = None,
              destination_chain: str | None = None, destination_asset: str | None = None,
              bridge_protocol: str | None = None, route=None, amount=None, amount_atomic=None, recipient: str,
              sender: str | None = None, mint_mode: str | None = None, secret_nonce: str | None = None, cctp=None,
              commitment_hex: str | None = None, private_transfer: bool = False):
        """Price a transfer and get the plan that ``execute`` takes. Nothing is signed.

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
        """
        return _lifecycle.quote(self, source_chain=source_chain, source_asset=source_asset,
                                destination_chain=destination_chain, destination_asset=destination_asset,
                                bridge_protocol=bridge_protocol, route=route, amount=amount,
                                amount_atomic=amount_atomic, recipient=recipient, sender=sender,
                                mint_mode=mint_mode, secret_nonce=secret_nonce,
                                **({"commitment_hex": commitment_hex} if commitment_hex is not None else {}),
                                **({"private_transfer": True} if private_transfer else {}), **({"cctp": cctp} if cctp is not None else {}))

    def execute(self, plan, *, on_checkpoint=None, proving: str = "delegate", mode: str | None = None,
                record: str | None = None, compliance_proofs: ComplianceProofs = None,
                merkle_proof: str | None = None,
                gas_payment_microcredits: int | None = None, secret_nonce: str | None = None,
                dispatch_record: str | None = None, fee_record: Any = None,
                poll_seconds: float = 1.0, timeout_seconds: float = 120.0):
        """Commit funds on the source chain for ``quote.plan`` and return ``Progress``.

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
        """
        if getattr(plan, "transfer_id", "") is None:
            plan = replace(plan, transfer_id=new_transfer_id())
        with bridge_context("execute", plan):
            return _lifecycle.execute(self, plan, on_checkpoint=on_checkpoint, proving=proving, mode=mode,
                                      record=record, compliance_proofs=compliance_proofs, merkle_proof=merkle_proof,
                                      gas_payment_microcredits=gas_payment_microcredits, secret_nonce=secret_nonce,
                                      **({"dispatch_record": dispatch_record} if dispatch_record is not None else {}),
                                      **({"fee_record": fee_record} if fee_record is not None else {}),
                                      poll_seconds=poll_seconds, timeout_seconds=timeout_seconds)

    def get_status(self, plan, receipt):
        """One status refresh (no polling, no signing); returns the same receipt when nothing changed."""
        with bridge_context("status", plan):
            return _lifecycle.get_status(self, plan, receipt)

    def wait(self, progress, *, until=None, poll_seconds: float = 15.0, timeout_seconds: float = 1200.0,
             on_update=None, on_error=None, max_consecutive_errors: int = 5):
        """Poll until the transfer finishes or needs you: stops at ``progress.next``
        in resume / complete / done / failed, or at any status in ``until``.

        A ``PollingTimeoutError`` is NOT a failure — the transfer is still in
        flight; call ``wait`` again or ``recover`` later.  ``on_update`` receives
        each changed ``Progress``.  A transient error (flaky RPC/HTTP transport)
        is retried up to ``max_consecutive_errors`` times, calling ``on_error``
        on each tolerated retry; a non-transient error propagates immediately.
        """
        with bridge_context("wait", getattr(progress, "plan", None)):
            return _lifecycle.wait(self, progress, until=until, poll_seconds=poll_seconds,
                                   timeout_seconds=timeout_seconds, on_update=on_update, on_error=on_error,
                                   max_consecutive_errors=max_consecutive_errors)

    def recover(self, checkpoint, *, approval_replacement=None, destination_tx_id: str | None = None):
        """Rebuild ``Progress`` from a saved checkpoint (``Checkpoint``, dict or JSON) — reads only.

        Re-resolves the route from the live registry and reads chain state once;
        ``progress.next`` then says what to do: ``wait``, ``resume``, ``complete``,
        ``done`` or ``failed``.
        CCTP can adopt an explicitly selected, confirmed ``approval_replacement``;
        its original transaction must be absent and no burn may be submitted.
        Verulink can adopt ``destination_tx_id``, a claim the checkpoint never recorded;
        it is verified against the source packet like any other claim.
        """
        options: dict = {}
        if approval_replacement is not None:
            options["approval_replacement"] = approval_replacement
        if destination_tx_id is not None:
            options["destination_tx_id"] = destination_tx_id
        with bridge_context("recover", **_checkpoint_subject(checkpoint)):
            return _lifecycle.recover(self, checkpoint, **options)

    def resume(self, progress, *, on_checkpoint=None, secret_nonce: str | None = None,
               poll_seconds: float = 1.0, timeout_seconds: float = 120.0, proving: str = "delegate"):
        """Finish an interrupted source submission (``progress.next == "resume"``).

        Rebroadcasts the identical proved Aleo transaction (a duplicate response is
        success) or, on EVM, re-scans history and only then authorizes the single
        missing deposit/dispatch.  Never repeats a confirmed step.  A private
        xReserve deposit for the bridge's own account finds its nonce in the bound
        identity store; pass ``secret_nonce`` only if the deposit was made with one.
        Refuses with ``RoutePausedError`` / ``PauseCheckError`` when a pause
        switch on either end reads paused or cannot be read.
        """
        with bridge_context("resume", getattr(progress, "plan", None)):
            return _lifecycle.resume(self, progress, on_checkpoint=on_checkpoint, secret_nonce=secret_nonce,
                                     poll_seconds=poll_seconds, timeout_seconds=timeout_seconds, proving=proving)

    def complete(self, progress, *, secret_nonce: str | None = None, on_checkpoint=None, proving: str = "delegate",
                 manual_mint: bool = False, merkle_proof: str | None = None):
        """Claim a private Hyperlane, private USDCx, native-USDC CCTP, or public Verulink destination.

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
        """
        options: dict[str, Any] = {"manual_mint": True} if manual_mint else {}
        if merkle_proof is not None:
            options["merkle_proof"] = merkle_proof
        with bridge_context("complete", getattr(progress, "plan", None)):
            return _lifecycle.complete(self, progress, secret_nonce=secret_nonce, on_checkpoint=on_checkpoint,
                                       proving=proving, **options)

    def pending(self) -> list:
        """The in-flight transfers of this profile — every checkpoint in the bound store,
        reconstructed offline (:func:`lifecycle.progress_from_checkpoint`): no network read, so one
        unreachable chain can never hide the others. A malformed checkpoint yields a ``Progress``
        with ``next == "failed"`` and ``error`` set instead of raising; call ``wait()``/``recover()``
        on any entry to refresh it against live chain state.

        Nothing is ever dropped silently. A record this client cannot interpret at all — a route
        that no longer exists, a registry version this build did not write — and a file the store
        could not even read back come back as ``{"next": "failed", "error", "error_type"}`` entries
        (naming the ``checkpoint_id`` or the ``path``) alongside the healthy ``Progress`` objects,
        so a stale or corrupt file can never make a transfer that is still on the wire invisible.
        """
        store = self.checkpoints
        if store is None:
            return []
        loader = getattr(store, "load_checkpoints", None)
        if callable(loader):
            result: Any = loader()
            checkpoints, problems = result.checkpoints, result.errors
        else:
            checkpoints, problems = store.list(), []
        out: list = []
        for cp in checkpoints:
            try:
                out.append(_lifecycle.progress_from_checkpoint(self.registry, cp))
            except BridgeError as exc:
                # No Plan could be rebuilt at all (bad format/version/route): report it, never drop
                # it — an unreadable record may still be a transfer holding somebody's funds.
                out.append({"next": "failed", "error": str(exc), "error_type": type(exc).__name__,
                            "checkpoint_id": cp.id})
        out.extend({"next": "failed", **problem.to_dict()} for problem in problems)
        return out

    # ── constructors ──
    @classmethod
    def from_env(cls, **overrides: Any) -> "Bridge":
        """Everything from the environment (spec §3.3); writes nothing to disk. Overrides: ethereum, solana, registry, checkpoints."""
        unexpected = set(overrides) - {"ethereum", "solana", "registry", "checkpoints", "evm", "private_mint_identities"}
        if unexpected:
            raise TypeError(f"Bridge.from_env() got unexpected overrides: {sorted(unexpected)}")
        private_key = os.environ.get("BRIDGE_PRIVATE_KEY")
        if not private_key:
            raise ConfigurationError("BRIDGE_PRIVATE_KEY is required (an APrivateKey1... string)")
        aleo = build_aleo(os.environ.get("ALEO_ENDPOINT", DEFAULT_ENDPOINT), os.environ.get("ALEO_NETWORK", "mainnet"),
                          private_key, api_key=os.environ.get("ALEO_API_KEY"), consumer_id=os.environ.get("ALEO_CONSUMER_ID"))
        evm = _evm_connections.from_env(overrides.get("evm"), environment=aleo.network_name)
        ethereum = (overrides["ethereum"] if "ethereum" in overrides else
                    ethereum_from_env() if _evm_connections.needs_legacy_environment(evm) else None)
        solana = overrides["solana"] if "solana" in overrides else solana_from_env()
        checkpoints = overrides["checkpoints"] if "checkpoints" in overrides else checkpoints_from_env()
        return cls(aleo, ethereum=ethereum, solana=solana, registry=overrides.get("registry"), checkpoints=checkpoints, evm=evm,
                   private_mint_identities=overrides.get("private_mint_identities"))

    @classmethod
    def from_profile(cls, home: Any = None, *, network: str | None = None, endpoint: str | None = None,
                     ethereum: Any = None, solana: Any = None, evm: Any = None) -> "Bridge":
        """The client for the local profile (spec §3.4), created on first use. *network*/*endpoint* apply only when
        creating. Side-chain connections come from the arguments or the same env variables as ``from_env``;
        a chain neither names falls back to a read-only connection over the profile's ``rpc_urls``."""
        kwargs: dict[str, Any] = {k: v for k, v in (("network", network), ("endpoint", endpoint)) if v is not None}
        profile = Profile.load_or_create(home, **kwargs)
        aleo = build_aleo(profile.endpoint, profile.network, profile.private_key,
                          api_key=os.environ.get("ALEO_API_KEY"), consumer_id=os.environ.get("ALEO_CONSUMER_ID"))
        evm = _evm_connections.from_env(evm, environment=aleo.network_name)
        if ethereum is None and _evm_connections.needs_legacy_environment(evm):
            ethereum = ethereum_from_env()
        ethereum_chain = "ethereum" if aleo.network_name == "mainnet" else "sepolia"
        for chain_id, url in getattr(profile, "rpc_urls", {}).items():       # lowest priority: profile URLs
            if chain_id == ethereum_chain:
                if ethereum is None and ethereum_chain not in evm:
                    ethereum = Ethereum(url)
            elif chain_id not in evm:
                evm[chain_id] = Ethereum(url)
        bridge = cls(aleo, ethereum=ethereum, evm=evm,
                     solana=solana if solana is not None else solana_from_env(),
                     checkpoints=_checkpoints_for_profile(profile))
        bridge.profile = profile
        return bridge


__all__ = ["BALANCE_MAPPING", "Bridge", "balance_program", "build_aleo", "checkpoints_from_env", "ethereum_from_env",
           "parse_uint_literal", "solana_from_env"]
