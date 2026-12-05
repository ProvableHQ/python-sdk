"""Tests for F5 facade: the bound-call verb ladder (aleo.facade.call).

All tests here are FAST and OFFLINE:

* ``authorize`` / ``simulate`` / ``call`` are purely local (no proof, no
  network), so they run for real.
* ``delegate`` is exercised with the DPS submit MOCKED — the main authorization
  is built locally (fast), only the network POST is stubbed.
* ``build_transaction`` / ``transact`` (which prepare a trace against the live
  endpoint and prove) live in the slow e2e suite, not here.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from aleo import Aleo, HTTPProvider
from aleo.mainnet import Program as RawProgram, PrivateKey
from aleo.facade.programs import Program, PreparedCall
from aleo.facade.call import BoundCall, AuthorizationResult, TransactionResult
from aleo.facade.errors import ExecutionError

BASE = "https://api.provable.com/v2"

CREDITS_SOURCE = RawProgram.credits().source


def _client(network: str = "mainnet") -> Aleo:
    return Aleo(HTTPProvider(BASE, network=network))


def _credits_program(a: Aleo) -> Program:
    raw = RawProgram.from_source(CREDITS_SOURCE)
    return Program(a, raw)


def _account(a: Aleo) -> Any:
    return a.account.from_private_key(PrivateKey.random())


def _bound(a: Aleo, acct: Any) -> BoundCall:
    prog = _credits_program(a)
    bc = prog.functions.transfer_public(str(acct.address), 10)
    assert isinstance(bc, BoundCall)
    return bc


# ---------------------------------------------------------------------------
# Wiring: functions.<name>(...) returns a BoundCall (a PreparedCall subclass)
# ---------------------------------------------------------------------------


def test_functions_return_bound_call() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    assert isinstance(bc, BoundCall)
    assert isinstance(bc, PreparedCall)  # inherits F4 coercion + slots
    assert bc.program_id == "credits.aleo"
    assert bc.function_name == "transfer_public"
    assert bc.args == [str(acct.address), "10u64"]
    assert bc.signature == "transfer_public(address, u64)"


# ---------------------------------------------------------------------------
# authorize / simulate / call — local, inspectable
# ---------------------------------------------------------------------------


def test_authorize_builds_authorization_result() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)

    result = bc.authorize(acct)
    assert isinstance(result, AuthorizationResult)
    assert result.function_name == "transfer_public"
    assert result.execution_id is not None
    transitions = result.transitions()
    assert len(transitions) == 1
    assert str(transitions[0].function_name) == "transfer_public"


def test_authorization_result_inspection() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)

    result = bc.authorize(acct)
    outputs = result.outputs
    assert isinstance(outputs, list) and len(outputs) == 1
    decoded = result.decoded()
    assert len(decoded) == 1
    entry = decoded[0]
    assert entry["program"] == "credits.aleo"
    assert entry["function"] == "transfer_public"
    assert isinstance(entry["inputs"], list)
    assert isinstance(entry["outputs"], list)
    # transfer_public produces a single future output.
    assert "transfer_public" in str(entry["outputs"])
    # .raw hatch is the underlying network Authorization.
    assert result.raw is not None
    assert str(result.raw.function_name()) == "transfer_public"


def test_simulate_and_call_are_authorize_aliases() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)

    r_auth = bc.authorize(acct)
    r_sim = bc.simulate(acct)
    r_call = bc.call(acct)
    # Equal in every observable, structure-level way (raw strings differ only
    # by per-authorize randomness).
    for other in (r_sim, r_call):
        assert other.function_name == r_auth.function_name
        assert len(other.transitions()) == len(r_auth.transitions())
        assert other.decoded()[0]["program"] == r_auth.decoded()[0]["program"]
        assert other.decoded()[0]["function"] == r_auth.decoded()[0]["function"]


# ---------------------------------------------------------------------------
# Account defaulting
# ---------------------------------------------------------------------------


def test_authorize_uses_default_account() -> None:
    a = _client()
    acct = _account(a)
    a.default_account = acct
    bc = _bound(a, acct)

    result = bc.authorize()  # no account arg → default_account
    assert result.function_name == "transfer_public"


def test_authorize_errors_without_account() -> None:
    a = _client()
    acct = _account(a)
    a.default_account = None
    bc = _bound(a, acct)
    with pytest.raises(ValueError, match="default_account is not set"):
        bc.authorize()


# ---------------------------------------------------------------------------
# delegate — DPS submit MOCKED
# ---------------------------------------------------------------------------


def _mock_submit(a: Aleo) -> MagicMock:
    """Replace the network client's submit_proving_request with a mock."""
    mock = MagicMock(return_value={"transaction_id": "at1mockdelegate"})
    a._client.submit_proving_request = mock  # type: ignore[attr-defined]
    return mock


def test_delegate_default_fee_master_pays() -> None:
    """DEFAULT: fee_authorization=None → the prover's fee master pays."""
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    mock = _mock_submit(a)

    out = bc.delegate(acct)

    assert out == {"transaction_id": "at1mockdelegate"}
    mock.assert_called_once()
    request = mock.call_args.args[0]
    # The submitted ProvingRequest carries NO fee authorization by default.
    assert request.fee_authorization() is None
    # …and the main authorization is the transfer_public call.
    assert str(request.authorization().function_name()) == "transfer_public"
    assert request.broadcast is True


def test_delegate_broadcast_flag_propagates() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    mock = _mock_submit(a)

    bc.delegate(acct, broadcast=False)
    request = mock.call_args.args[0]
    assert request.broadcast is False
    assert request.fee_authorization() is None


def test_delegate_pay_own_fee_attaches_fee_authorization() -> None:
    """pay_own_fee=True → a self-paid public fee authorization is attached.

    Binding a self-paid fee needs the execution id, which normally comes from a
    real prove (slow + network).  We wrap the real ``Process`` in a light shim
    that stubs only the network-touching execute/prepare/prove-execution chain
    and delegates ``authorize_fee_public`` / ``execution_cost`` to the real
    process, so the produced fee authorization is genuine.
    """
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    mock = _mock_submit(a)

    from aleo.mainnet import Field

    real_process = a.process

    class _FakeExecution:
        @property
        def execution_id(self) -> Any:
            return Field.zero()

    class _FakeTrace:
        def prepare(self, _query: Any) -> None:
            return None

        def prove_execution(self, _locator: str, block_height: Any = None) -> Any:
            return _FakeExecution()

    class _ProcessShim:
        def authorize(self, *args: Any) -> Any:
            return real_process.authorize(*args)

        def execute(self, _auth: Any) -> Any:
            return (None, _FakeTrace())

        def execution_cost(self, _execution: Any, block_height: Any = None) -> Any:
            self.cost_heights.append(block_height)
            return (1000, (900, 100))

        cost_heights: list = []

        def authorize_fee_public(self, *args: Any) -> Any:
            return real_process.authorize_fee_public(*args)

    # Swap the lazily-cached process for the shim (property returns _process).
    shim = _ProcessShim()
    a._process = shim  # type: ignore[attr-defined]
    # The fee estimate must be priced under the consensus version in force
    # at the chain head (a tx is judged at its inclusion height), so the
    # facade passes the latest height through to execution_cost.
    a.network.get_latest_height = lambda: 4242  # type: ignore[method-assign]

    bc.delegate(acct, pay_own_fee=True)
    request = mock.call_args.args[0]
    # A real (public) fee authorization is now attached.
    fee_auth = request.fee_authorization()
    assert fee_auth is not None
    assert fee_auth.is_fee_public() is True
    assert shim.cost_heights == [4242]


# ---------------------------------------------------------------------------
# Private fee with no record provider → clear facade error
# ---------------------------------------------------------------------------


def test_private_fee_without_record_provider_errors() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    # As of F6 record_provider defaults to aleo.records; the "no provider"
    # error path requires the user to have explicitly cleared it.
    a.record_provider = None
    assert a.record_provider is None

    # Reach the fee-sourcing directly (avoids proving): resolve a private fee
    # record with no provider set.
    with pytest.raises(ExecutionError, match="record provider"):
        bc._resolve_fee_record(None)


# ---------------------------------------------------------------------------
# decode_transition on a locally-built transition (fast, no prove)
# ---------------------------------------------------------------------------


def test_decode_transition_on_transition_object() -> None:
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    auth = bc.authorize(acct)
    transition = auth.transitions()[0]

    decoded = a.decode_transition(transition)
    assert decoded["program"] == "credits.aleo"
    assert decoded["function"] == "transfer_public"
    assert isinstance(decoded["inputs"], list)
    assert isinstance(decoded["outputs"], list)


def test_decode_transition_by_tx_id_uses_network() -> None:
    """A string id fetches the tx via network.get_transaction_object and decodes a transition."""
    a = _client()
    acct = _account(a)
    bc = _bound(a, acct)
    transition = bc.authorize(acct).transitions()[0]
    tid = str(transition.id)

    fake_tx = MagicMock()
    fake_tx.transitions.return_value = [transition]
    # decode_transition now routes through the network module
    a.network.get_transaction_object = MagicMock(return_value=fake_tx)  # type: ignore[attr-defined]

    decoded = a.decode_transition(tid)
    assert decoded["function"] == "transfer_public"
    a.network.get_transaction_object.assert_called_once_with(tid)  # type: ignore[attr-defined]


def test_decode_transition_by_id_404_raises_transaction_not_found() -> None:
    """A string id that resolves to a 404 raises TransactionNotFound."""
    from aleo.facade.errors import TransactionNotFound

    a = _client()
    a.network.get_transaction_object = MagicMock(  # type: ignore[attr-defined]
        side_effect=TransactionNotFound("at1fake")
    )
    with pytest.raises(TransactionNotFound):
        a.decode_transition("at1fake")


def test_current_height_follows_the_real_network_only() -> None:
    """A devnode or custom node runs its own activation schedule, so its
    height must not be mapped through the SDK's network table (a devnode at
    height 40 would be priced under V1 and drain its account — seen in the
    devnode lifecycle tier).  Hosted API → chain head; a self-hosted node
    deep into the real chain → chain head (between a snarkvm release
    scheduling a version and its activation, the newest *scheduled* version
    would misprice fees and mis-version proofs); a tiny-height node → None,
    which the bindings resolve to the newest scheduled version."""
    from types import SimpleNamespace as NS
    from aleo._client_common import REAL_NETWORK_MIN_HEIGHT
    from aleo.facade.call import BoundCall

    def fake(url: str, height: Any = 4242) -> Any:
        def latest() -> int:
            if isinstance(height, Exception):
                raise height
            return height
        return NS(_client=NS(_provider=NS(url=url), network=NS(get_latest_height=latest)))

    assert BoundCall._current_height(fake("https://edge.provable.com/api")) == 4242
    assert BoundCall._current_height(fake("https://api.provable.com/v2")) == 4242
    assert BoundCall._current_height(fake("http://127.0.0.1:3030")) is None            # devnode
    assert BoundCall._current_height(fake("http://127.0.0.1:3030", REAL_NETWORK_MIN_HEIGHT - 1)) is None
    assert BoundCall._current_height(fake("https://my-node.example.com", REAL_NETWORK_MIN_HEIGHT)) == REAL_NETWORK_MIN_HEIGHT
    assert BoundCall._current_height(fake("https://my-node.example.com", 22_782_261)) == 22_782_261
    # A failed read raises: None would price under the newest SCHEDULED
    # version, which a real network does not enforce before activation.
    for url in ("https://edge.provable.com/api", "https://my-node.example.com"):
        with pytest.raises(RuntimeError, match="down"):
            BoundCall._current_height(fake(url, RuntimeError("down")))


@pytest.mark.asyncio
async def test_async_current_height_matches_sync_gating() -> None:
    from types import SimpleNamespace as NS
    from aleo._client_common import REAL_NETWORK_MIN_HEIGHT
    from aleo.facade.async_client import AsyncBoundCall

    def fake(url: str, height: Any = 4242) -> Any:
        async def latest() -> int:
            if isinstance(height, Exception):
                raise height
            return height
        return NS(_client=NS(_provider=NS(url=url), network=NS(get_latest_height=latest)))

    assert await AsyncBoundCall._current_height(fake("https://edge.provable.com/api")) == 4242
    assert await AsyncBoundCall._current_height(fake("http://127.0.0.1:3030")) is None
    assert await AsyncBoundCall._current_height(fake("https://my-node.example.com", REAL_NETWORK_MIN_HEIGHT)) == REAL_NETWORK_MIN_HEIGHT
    with pytest.raises(RuntimeError, match="down"):
        await AsyncBoundCall._current_height(fake("https://my-node.example.com", RuntimeError("down")))
