import json
from pathlib import Path

import pytest

from aleo_bridge import hyperlane as hl
from aleo_bridge.errors import (AmbiguousRouteError, ConfigurationError, InvalidAmountError, InvalidRecipientError,
                                RouteUnavailableError, UnsupportedRouteError)
from aleo_bridge.registry import DEFAULT_REGISTRY as REG
from aleo_bridge.types import DispatchReceipt, Status
from tests.conftest import ETH_GAS_CONFIG, IGP_KEY_ETH

EVM1 = "0x0000000000000000000000000000000000000001"
SOL_SYSTEM = "11111111111111111111111111111111"
ZERO = "aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc"
MAILBOX_STATE = ("{ default_hook: aleo194tz0jmyq8rd9htvnqppqw4jqerk2p2zd8plzn3sxl06wcgsm5pq9fka74, "
                 "required_hook: aleo1yxevh9qgxehej46j7vueplwjcpfdfml2dje3ey4ukzknx7wzasgqnxgq82 }")
ROUTES = [  # veil test/actions/aleoHyperlane.test.ts ROUTES (active four); amount "1" in source decimals
    ("aleo/eth", "hyperlane:aleo/eth->ethereum/eth", "hyp_warp_token_eth_v2.aleo", EVM1, 10**18),
    ("aleo/wbtc", "hyperlane:aleo/wbtc->ethereum/wbtc", "hyp_warp_token_wbtc_v2.aleo", EVM1, 10**8),
    ("aleo/usdt", "hyperlane:aleo/usdt->ethereum/usdt", "hyp_warp_token_usdt_v2.aleo", EVM1, 10**6),
    ("aleo/sol", "hyperlane:aleo/sol->solana/sol", "hyp_warp_token_sol_v2.aleo", SOL_SYSTEM, 10**9),
    # veil PR #169: BAT / USDG / ZEC (BAT→Solana must fit Solana's 8 decimals: 10**10 atomic = 0.00000001 BAT)
    ("aleo/bat", "hyperlane:aleo/bat->ethereum/bat", "hyp_warp_token_bat_v2.aleo", EVM1, 10**18),
    ("aleo/usdg", "hyperlane:aleo/usdg->ethereum/usdg", "hyp_warp_token_usdg_v2.aleo", EVM1, 10**6),
    ("aleo/bat", "hyperlane:aleo/bat->solana/bat", "hyp_warp_token_bat_v2.aleo", SOL_SYSTEM, 10**10),
    ("aleo/usdg", "hyperlane:aleo/usdg->solana/usdg", "hyp_warp_token_usdg_v2.aleo", SOL_SYSTEM, 10**6),
    ("aleo/zec", "hyperlane:aleo/zec->solana/zec", "hyp_warp_token_zec_v2.aleo", SOL_SYSTEM, 10**8),
    # veil PR #231: jitoSOL / NVDAx
    ("aleo/jitosol", "hyperlane:aleo/jitosol->solana/jitosol", "hyp_warp_token_jitosol_v2.aleo", SOL_SYSTEM, 10**9),
    ("aleo/nvdax", "hyperlane:aleo/nvdax->solana/nvdax", "hyp_warp_token_nvdax_v2.aleo", SOL_SYSTEM, 10**8),
    # veil PR #240: HYPE / PAXG / TSLAx / SPYx / QQQx (PAXG→Solana must fit Solana's 6 decimals)
    ("aleo/hype", "hyperlane:aleo/hype->hyperevm/hype", "hyp_warp_token_hype_v2.aleo", EVM1, 10**18),
    ("aleo/paxg", "hyperlane:aleo/paxg->ethereum/paxg", "hyp_warp_token_paxg_v2.aleo", EVM1, 10**18),
    ("aleo/paxg", "hyperlane:aleo/paxg->solana/paxg", "hyp_warp_token_paxg_v2.aleo", SOL_SYSTEM, 10**12),
    ("aleo/tslax", "hyperlane:aleo/tslax->solana/tslax", "hyp_warp_token_tslax_v2.aleo", SOL_SYSTEM, 10**8),
    ("aleo/spyx", "hyperlane:aleo/spyx->solana/spyx", "hyp_warp_token_spyx_v2.aleo", SOL_SYSTEM, 10**8),
    ("aleo/qqqx", "hyperlane:aleo/qqqx->solana/qqqx", "hyp_warp_token_qqqx_v2.aleo", SOL_SYSTEM, 10**8),
]


def _inputs(bridge, route_id, recipient, amount, gas=8174147):
    route = REG.route(route_id)
    src, dst = REG.asset(route.source_asset_id), REG.asset(route.destination_asset_id)
    return bridge.hyperlane.build_transfer_remote_inputs(
        route, recipient=recipient, amount_atomic=amount, gas_payment_microcredits=gas,
        decimals=(route.metadata["aleoLocalDecimals"], route.metadata["aleoRemoteDecimals"]))


# The first transfer input must match the reviewed app_metadata or finalization rejects it.
WARP_APP_METADATA = json.loads((Path(__file__).parent / "fixtures" / "warp-route-app-metadata.json").read_text())


@pytest.mark.parametrize("asset,route_id,program,recipient,amount", ROUTES[4:])
def test_arc22_app_metadata_matches_reviewed_chain_state(bridge, asset, route_id, program, recipient, amount):
    inputs = _inputs(bridge, route_id, recipient, amount, gas=1)
    assert "".join(inputs[0].split()) == "".join(WARP_APP_METADATA[program]["metadata"].split())


def test_pure_helpers():
    assert hl.parse_gas_config(ETH_GAS_CONFIG) == {"gas_overhead": 159337, "exchange_rate": 402, "gas_price": 1000000000}
    with pytest.raises(ConfigurationError, match="malformed"):
        hl.parse_gas_config("{ gas_overhead: 1u128 }")
    assert hl.gas_config_key(REG.route("hyperlane:aleo/eth->ethereum/eth")) == IGP_KEY_ETH
    assert hl.compute_gas_payment(gas_limit=44000, gas_overhead=159337, gas_price=1000000000, exchange_rate=402) == 8174147
    with pytest.raises(ConfigurationError, match="positive u64"):
        hl.compute_gas_payment(gas_limit=0, gas_overhead=0, gas_price=1, exchange_rate=1)
    with pytest.raises(ConfigurationError, match="positive u64"):
        hl.compute_gas_payment(gas_limit=1, gas_overhead=0, gas_price=2**128 - 1, exchange_rate=2**128 - 1)


@pytest.mark.parametrize("asset,route_id,program,recipient,amount", ROUTES)
def test_outbound_route_and_common_shape(bridge, asset, route_id, program, recipient, amount):
    route = REG.route(route_id)
    assert route.meta_str("aleoRouterProgram") == program and route.active
    if asset in ("aleo/bat", "aleo/usdg", "aleo/paxg"):
        # two active withdrawals per asset (Ethereum and Solana): the bare asset is ambiguous, the route id is not
        with pytest.raises(AmbiguousRouteError, match="pass the route"):
            bridge.hyperlane.outbound_route(asset)
        assert bridge.hyperlane._route_for(route) is route == bridge.hyperlane._route_for(route_id)
    else:
        assert bridge.hyperlane.outbound_route(asset).id == route_id
    inputs = _inputs(bridge, route_id, recipient, amount, gas=1)
    assert len(inputs) == 7
    assert inputs[1] == MAILBOX_STATE
    assert inputs[6].count("spender:") == 4 and inputs[6].count("amount: 0u64") == 3 and "amount: 1u64" in inputs[6]
    assert inputs[6].startswith("[{ spender: aleo194tz0jmyq8rd9htvnqppqw4jqerk2p2zd8plzn3sxl06wcgsm5pq9fka74, amount: 1u64 }, { spender: " + ZERO)
    assert inputs[5] == f"{amount}u128"


def test_eth_inputs_match_veil_vector(bridge):
    inputs = _inputs(bridge, "hyperlane:aleo/eth->ethereum/eth", EVM1, 10**18)
    assert inputs[0] == ("{ token_type: 1u8, token_owner: aleo1wq6f6qdqya44avznygz5hae40u3mjg64w0r93a4qfu4utpf8cg9q566f4r, "
                         "ism: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "hook: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "token_id: 133188123661477349522757068766864658505569365361420630212878794317749195359field, "
                         "local_decimals: 18u8, remote_decimals: 18u8 }")
    assert inputs[2] == ("{ domain: 1u32, recipient: [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, "
                         "56u8, 212u8, 71u8, 105u8, 79u8, 92u8, 31u8, 119u8, 58u8, 227u8, 19u8, 44u8, 249u8, 59u8, "
                         "243u8, 11u8, 126u8, 193u8, 250u8, 90u8], gas: 44000u128 }")
    assert inputs[3] == "1u32"
    assert inputs[4] == "[0u128, 1329227995784915872903807060280344576u128]"
    assert inputs[5] == "1000000000000000000u128"
    assert inputs[6] == ("[{ spender: aleo194tz0jmyq8rd9htvnqppqw4jqerk2p2zd8plzn3sxl06wcgsm5pq9fka74, amount: 8174147u64 }, "
                         f"{{ spender: {ZERO}, amount: 0u64 }}, {{ spender: {ZERO}, amount: 0u64 }}, {{ spender: {ZERO}, amount: 0u64 }}]")


def test_wbtc_inputs_match_veil_vector(bridge):
    inputs = _inputs(bridge, "hyperlane:aleo/wbtc->ethereum/wbtc", EVM1, 10**8)
    assert inputs[0] == ("{ token_type: 1u8, token_owner: aleo14jauje2a5sncm9u5t3mt6qqv3eq2hatkddskccs0dvsy35a0x58q0d6f95, "
                         "ism: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "hook: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "token_id: 1505227928464760254508513036497943623956572091841806589002910775534260084309field, "
                         "local_decimals: 8u8, remote_decimals: 8u8 }")
    assert inputs[2] == ("{ domain: 1u32, recipient: [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, "
                         "32u8, 205u8, 200u8, 87u8, 120u8, 183u8, 50u8, 7u8, 63u8, 126u8, 236u8, 239u8, 61u8, 242u8, "
                         "92u8, 13u8, 49u8, 15u8, 135u8, 114u8], gas: 68000u128 }")
    assert inputs[5] == "100000000u128"


def test_usdt_inputs_match_veil_vector(bridge):
    inputs = _inputs(bridge, "hyperlane:aleo/usdt->ethereum/usdt", EVM1, 10**6)
    assert inputs[0] == ("{ token_type: 1u8, token_owner: aleo1l3gwacmjruxryy9c7c4fn0acyzprf29hucrvthw7f63lpyhd5y9srydq8z, "
                         "ism: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "hook: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "token_id: 8295938150000417034830036849466229528602563851235385582732969109393809606969field, "
                         "local_decimals: 6u8, remote_decimals: 18u8 }")
    assert inputs[2] == ("{ domain: 1u32, recipient: [0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, "
                         "60u8, 32u8, 100u8, 215u8, 142u8, 69u8, 120u8, 232u8, 249u8, 54u8, 227u8, 219u8, 66u8, 174u8, "
                         "240u8, 68u8, 227u8, 63u8, 191u8, 49u8], gas: 68000u128 }")
    assert inputs[5] == "1000000u128"


def test_sol_inputs_match_veil_vector(bridge):
    inputs = _inputs(bridge, "hyperlane:aleo/sol->solana/sol", SOL_SYSTEM, 10**9)
    assert inputs[0] == ("{ token_type: 1u8, token_owner: aleo1wr8rfr4ggedjxtg5e23s38zqkgy2j05uc9l8t4akjp5zcw3levpswkwk45, "
                         "ism: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "hook: aleo1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq3ljyzc, "
                         "token_id: 6148061383892805373029428966764338809222769879628268522058032128225601478383field, "
                         "local_decimals: 9u8, remote_decimals: 9u8 }")
    assert inputs[2] == ("{ domain: 1399811149u32, recipient: [112u8, 4u8, 72u8, 22u8, 219u8, 143u8, 68u8, 202u8, "
                         "21u8, 197u8, 236u8, 182u8, 198u8, 142u8, 52u8, 96u8, 142u8, 38u8, 51u8, 113u8, 116u8, "
                         "143u8, 96u8, 123u8, 104u8, 126u8, 97u8, 73u8, 7u8, 6u8, 211u8, 122u8], gas: 300000u128 }")
    assert inputs[3] == "1399811149u32" and inputs[4] == "[0u128, 0u128]" and inputs[5] == "1000000000u128"
    real = _inputs(bridge, "hyperlane:aleo/sol->solana/sol", "8YGT2pZwyZe94qBpGzWfY2TMEVcwaQ1bXAE7YAgpUaM7", 1)
    assert real[4] == "[127878782877948140186055645953777992816u128, 163261512394675613100746600600636171918u128]"


def test_placeholder_usad_route_is_inspectable_but_not_executable(bridge):
    usad = REG.route("hyperlane:aleo/usad->ethereum/usad")
    inputs = bridge.hyperlane.build_transfer_remote_inputs(usad, recipient=EVM1, amount_atomic=1_000_000,
                                                           gas_payment_microcredits=1, decimals=(6, 6))
    assert inputs[3] == "1u32" and inputs[4] == "[0u128, 1329227995784915872903807060280344576u128]" and inputs[5] == "1000000u128"
    assert "gas: 0u128" in inputs[2] and inputs[0].startswith("{ token_type: 0u8, token_owner: aleo1kypwp5m7qtk9mwazgcpg0tq8aal23mnrvwfvug65qgcg9xvsrqgspyjm6n")
    with pytest.raises(RouteUnavailableError, match="not executable"):
        bridge.hyperlane.outbound_route("aleo/usad")
    with pytest.raises(RouteUnavailableError):
        bridge.hyperlane.transfer_remote("aleo/usad", EVM1, amount="1")
    with pytest.raises(RouteUnavailableError):      # four metadata-required ALEO routes, none active
        bridge.hyperlane.outbound_route("aleo/aleo")
    with pytest.raises(UnsupportedRouteError, match="Aleo asset"):
        bridge.hyperlane.outbound_route("ethereum/eth")
    assert bridge.aleo.calls == []


def test_input_validation(bridge):
    route = REG.route("hyperlane:aleo/eth->ethereum/eth")
    kw = dict(recipient=EVM1, amount_atomic=1, gas_payment_microcredits=1, decimals=(18, 18))
    for bad in (0, 1 << 64):
        with pytest.raises(ConfigurationError, match="positive u64"):
            bridge.hyperlane.build_transfer_remote_inputs(route, **{**kw, "gas_payment_microcredits": bad})
    with pytest.raises(InvalidAmountError, match="greater than zero"):
        bridge.hyperlane.build_transfer_remote_inputs(route, **{**kw, "amount_atomic": 0})
    with pytest.raises(InvalidRecipientError, match="ethereum address format"):
        bridge.hyperlane.build_transfer_remote_inputs(route, **{**kw, "recipient": "aleo1" + "a" * 58})
    with pytest.raises(InvalidRecipientError):
        bridge.hyperlane.build_transfer_remote_inputs(REG.route("hyperlane:aleo/sol->solana/sol"), **{**kw, "recipient": EVM1, "decimals": (9, 9)})
    with pytest.raises(InvalidAmountError):
        bridge.hyperlane.transfer_remote("aleo/eth", EVM1, amount="0.1234567890123456789")   # 19 fractional digits


def test_quote_gas_payment_vector(bridge):
    quote = bridge.hyperlane.quote_gas_payment("aleo/eth")
    assert (quote.route_id, quote.gas_limit, quote.gas_overhead, quote.gas_price, quote.exchange_rate, quote.payment_microcredits) == \
        ("hyperlane:aleo/eth->ethereum/eth", 44000, 159337, 1000000000, 402, 8174147)
    assert bridge.aleo.fetched.count("hyp_hook_manager.aleo") >= 1
    sol = bridge.hyperlane.quote_gas_payment("aleo/sol")   # SOL_GAS_CONFIG: (300000+200000)*50000000*1000 // 10**10
    assert (sol.gas_limit, sol.payment_microcredits) == (300000, 2_500_000)


def test_quote_gas_payment_failure_modes(bridge):
    configs = bridge.aleo.mappings["hyp_hook_manager.aleo"]["destination_gas_configs"]
    configs[IGP_KEY_ETH] = "{ gas_overhead: 0u128, exchange_rate: 0u128, gas_price: 0u128 }"
    with pytest.raises(ConfigurationError, match="unpriced"):
        bridge.hyperlane.quote_gas_payment("aleo/eth")
    del configs[IGP_KEY_ETH]
    with pytest.raises(ConfigurationError, match="missing on chain"):
        bridge.hyperlane.quote_gas_payment("aleo/eth")
    with pytest.raises(UnsupportedRouteError):
        bridge.hyperlane.quote_gas_payment("ethereum/eth")


def test_zero_gas_limit_falls_back_to_50000(fake_aleo):
    """A caller's edited Route copy is no longer honoured (routes resolve by id against the bound registry), so
    the zero-gas route has to BE the registry's route for this bridge."""
    from dataclasses import replace

    from aleo_bridge import Bridge
    from aleo_bridge.registry import Registry

    route_id = "hyperlane:aleo/eth->ethereum/eth"
    route = REG.route(route_id)
    zero = replace(route, metadata={**route.metadata, "aleoRemoteRouterGas": "0"})
    registry = Registry(REG.version, REG.chains(), REG.assets(),
                        [zero if r.id == route_id else r for r in REG.routes(include_unavailable=True)])
    bridge = Bridge(fake_aleo, registry=registry)
    for selector in (zero, route_id, "aleo/eth"):
        quote = bridge.hyperlane.quote_gas_payment(selector)
        assert quote.gas_limit == 50_000 and quote.payment_microcredits == (50_000 + 159337) * 1000000000 * 402 // 10**10


def test_transfer_remote_builds_call_with_live_quote(bridge):
    # WBTC shares the Ethereum IGP config (same destination domain 1u32) but carries its own
    # aleoRemoteRouterGas (68000, vs. ETH's 44000); per compute_gas_payment the live quote is
    # (68000 + 159337) * 1_000_000_000 * 402 // 10_000_000_000 == 9138947, not ETH's 8174147.
    call = bridge.hyperlane.transfer_remote("aleo/wbtc", EVM1, amount="0.0001", as_signer=True)
    assert (call.program_id, call.function_name) == ("hyp_warp_token_wbtc_v2.aleo", "transfer_remote_as_signer")
    assert call.inputs[5] == "10000u128" and "amount: 9138947u64" in call.inputs[6]
    assert bridge.aleo.submitted == []                                   # nothing sent until a verb runs
    result = call.delegate(wait=False)
    assert isinstance(result, DispatchReceipt)
    assert (result.transaction_id, result.route_id, result.message_id, result.amount_atomic) == ("at1delegated", "hyperlane:aleo/wbtc->ethereum/wbtc", None, 10_000)
    assert result.receipt.status is Status.SOURCE_CONFIRMING and result.receipt.source_tx_id == "at1delegated"
    assert result.receipt.protocol_state == {"routeId": "hyperlane:aleo/wbtc->ethereum/wbtc", "sourceProgram": "hyp_warp_token_wbtc_v2.aleo",
                                             "sourceFunction": "transfer_remote_as_signer", "amountAtomic": "10000",
                                             "recipient": EVM1, "gasPaymentMicrocredits": "9138947"}
    assert bridge.aleo.calls[-1] == ("hyp_warp_token_wbtc_v2.aleo", "transfer_remote_as_signer", call.inputs)


def test_transfer_remote_pins_explicit_gas_payment(bridge):
    call = bridge.hyperlane.transfer_remote("aleo/eth", EVM1, amount_atomic=1, gas_payment_microcredits=123)
    assert call.function_name == "transfer_remote" and "amount: 123u64" in call.inputs[6]
    assert "hyp_hook_manager.aleo" not in bridge.aleo.fetched          # no quote read when pinned


def test_is_delivered_reads_mailbox_deliveries(bridge):
    assert bridge.hyperlane.is_delivered("0xc7c2c763ef846ff1583d9222d8ecbfc56da2e0cdcc9a63bc4bde51467644794d") is True
    assert bridge.hyperlane.is_delivered(bytes.fromhex("c7c2c763ef846ff1583d9222d8ecbfc56da2e0cdcc9a63bc4bde51467644794d")) is True
    assert bridge.hyperlane.is_delivered("0x" + "00" * 32) is False
    with pytest.raises(ConfigurationError, match="32-byte message id"):
        bridge.hyperlane.is_delivered("0x1234")


@pytest.mark.parametrize("route_id,recipient,domain", [
    ("hyperlane:aleo/bat->ethereum/bat", EVM1, "1u32"),
    ("hyperlane:aleo/bat->solana/bat", SOL_SYSTEM, "1399811149u32"),
    ("hyperlane:aleo/usdg->ethereum/usdg", EVM1, "1u32"),
    ("hyperlane:aleo/usdg->solana/usdg", SOL_SYSTEM, "1399811149u32"),
])
def test_two_destination_assets_are_selected_by_route_through_tier1_and_tier2(bridge, route_id, recipient, domain):
    """Review finding (2026-10-01): the lifecycle used to resolve Aleo legs by ASSET, which BAT and USDG made
    ambiguous. quote()/execute() go by the resolved route; Tier-2 takes the Route or its id."""
    route = REG.route(route_id)
    source = REG.asset(route.source_asset_id)
    from base64 import b64decode
    from aleo_bridge import Bridge, Ethereum, Solana
    from tests.fakes.fake_solana import FakeSolanaClient
    from tests.fakes.fake_web3 import fake_web3
    # Pause checks also read the destination. Keep both destination transports local.
    pda = json.loads((Path(__file__).parent / "fixtures" / "sealevel-token-pda-bat.json").read_text())
    accounts = {REG.route(f"hyperlane:solana/{symbol}->aleo/{symbol}").meta_str("tokenPda"): b64decode(pda["data_base64"])
                for symbol in ("bat", "usdg")}
    bridge = Bridge(bridge.aleo, ethereum=Ethereum(w3=fake_web3()),
                    solana=Solana(client=FakeSolanaClient(accounts=accounts)))
    amount = "0.0001"
    quote = bridge.quote(route=route_id, amount=amount, recipient=recipient)
    assert quote.kind == "aleo-hyperlane" and quote.plan.route_id == route_id and quote.payment_microcredits > 0
    quote_by_route = bridge.quote(route=route, amount=amount, recipient=recipient)
    assert quote_by_route.plan == quote.plan
    gas = bridge.hyperlane.quote_gas_payment(route_id)
    assert gas.route_id == route_id and gas == bridge.hyperlane.quote_gas_payment(route)
    for selector in (route_id, route):
        call = bridge.hyperlane.transfer_remote(selector, recipient, amount=amount, gas_payment_microcredits=gas.payment_microcredits)
        assert call.program_id == route.meta_str("aleoRouterProgram")
        assert call.inputs[3] == domain and call.inputs[5] == f"{10 ** (source.decimals - 4)}u128"
    with pytest.raises(AmbiguousRouteError):
        bridge.hyperlane.transfer_remote(source.id, recipient, amount=amount, gas_payment_microcredits=1)
    with pytest.raises(RouteUnavailableError):
        bridge.hyperlane.transfer_remote("hyperlane:aleo/usad->ethereum/usad", EVM1, amount="1", gas_payment_microcredits=1)
    with pytest.raises(UnsupportedRouteError):
        bridge.hyperlane.transfer_remote("hyperlane:ethereum/bat->aleo/bat", EVM1, amount="1", gas_payment_microcredits=1)
    assert bridge.aleo.calls == [] or all(c[0] != "transact" for c in bridge.aleo.calls)   # nothing broadcast


def test_a_supplied_route_object_is_re_resolved_against_the_live_registry(fake_aleo, bridge):
    """Review finding (PR #75): a ``Route`` passed to transfer_remote/quote_gas_payment was used as given, so a
    Route cached before a registry change (or edited) bypassed the current availability check and could build a
    transfer against stale deployment metadata. Resolution now goes by id through ``bridge.registry``."""
    from dataclasses import replace

    from aleo_bridge import Bridge
    from aleo_bridge.registry import Registry

    route_id = "hyperlane:aleo/bat->solana/bat"
    cached = REG.route(route_id)                      # obtained earlier, while the route was active
    assert cached.active
    # 1. The live registry has since disabled the route: the cached object must not get through.
    disabled = replace(cached, availability="disabled")
    live = Registry(REG.version, REG.chains(), REG.assets(),
                    [disabled if r.id == route_id else r for r in REG.routes(include_unavailable=True)])
    stale_bridge = Bridge(fake_aleo, registry=live)
    for selector in (cached, route_id):
        with pytest.raises(RouteUnavailableError, match="disabled"):
            stale_bridge.hyperlane._route_for(selector)
        with pytest.raises(RouteUnavailableError):
            stale_bridge.hyperlane.quote_gas_payment(selector)
        with pytest.raises(RouteUnavailableError):
            stale_bridge.hyperlane.transfer_remote(selector, SOL_SYSTEM, amount="0.0001", gas_payment_microcredits=1)
    # 2. Edited metadata on a caller's copy is ignored: the registry's own Route is what gets used.
    edited = replace(cached, metadata={**cached.metadata, "aleoRemoteRouterGas": "0", "aleoRouterProgram": "evil.aleo"})
    assert bridge.hyperlane._route_for(edited) is REG.route(route_id)
    call = bridge.hyperlane.transfer_remote(edited, SOL_SYSTEM, amount="0.0001", gas_payment_microcredits=1)
    assert call.program_id == cached.meta_str("aleoRouterProgram") != "evil.aleo"
    # 3. A Route that the live registry does not know at all is refused, not trusted.
    from aleo_bridge.errors import RouteNotFoundError
    with pytest.raises(RouteNotFoundError):
        bridge.hyperlane._route_for(replace(cached, id="hyperlane:aleo/bat->mars/bat"))
    # 4. The lifecycle path (the live registry's own object) is unchanged: identity, no copy.
    assert bridge.hyperlane._route_for(REG.route(route_id)) is REG.route(route_id)
