"""Reviewed Sepolia <-> Aleo testnet ETH Hyperlane deployment (extends ``DEFAULT_REGISTRY``).

Matches Veil ``examples/testnet-eth-registry.ts`` at ``90c2c36de``. Mainnet private Hyperlane
routes live directly in :data:`~aleo_bridge.registry.DEFAULT_REGISTRY`.
"""
from __future__ import annotations

from dataclasses import replace

from . import _registry_data as data
from .registry import DEFAULT_REGISTRY, Locator, Privacy, Registry, Route, validate_registry

_TEST_WARP = Locator("aleo-program", "test_hyp_warp_token_eth_v2.aleo",
                     "aleo1lmdxa8hgfwmdn7llh60k36j870jsmsc3wy6dmltu8enwpa4fsvyskdh4sg")
_ZERO = "aleo1" + "q" * 52 + "3ljyzc"
_TOOLKIT_COMMIT = "463c16a0a0b9a93e7aac678146518a5d5e9d7876"
_FREEZELIST = "shield_arc22_freezelist.aleo"


def _sepolia_eth_metadata() -> dict:
    router = "0x7c4aAAaB1f846881af95f5736d127F3F3F07F25F"
    hook = "aleo175xvd3uqmswt9ckt2d4drnxrqu8gzuzz3u3cjlt3cxhru74d2qqsnf5t46"
    raw = bytes.fromhex(router[2:]).rjust(32, b"\0")
    return {
        "sourceChainId": 11155111, "destinationDomain": 1617853565, "routerType": "native",
        "routerAddress": router, "destinationRouter": f"{_TEST_WARP.value}/{_TEST_WARP.token_id}",
        "mailboxAddress": "0xfFAEF09B3cd11D9b20d1a19bECca54EEC2884766",
        "interchainGasPaymaster": "0x6f2756380FD49228ae25Aa7F2817993cB74Ecc56",
        "interchainSecurityModule": "0x" + "0" * 40,
        "registryCommit": "418056e21734d26a7d14692e0ec5e902cc9e86bf",
        "privateMintEncoding": "address_commitment_v1",
        "privateMintAbi": "claim_private_v1",
        "privateMintProgram": _TEST_WARP.value,
        "privateMintMapping": "claimable",
        "privateMintFreezelistProgram": _FREEZELIST,
        "privateMintCommit": _TOOLKIT_COMMIT,
        "aleoRouterProgram": _TEST_WARP.value, "aleoDestinationDomain": 11155111,
        "aleoTokenType": "1", "aleoLocalDecimals": 18, "aleoRemoteDecimals": 18,
        "aleoTokenOwner": "aleo1yr3k99my65ec7a97a9n8tqqmr7ef687x3vthv68ezats30hcgvgs2f8ac5",
        "aleoTokenId": "4303445653646867681585384360733743097743350158501737605273465632410968185598field",
        "aleoIsm": _ZERO, "aleoHook": _ZERO,
        "aleoRemoteRouterRecipient": "[" + ", ".join(f"{b}u8" for b in raw) + "]",
        "aleoRemoteRouterGas": "60000", "aleoMailboxProgram": "test_hyp_mailbox.aleo",
        "aleoHookManagerProgram": "test_hyp_hook_manager.aleo", "aleoMailboxDefaultHook": hook,
        "aleoMailboxRequiredHook": "aleo1k45pt4auhdr27hlep9pg47w82nn7vzt2g8tmcxc4gpas25fdrugsapnyvh",
        "aleoPlaceholderConfiguration": False,
        "aleoPrivateTransferAbi": "transfer_remote_private_v1",
        "aleoPrivateTransferCommit": _TOOLKIT_COMMIT,
        "aleoPrivateTransferFeeMapping": "private_transfer_fee_bps__",
        "aleoPrivateTransferFeeKey": "false",
        "aleoPrivateTransferExecutionVerified": True,
        "aleoPrivateTransferTokenProgram": "test_arc20_eth.aleo",
        "aleoPrivateTransferFreezelistProgram": _FREEZELIST,
        "aleoPrivateTransferPauseMapping": "bridge_pause",
        "aleoPrivateTransferPauseKey": "true",
        **{f"aleoAllowanceSpender{i}": hook if i == 0 else _ZERO for i in range(4)},
        **{f"aleoAllowanceAmount{i}": "0" for i in range(4)},
    }


def _build_testnet_eth_registry() -> Registry:
    base = DEFAULT_REGISTRY
    assets = [
        *base.assets(),
        replace(base.asset("ethereum/eth"), id="sepolia/eth", chain_id="sepolia"),
        replace(base.asset("aleo/eth"), id="aleo-testnet/eth", chain_id="aleo-testnet",
                locator=_TEST_WARP, privacy=Privacy("arc22", "test_arc20_eth.aleo")),
    ]
    meta = _sepolia_eth_metadata()
    source = f"https://github.com/ProvableHQ/aleo-dev-toolkit/tree/{_TOOLKIT_COMMIT}/examples/hyperlane-bridge"
    routes = [
        *base.routes(include_unavailable=True),
        Route("hyperlane:sepolia/eth->aleo-testnet/eth", "hyperlane", "testnet",
              "sepolia/eth", "aleo-testnet/eth", "active", "ETH/aleotestnet", source, meta),
        Route("hyperlane:aleo-testnet/eth->sepolia/eth", "hyperlane", "testnet",
              "aleo-testnet/eth", "sepolia/eth", "active", "ETH/aleotestnet", source, meta),
    ]
    return validate_registry(Registry("2026-12-23.testnet-private-eth.1", base.chains(), assets, routes,
                                      data.PUBLIC_READ_RPC_URLS))


TESTNET_ETH_REGISTRY = _build_testnet_eth_registry()

__all__ = ["TESTNET_ETH_REGISTRY"]
