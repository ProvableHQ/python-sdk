"""Opt-in Hyperlane deployment snapshot. Keep the public registry usable for old checkpoints."""
from dataclasses import replace

from . import _registry_data as data
from .registry import DEFAULT_REGISTRY, Locator, Privacy, Registry, Route, validate_registry

_USDT = Locator("aleo-program", "hyp_warp_token_usdt_v3.aleo",
                "aleo1k2n4g0wr9ndczuqcut7l38njknck8nd2m5x2d6lx94pad8765sqqrqggjv")
_TEST = Locator("aleo-program", "test_hyp_warp_token_eth_v2.aleo",
                "aleo1lmdxa8hgfwmdn7llh60k36j870jsmsc3wy6dmltu8enwpa4fsvyskdh4sg")
_ZERO = "aleo1" + "q" * 52 + "3ljyzc"


def _sepolia() -> dict:
    # Veil examples/testnet-eth-registry.ts, reviewed against the Sepolia deployment.
    router = "0x7c4aAAaB1f846881af95f5736d127F3F3F07F25F"
    hook = "aleo175xvd3uqmswt9ckt2d4drnxrqu8gzuzz3u3cjlt3cxhru74d2qqsnf5t46"
    raw = bytes.fromhex(router[2:]).rjust(32, b"\0")
    return {
        "sourceChainId": 11155111, "destinationDomain": 1617853565, "routerType": "native",
        "routerAddress": router, "destinationRouter": f"{_TEST.value}/{_TEST.token_id}",
        "mailboxAddress": "0xfFAEF09B3cd11D9b20d1a19bECca54EEC2884766",
        "interchainGasPaymaster": "0x6f2756380FD49228ae25Aa7F2817993cB74Ecc56",
        "interchainSecurityModule": "0x" + "0" * 40,
        "registryCommit": "418056e21734d26a7d14692e0ec5e902cc9e86bf",
        "privateHyperlane": True, "aleoRouterProgram": _TEST.value, "aleoDestinationDomain": 11155111,
        "aleoTokenType": "1", "aleoLocalDecimals": 18, "aleoRemoteDecimals": 18,
        "aleoTokenOwner": "aleo1yr3k99my65ec7a97a9n8tqqmr7ef687x3vthv68ezats30hcgvgs2f8ac5",
        "aleoTokenId": "4303445653646867681585384360733743097743350158501737605273465632410968185598field",
        "aleoIsm": _ZERO, "aleoHook": _ZERO,
        "aleoRemoteRouterRecipient": "[" + ", ".join(f"{b}u8" for b in raw) + "]",
        "aleoRemoteRouterGas": "60000", "aleoMailboxProgram": "test_hyp_mailbox.aleo",
        "aleoHookManagerProgram": "test_hyp_hook_manager.aleo", "aleoMailboxDefaultHook": hook,
        "aleoMailboxRequiredHook": "aleo1k45pt4auhdr27hlep9pg47w82nn7vzt2g8tmcxc4gpas25fdrugsapnyvh",
        "aleoPlaceholderConfiguration": False,
        **{f"aleoAllowanceSpender{i}": hook if i == 0 else _ZERO for i in range(4)},
        **{f"aleoAllowanceAmount{i}": "0" for i in range(4)},
    }


def _private_route(route: Route) -> Route:
    if route.protocol != "hyperlane" or not route.active or route.environment != "mainnet":
        return route
    aleo = DEFAULT_REGISTRY.asset(route.source_asset_id if route.source_asset_id.startswith("aleo/")
                                  else route.destination_asset_id)
    if not aleo.privacy or not aleo.locator or route.metadata.get("aleoPlaceholderConfiguration"):
        return route
    meta = dict(route.metadata, privateHyperlane=True, aleoRouterProgram=aleo.locator.value)
    if aleo.id == "aleo/usdt":
        meta = {k: v.replace(aleo.locator.value, _USDT.value) if isinstance(v, str) else v
                for k, v in meta.items() if not k.startswith("aleoSample")}
        meta.update(destinationRouter=f"{_USDT.value}/{_USDT.token_id}",
                    aleoTokenOwner="aleo1uq6qflrmqpmzj4wexqfvfsahdsenfvhzpeffhv08hwqmraxzt59sw3krpa",
                    aleoTokenId="291271808523241830038895555606968818070777308163168944418747769605774944178field")
    return replace(route, metadata=meta)


def _snapshot() -> Registry:
    base = DEFAULT_REGISTRY
    assets = [replace(a, locator=_USDT, privacy=Privacy("arc22", "shield_arc22_usdt.aleo"))
              if a.id == "aleo/usdt" else a for a in base.assets()]
    assets.extend([replace(base.asset("ethereum/eth"), id="sepolia/eth", chain_id="sepolia"),
                   replace(base.asset("aleo/eth"), id="aleo-testnet/eth", chain_id="aleo-testnet",
                           locator=_TEST, privacy=Privacy("arc20", "test_arc20_eth.aleo"))])
    routes = [_private_route(r) for r in base.routes(include_unavailable=True)]
    for src, dst in [("sepolia/eth", "aleo-testnet/eth"), ("aleo-testnet/eth", "sepolia/eth")]:
        routes.append(Route(f"hyperlane:{src}->{dst}", "hyperlane", "testnet", src, dst, "active",
                            "ETH/aleotestnet", "https://github.com/ProvableHQ/aleo-dev-toolkit", _sepolia()))
    reviewed = []
    for route in routes:
        if not route.metadata.get("privateHyperlane"):
            reviewed.append(route)
            continue
        inbound = route.destination_asset_id.startswith("aleo")
        asset_id = route.destination_asset_id if inbound else route.source_asset_id
        asset = next(a for a in assets if a.id == asset_id)
        assert asset.locator and asset.privacy
        meta = dict(route.metadata)
        commit = ("463c16a0a0b9a93e7aac678146518a5d5e9d7876" if route.environment == "testnet"
                  else "90c2c36de4d32df275d85ba2a1e50d3ea335c7a9")  # Veil PR 223
        if inbound:
            meta.setdefault("destinationRouter", f"{asset.locator.value}/{asset.locator.token_id}")
            meta.update(privateMintEncoding="address_commitment_v1", privateMintAbi="claim_private_v1",
                        privateMintProgram=asset.locator.value, privateMintMapping="claimable",
                        privateMintFreezelistProgram="shield_arc22_freezelist.aleo", privateMintCommit=commit)
        else:
            meta.update(aleoPrivateTransferAbi="transfer_remote_private_v1", aleoPrivateTransferCommit=commit,
                        aleoPrivateTransferFeeMapping="private_transfer_fee_bps__", aleoPrivateTransferFeeKey="false",
                        aleoPrivateTransferTokenProgram=asset.privacy.program,
                        aleoPrivateTransferFreezelistProgram="shield_arc22_freezelist.aleo",
                        aleoPrivateTransferPauseMapping="bridge_pause", aleoPrivateTransferPauseKey="true")
        reviewed.append(replace(route, metadata=meta))
    return validate_registry(Registry(base.version + ".private-hyperlane.1", base.chains(), assets, reviewed,
                                      data.PUBLIC_READ_RPC_URLS))


PRIVATE_HYPERLANE_REGISTRY = _snapshot()


def _fingerprints(registry: Registry) -> dict[str, str]:
    from ._registry_compatibility import route_fingerprint
    return {r.id: route_fingerprint(registry, r.id) for r in registry.routes(bridge_protocol="hyperlane")}


_REVIEWED = {r.version: _fingerprints(r) for r in (DEFAULT_REGISTRY, PRIVATE_HYPERLANE_REGISTRY)}


def reviewed_route(registry: Registry, route: Route) -> Route:
    """Resolve the private counterpart only for a reviewed deployment."""
    from ._registry_compatibility import route_fingerprint
    from .errors import ConfigurationError

    pinned = PRIVATE_HYPERLANE_REGISTRY.route(route.id)
    if (not pinned.metadata.get("privateHyperlane")
            or route_fingerprint(registry, route.id) != _REVIEWED.get(registry.version, {}).get(route.id)
            or route_fingerprint(PRIVATE_HYPERLANE_REGISTRY, route.id)
            != _REVIEWED[PRIVATE_HYPERLANE_REGISTRY.version].get(route.id)):
        raise ConfigurationError("No reviewed private Hyperlane deployment for this route")
    return pinned
