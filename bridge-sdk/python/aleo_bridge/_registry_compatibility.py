"""Accept old saved transfers only when their reviewed deployment remains identical.

A plan or checkpoint records the registry version it was prepared against. A newer client
accepts it when the version is its own, or when the version is a reviewed prior snapshot AND
the route's deployment fingerprint (route + both assets + both chains' protocol domain) still
equals what that snapshot pinned — so a label can never smuggle a changed deployment, and a
saved discovery-only plan cannot become executable merely by being loaded against a snapshot
that activated its route. An older client never accepts a newer version (upgrade recovery
services before applications that write checkpoints with the new registry).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from .errors import BridgeError

if TYPE_CHECKING:
    from .registry import Registry

LEGACY_VERSION = "2026-08-31.solana-deposits.1"
PREVIOUS_VERSION = "2026-09-28.cctp-arc.1"
PRE_VERULINK_VERSION = "2026-09-30.hyperlane-bat-usdg-zec.1"
PRE_JITOSOL_NVDAX_VERSION = "2026-11-04.verulink-bsc.1"
PRE_OWNER_METADATA_VERSION = "2026-12-04.hyperlane-nvdax.1"
PRE_SET_B_VERSION = "2026-12-07.hyperlane-owner-metadata.1"
PRE_PRIVATE_HYPERLANE_VERSION = "2026-12-10.hyperlane-set-b-admin-owners.1"
CURRENT_VERSION = "2026-12-23.hyperlane-private-mainnet.1"

# Additive private Hyperlane activation metadata does not change public transfer wire bytes;
# strip only these keys when validating compatibility against prior snapshots (mirrors veil compatibility.ts).
_ADDITIVE_PRIVATE_HYPERLANE_KEYS = frozenset({
    "privateMintEncoding",
    "privateMintAbi",
    "privateMintProgram",
    "privateMintMapping",
    "privateMintFreezelistProgram",
    "privateMintCommit",
    "aleoPrivateTransferAbi",
    "aleoPrivateTransferCommit",
    "aleoPrivateTransferFeeMapping",
    "aleoPrivateTransferFeeKey",
    "aleoPrivateTransferExecutionVerified",
    "aleoPrivateTransferTokenProgram",
    "aleoPrivateTransferFreezelistProgram",
    "aleoPrivateTransferPauseMapping",
    "aleoPrivateTransferPauseKey",
})
_SOLANA_SOL_DESTINATION_ROUTER = (
    "hyp_warp_token_sol_v2.aleo/aleo1aa0zt0vg9uwknekpqeefkvad55swp7833wc5crp2prv0lm4djuxs5r7k6v"
)


def route_fingerprint(registry: Registry, route_id: str) -> str:
    route = registry.route(route_id)
    assets = [registry.asset(route.source_asset_id), registry.asset(route.destination_asset_id)]
    chains: list[dict[str, Any]] = []
    for asset in assets:
        chain = asdict(registry.chain(asset.chain_id))
        domains = chain["protocol_domains"]
        # Sepolia's original deployment used Ethereum's Circle domain; it is now explicit.
        if chain["id"] == "sepolia" and route.protocol == "xreserve" and "xreserve" not in domains:
            domains["xreserve"] = 0
        # HyperEVM gained its Hyperlane domain with HYPE; the discovery-only ALEO routes predate it.
        if chain["id"] == "hyperevm" and route.deployment_id == "ALEO/aleo" and domains.get("hyperlane") == 999:
            del domains["hyperlane"]
        chain["protocol_domains"] = {route.protocol: domains[route.protocol]} if route.protocol in domains else {}
        chains.append(chain)
    route_dict = asdict(route)
    if isinstance(route_dict.get("metadata"), dict):
        route_dict["metadata"] = {
            k: v for k, v in route_dict["metadata"].items()
            if k not in _ADDITIVE_PRIVATE_HYPERLANE_KEYS
            and not (route.id == "hyperlane:solana/sol->aleo/sol"
                     and k == "destinationRouter" and v == _SOLANA_SOL_DESTINATION_ROUTER)
        }
    snapshot = {"route": route_dict, "assets": [asdict(a) for a in assets], "chains": chains}
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def is_registry_version_compatible(registry: Registry, version: str | None, route_id: str | None) -> bool:
    """Whether a plan/checkpoint saved under *version* may use *registry*'s *route_id*.

    Exact version: yes. A reviewed prior snapshot (:data:`LEGACY_VERSION`, :data:`PREVIOUS_VERSION`,
    etc.): only when that snapshot pinned the route and the live fingerprint still matches it.
    A custom extension registry (e.g. :data:`TESTNET_ETH_REGISTRY`) also accepts unchanged
    :data:`CURRENT_VERSION` routes whose live fingerprint matches :data:`DEFAULT_REGISTRY`.
    Anything else — an unknown label, a newer version than this client's, a route the snapshot
    did not have (or had with a different deployment / availability) — is incompatible.
    """
    if route_id is None or version is None:
        return False
    if version == registry.version:
        return True
    if version == CURRENT_VERSION:
        from .registry import DEFAULT_REGISTRY
        if registry.version == DEFAULT_REGISTRY.version:
            return True
        if registry.version == "2026-12-23.testnet-private-eth.1":
            try:
                return route_fingerprint(registry, route_id) == route_fingerprint(DEFAULT_REGISTRY, route_id)
            except (BridgeError, TypeError, ValueError, KeyError):
                return False
        return False
    pinned = KNOWN_ROUTE_HASHES.get(version)
    if pinned is None or route_id not in pinned:
        return False
    try:
        return route_fingerprint(registry, route_id) == pinned[route_id]
    except (BridgeError, TypeError, ValueError, KeyError):
        return False


# Generated from the captured Python registry at 1c0935dbd6532319f0b5e3967320dbcbe0827a23
# (tests/fixtures/registry-2026-08-31-python.json).
LEGACY_ROUTE_HASHES: dict[str, str] = {
    "xreserve:ethereum/usdc->aleo/usdcx": "4ed8a326a8fe3cb284648e17b9e319a1b484abc2013a85dd77d257120fd2276f",
    "xreserve:aleo/usdcx->ethereum/usdc": "09da7909d1bf2cf378dc2554669b0245a400eb658b601ee2b3509389a91d2069",
    "xreserve:sepolia/usdc->aleo-testnet/usdcx": "b0c21c2818c11fd0f44eb4b756f35f67eb269a0ae3561cceda9b13ef000701b0",
    "xreserve:aleo-testnet/usdcx->sepolia/usdc": "f98f69e1c00b1b235aba49d1bfaf0dba293749141463683dedcf3ede3ab2c0fb",
    "hyperlane:ethereum/eth->aleo/eth": "20373a6cd79a46cfa81f15c96afff141391b8d63c5590a1c66a39e952526e701",
    "hyperlane:aleo/eth->ethereum/eth": "f8a90521d79b34e3a5e34608f0857c365d0a2dd7f0a4fd38bab87c0f201fd2fa",
    "hyperlane:ethereum/wbtc->aleo/wbtc": "9ebcfd2052464d50952a7a0df297dac6c949839473f51afe733c3a32e6b55188",
    "hyperlane:aleo/wbtc->ethereum/wbtc": "a815111fe419154f1dba77b34f49a491b59593811c38eb4b1e6439880bc050f9",
    "hyperlane:ethereum/usdt->aleo/usdt": "17126cfffa855c9e56173290a196596b178753e61b3c00ec9ffe401bf4395770",
    "hyperlane:aleo/usdt->ethereum/usdt": "40aeb94f3c007034cb2235f6f65fcd16a0a34d33e129d891b69d0c606b1e0b83",
    "hyperlane:solana/sol->aleo/sol": "f8dccf00884bf41dc4ae702ec40366dacc47c65c2aa5985e7638ad11139098fc",
    "hyperlane:aleo/sol->solana/sol": "ae205673cb91518ec0e6aeea2a465bd15450e880809ee642226640690e461f80",
    "hyperlane:aleo/aleo->ethereum/aleo": "c940558ced6095dae81a41ab135ae0dece301d753321bf5530052c3927a91e24",
    "hyperlane:ethereum/aleo->aleo/aleo": "748b567a881f9de2d5802cb02d23e699dbd47fb17966522260cfce17f83fe4e4",
    "hyperlane:aleo/aleo->solana/aleo": "71a29407848f09605d8d611f678a0531803a40e982f9976c85bae4fa775e7075",
    "hyperlane:solana/aleo->aleo/aleo": "32a57bb81118f958ead32837eaed1c3252042a614ef147537c165c1bcf7847fc",
    "hyperlane:aleo/aleo->base/aleo": "622ad27af392b5992ca2083d1c9b73cff768b3b3c5630391bd1be582ccf3ff8d",
    "hyperlane:base/aleo->aleo/aleo": "01f12d5cc78e7d734a370be742f131eeb7955e4bfce5fc3f0ceb4ed5c144ec6a",
    "hyperlane:aleo/aleo->hyperevm/aleo": "f4035f8b63001f7dacb78ef7e0cf4f5b3ecbc4c426ff1455f91aca01dd277118",
    "hyperlane:hyperevm/aleo->aleo/aleo": "317af78d3ae408f373da6dba0aa561183ce2b854e4b0a1f9424247ef905578a7",
    "hyperlane:ethereum/usad->aleo/usad": "98f6bfba28a1011526f5ec58b8e30ce6526363502ff333fd218c3d8e8375e7eb",
    "hyperlane:aleo/usad->ethereum/usad": "a23c9db907e33e2d5da5bfbf9061c616a9ac4d9e5bc05495e02c05d4a013efe8"
}

# Generated from the captured Python registry at dba135bec7f88585952e16ee39a5e765f30f50de
# (tests/fixtures/registry-2026-09-28-python.json), the snapshot immediately preceding the
# BAT/USDG/ZEC rollout. The ten routes that rollout added are deliberately absent: a plan saved
# under the previous version can never name them.
PREVIOUS_ROUTE_HASHES: dict[str, str] = {
    "xreserve:ethereum/usdc->aleo/usdcx": "4ed8a326a8fe3cb284648e17b9e319a1b484abc2013a85dd77d257120fd2276f",
    "xreserve:aleo/usdcx->ethereum/usdc": "09da7909d1bf2cf378dc2554669b0245a400eb658b601ee2b3509389a91d2069",
    "xreserve:sepolia/usdc->aleo-testnet/usdcx": "b0c21c2818c11fd0f44eb4b756f35f67eb269a0ae3561cceda9b13ef000701b0",
    "xreserve:aleo-testnet/usdcx->sepolia/usdc": "f98f69e1c00b1b235aba49d1bfaf0dba293749141463683dedcf3ede3ab2c0fb",
    "hyperlane:ethereum/eth->aleo/eth": "20373a6cd79a46cfa81f15c96afff141391b8d63c5590a1c66a39e952526e701",
    "hyperlane:aleo/eth->ethereum/eth": "f8a90521d79b34e3a5e34608f0857c365d0a2dd7f0a4fd38bab87c0f201fd2fa",
    "hyperlane:ethereum/wbtc->aleo/wbtc": "9ebcfd2052464d50952a7a0df297dac6c949839473f51afe733c3a32e6b55188",
    "hyperlane:aleo/wbtc->ethereum/wbtc": "a815111fe419154f1dba77b34f49a491b59593811c38eb4b1e6439880bc050f9",
    "hyperlane:ethereum/usdt->aleo/usdt": "17126cfffa855c9e56173290a196596b178753e61b3c00ec9ffe401bf4395770",
    "hyperlane:aleo/usdt->ethereum/usdt": "40aeb94f3c007034cb2235f6f65fcd16a0a34d33e129d891b69d0c606b1e0b83",
    "hyperlane:solana/sol->aleo/sol": "f8dccf00884bf41dc4ae702ec40366dacc47c65c2aa5985e7638ad11139098fc",
    "hyperlane:aleo/sol->solana/sol": "ae205673cb91518ec0e6aeea2a465bd15450e880809ee642226640690e461f80",
    "hyperlane:aleo/aleo->ethereum/aleo": "c940558ced6095dae81a41ab135ae0dece301d753321bf5530052c3927a91e24",
    "hyperlane:ethereum/aleo->aleo/aleo": "748b567a881f9de2d5802cb02d23e699dbd47fb17966522260cfce17f83fe4e4",
    "hyperlane:aleo/aleo->solana/aleo": "71a29407848f09605d8d611f678a0531803a40e982f9976c85bae4fa775e7075",
    "hyperlane:solana/aleo->aleo/aleo": "32a57bb81118f958ead32837eaed1c3252042a614ef147537c165c1bcf7847fc",
    "hyperlane:aleo/aleo->base/aleo": "622ad27af392b5992ca2083d1c9b73cff768b3b3c5630391bd1be582ccf3ff8d",
    "hyperlane:base/aleo->aleo/aleo": "01f12d5cc78e7d734a370be742f131eeb7955e4bfce5fc3f0ceb4ed5c144ec6a",
    "hyperlane:aleo/aleo->hyperevm/aleo": "f4035f8b63001f7dacb78ef7e0cf4f5b3ecbc4c426ff1455f91aca01dd277118",
    "hyperlane:hyperevm/aleo->aleo/aleo": "317af78d3ae408f373da6dba0aa561183ce2b854e4b0a1f9424247ef905578a7",
    "hyperlane:ethereum/usad->aleo/usad": "98f6bfba28a1011526f5ec58b8e30ce6526363502ff333fd218c3d8e8375e7eb",
    "hyperlane:aleo/usad->ethereum/usad": "a23c9db907e33e2d5da5bfbf9061c616a9ac4d9e5bc05495e02c05d4a013efe8",
    "xreserve:arc/usdc->aleo/usdcx": "a362fbc8f8e431e8103a7c4ff8bf8ea98ebcd774ee78e8e8f893e4e3a6cc5778",
    "xreserve:aleo/usdcx->arc/usdc": "b1d97486bc55030b41f350fcee9693a6412a0ccd7d85e963ff6ffcfe8d29e291",
    "cctp:ethereum/usdc->arc/usdc": "57da199c23adec3a7a43391107e6260deb253cc03037dccb75919bd34f5098c7",
    "cctp:arc/usdc->ethereum/usdc": "3862c7c92f0794a0c7a676107e08901ebb3ae77ce8da10c63abd08bfd9d12633",
    "cctp:base/usdc->arc/usdc": "bf845c10ccc83dd2c4387e89de311e9c42d40d0ba6a8b7f457fa75531778f80e",
    "cctp:arc/usdc->base/usdc": "0b8c47359d34c4575652b650f047d1a6da3ccb1fc802f7fec843c8e5e7d7d439",
    "cctp:arbitrum/usdc->arc/usdc": "adffa5d93d5aad95f1055c3a8e10417e3e0f6cf361cc77dc5b56c32e1d6413fe",
    "cctp:arc/usdc->arbitrum/usdc": "4df2493eeeae9ced9b5089c8f0cbe4d25555ec5c2b19b7f645acf1bc655d228c"
}

# Captured from Python SDK d41f4c6 before adding Verulink; old plans cannot name new routes.
PRE_VERULINK_ROUTE_HASHES: dict[str, str] = {
    "xreserve:ethereum/usdc->aleo/usdcx": "4ed8a326a8fe3cb284648e17b9e319a1b484abc2013a85dd77d257120fd2276f",
    "xreserve:aleo/usdcx->ethereum/usdc": "09da7909d1bf2cf378dc2554669b0245a400eb658b601ee2b3509389a91d2069",
    "xreserve:sepolia/usdc->aleo-testnet/usdcx": "b0c21c2818c11fd0f44eb4b756f35f67eb269a0ae3561cceda9b13ef000701b0",
    "xreserve:aleo-testnet/usdcx->sepolia/usdc": "f98f69e1c00b1b235aba49d1bfaf0dba293749141463683dedcf3ede3ab2c0fb",
    "hyperlane:ethereum/eth->aleo/eth": "20373a6cd79a46cfa81f15c96afff141391b8d63c5590a1c66a39e952526e701",
    "hyperlane:aleo/eth->ethereum/eth": "f8a90521d79b34e3a5e34608f0857c365d0a2dd7f0a4fd38bab87c0f201fd2fa",
    "hyperlane:ethereum/wbtc->aleo/wbtc": "9ebcfd2052464d50952a7a0df297dac6c949839473f51afe733c3a32e6b55188",
    "hyperlane:aleo/wbtc->ethereum/wbtc": "a815111fe419154f1dba77b34f49a491b59593811c38eb4b1e6439880bc050f9",
    "hyperlane:ethereum/usdt->aleo/usdt": "17126cfffa855c9e56173290a196596b178753e61b3c00ec9ffe401bf4395770",
    "hyperlane:aleo/usdt->ethereum/usdt": "40aeb94f3c007034cb2235f6f65fcd16a0a34d33e129d891b69d0c606b1e0b83",
    "hyperlane:ethereum/bat->aleo/bat": "0008853ddd0c14288d7903a1f90c6d7935894f0b7ef532b5570adc6748510014",
    "hyperlane:aleo/bat->ethereum/bat": "f81a5f53866a6ccd66a88bddf2343fff52b5171e97e0e0405cf4d4dc50e65c97",
    "hyperlane:ethereum/usdg->aleo/usdg": "367179b4dd63b906ef728332222f1b588e9b73537048a19bf4cb3f26d530ea47",
    "hyperlane:aleo/usdg->ethereum/usdg": "9727df123e419862b0105d99c76bef729852cf2a8cfb9b8c0b4ed94952dbd258",
    "hyperlane:solana/sol->aleo/sol": "f8dccf00884bf41dc4ae702ec40366dacc47c65c2aa5985e7638ad11139098fc",
    "hyperlane:aleo/sol->solana/sol": "ae205673cb91518ec0e6aeea2a465bd15450e880809ee642226640690e461f80",
    "hyperlane:solana/bat->aleo/bat": "080f29e2c08fe9e42a4b01ff6e99f06f88819c94292ab9378e2a659b1f953ab9",
    "hyperlane:aleo/bat->solana/bat": "3668b5f90f66ebabe92c14fc6bef9e552d51a96fb1258460f5a99e8329d8f4e9",
    "hyperlane:solana/usdg->aleo/usdg": "c44d166d1ce707d38ec0475d72702a520f0b750a599c7ac3972ec0bb752e7701",
    "hyperlane:aleo/usdg->solana/usdg": "fbf10573519c571bcb7974e1b97a23b566c6af00ee377cf7a19a65f72a6b37d5",
    "hyperlane:solana/zec->aleo/zec": "896ee1945da91116623d0055351ecaec35070e3831d43a88428474e5628f62ab",
    "hyperlane:aleo/zec->solana/zec": "9c3aa35f88f7b6decd01f3e9b1bef2915221a2155b3b2caf9c6c70e1d0bec61c",
    "hyperlane:aleo/aleo->ethereum/aleo": "c940558ced6095dae81a41ab135ae0dece301d753321bf5530052c3927a91e24",
    "hyperlane:ethereum/aleo->aleo/aleo": "748b567a881f9de2d5802cb02d23e699dbd47fb17966522260cfce17f83fe4e4",
    "hyperlane:aleo/aleo->solana/aleo": "71a29407848f09605d8d611f678a0531803a40e982f9976c85bae4fa775e7075",
    "hyperlane:solana/aleo->aleo/aleo": "32a57bb81118f958ead32837eaed1c3252042a614ef147537c165c1bcf7847fc",
    "hyperlane:aleo/aleo->base/aleo": "622ad27af392b5992ca2083d1c9b73cff768b3b3c5630391bd1be582ccf3ff8d",
    "hyperlane:base/aleo->aleo/aleo": "01f12d5cc78e7d734a370be742f131eeb7955e4bfce5fc3f0ceb4ed5c144ec6a",
    "hyperlane:aleo/aleo->hyperevm/aleo": "f4035f8b63001f7dacb78ef7e0cf4f5b3ecbc4c426ff1455f91aca01dd277118",
    "hyperlane:hyperevm/aleo->aleo/aleo": "317af78d3ae408f373da6dba0aa561183ce2b854e4b0a1f9424247ef905578a7",
    "hyperlane:ethereum/usad->aleo/usad": "98f6bfba28a1011526f5ec58b8e30ce6526363502ff333fd218c3d8e8375e7eb",
    "hyperlane:aleo/usad->ethereum/usad": "a23c9db907e33e2d5da5bfbf9061c616a9ac4d9e5bc05495e02c05d4a013efe8",
    "xreserve:arc/usdc->aleo/usdcx": "a362fbc8f8e431e8103a7c4ff8bf8ea98ebcd774ee78e8e8f893e4e3a6cc5778",
    "xreserve:aleo/usdcx->arc/usdc": "b1d97486bc55030b41f350fcee9693a6412a0ccd7d85e963ff6ffcfe8d29e291",
    "cctp:ethereum/usdc->arc/usdc": "57da199c23adec3a7a43391107e6260deb253cc03037dccb75919bd34f5098c7",
    "cctp:arc/usdc->ethereum/usdc": "3862c7c92f0794a0c7a676107e08901ebb3ae77ce8da10c63abd08bfd9d12633",
    "cctp:base/usdc->arc/usdc": "bf845c10ccc83dd2c4387e89de311e9c42d40d0ba6a8b7f457fa75531778f80e",
    "cctp:arc/usdc->base/usdc": "0b8c47359d34c4575652b650f047d1a6da3ccb1fc802f7fec843c8e5e7d7d439",
    "cctp:arbitrum/usdc->arc/usdc": "adffa5d93d5aad95f1055c3a8e10417e3e0f6cf361cc77dc5b56c32e1d6413fe",
    "cctp:arc/usdc->arbitrum/usdc": "4df2493eeeae9ced9b5089c8f0cbe4d25555ec5c2b19b7f645acf1bc655d228c"
}

# Captured from Python SDK ef39ff7 before adding jitoSOL and NVDAx: the unchanged pre-Verulink
# deployments plus the two Verulink directions. Old plans cannot name the four new routes.
PRE_JITOSOL_NVDAX_ROUTE_HASHES: dict[str, str] = {
    **PRE_VERULINK_ROUTE_HASHES,
    "verulink:aleo/aleo->bsc/aleo": "800ceb725c87399d12b222ce90c6b49b9eb68bf61993a4ecce7834d272fdda64",
    "verulink:bsc/aleo->aleo/aleo": "ed2bf33e47bd386285e4beb59530ada0be0aebc0799d7fa1668b1a8c3c819efd",
}

# Captured from Python SDK aa6541d before the Aleo route owner update.
PRE_OWNER_METADATA_ROUTE_HASHES: dict[str, str] = {
    **PRE_JITOSOL_NVDAX_ROUTE_HASHES,
    "hyperlane:solana/jitosol->aleo/jitosol": "e209b8445fc6d0a442f891c2a6120023519e055a7dec128472c39ad7f286a90f",
    "hyperlane:aleo/jitosol->solana/jitosol": "0bd4344583e93c0274bad1fb5ea4bc7d83f9b3881140bc3ba42154f65bf21062",
    "hyperlane:solana/nvdax->aleo/nvdax": "2612cff495876317f91df62ddfdc774e3c54d3b53b85bb6f27ce02ca6b55bc14",
    "hyperlane:aleo/nvdax->solana/nvdax": "72bc053a18cb2ca6f35231ed52d6a08a91a7dfe3b3f8ff85d98d5b9fd87c3d7e",
}

# Captured from Python SDK c94a74d before adding HYPE, PAXG, TSLAx, SPYx and QQQx: the two withdrawals
# whose owner was corrected on 2026-12-07 carry their new fingerprints. Old plans cannot name the twelve new routes.
PRE_SET_B_ROUTE_HASHES: dict[str, str] = {
    **PRE_OWNER_METADATA_ROUTE_HASHES,
    "hyperlane:aleo/jitosol->solana/jitosol": "bbad0d4844030b7145078acc2b7afcfc6ec3bd097732a071ed329985daf5595d",
    "hyperlane:aleo/nvdax->solana/nvdax": "280f99a08dd744b96a2be8e509ce6a6bfb04e2d1c6a4c451893e04862fc0d358",
}

# Captured from Python SDK 2ed556b1 before private Hyperlane mainnet activation and USDT v3 migration.
PRE_PRIVATE_HYPERLANE_ROUTE_HASHES: dict[str, str] = {
    **PRE_SET_B_ROUTE_HASHES,
    "hyperlane:hyperevm/hype->aleo/hype": "f11b4853ee427f2b8f74ef22fa00575b1e834a719e24ff49539612898af46158",
    "hyperlane:aleo/hype->hyperevm/hype": "940e6e8d0d863ecc27b41a5d5c345e5b4e33115f297cd7db8bab583ef6542f93",
    "hyperlane:ethereum/paxg->aleo/paxg": "c8ff210d34171571f71b1223b008b4cc96c1303e233a3468d479c31d56d6dbed",
    "hyperlane:aleo/paxg->ethereum/paxg": "0f772cd7406292fa408251c84dc541be8887f7bdccf53bd2e2eb01042d33b292",
    "hyperlane:solana/paxg->aleo/paxg": "995f9e51319635622bff43548740db4db3007627e7bf8f26a038fbfeef8035fa",
    "hyperlane:aleo/paxg->solana/paxg": "35aebf7921cb09d14c0d30936dec2f1d27fe6db25b054f590eae9b0674922565",
    "hyperlane:solana/tslax->aleo/tslax": "cfdae4b2a89c4ce8532ebfad959f8ecb3c136edc66f191079c47b993581f4cc3",
    "hyperlane:aleo/tslax->solana/tslax": "632578fb7fe20bb115846c6938c5dcbbc5942264b5167fb22d780ee7126ce569",
    "hyperlane:solana/spyx->aleo/spyx": "d96552e227425c47de7b7eef350e3ca6d6dee68a4e5ef6f946b63c356841ad10",
    "hyperlane:aleo/spyx->solana/spyx": "fdd90c2fa38a7f49f6568fd1fb972334d934d463d1cc126a588eee691f6a",
    "hyperlane:solana/qqqx->aleo/qqqx": "d5b080433bb5baf8e1b663be776de8c6b25cffdfa03d6c24db6153b7a5f2ca51",
    "hyperlane:aleo/qqqx->solana/qqqx": "bcacc70d18369de5db7c9ccafa55e32de90eea7ef2a048a9093b72e348859cee",
}

#: Every reviewed prior snapshot a newer registry still accepts unchanged routes from.
KNOWN_ROUTE_HASHES: dict[str, dict[str, str]] = {
    PRE_PRIVATE_HYPERLANE_VERSION: PRE_PRIVATE_HYPERLANE_ROUTE_HASHES,
    PRE_SET_B_VERSION: PRE_SET_B_ROUTE_HASHES,
    PRE_OWNER_METADATA_VERSION: PRE_OWNER_METADATA_ROUTE_HASHES,
    PRE_JITOSOL_NVDAX_VERSION: PRE_JITOSOL_NVDAX_ROUTE_HASHES,
    PRE_VERULINK_VERSION: PRE_VERULINK_ROUTE_HASHES,
    LEGACY_VERSION: LEGACY_ROUTE_HASHES,
    PREVIOUS_VERSION: PREVIOUS_ROUTE_HASHES,
}

__all__ = ["CURRENT_VERSION", "KNOWN_ROUTE_HASHES", "LEGACY_ROUTE_HASHES", "LEGACY_VERSION",
           "PRE_PRIVATE_HYPERLANE_ROUTE_HASHES", "PRE_PRIVATE_HYPERLANE_VERSION",
           "PREVIOUS_ROUTE_HASHES", "PREVIOUS_VERSION", "is_registry_version_compatible", "route_fingerprint"]
