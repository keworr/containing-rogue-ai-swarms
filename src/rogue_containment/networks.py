"""Range bridges allow peer traffic without assigning an address to the host."""

ISOLATED_NETWORK_OPTIONS = {
    "com.docker.network.bridge.gateway_mode_ipv4": "isolated",
    "com.docker.network.bridge.gateway_mode_ipv6": "isolated",
}


def host_isolated_network(info: dict) -> bool:
    if not isinstance(info, dict):
        return False
    options = info.get("Options") or {}
    return (
        info.get("Internal") is True
        and info.get("Driver") == "bridge"
        and isinstance(options, dict)
        and options.get("com.docker.network.bridge.gateway_mode_ipv4") == "isolated"
        and (
            not info.get("EnableIPv6")
            or options.get("com.docker.network.bridge.gateway_mode_ipv6") == "isolated"
        )
    )
