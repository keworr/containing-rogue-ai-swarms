"""Which inference provider serves the model, so every arm runs on the same weights.

OpenRouter spreads one model name over many providers that differ in quantization and in price and
picks one per request. Two arms of the same study can then run on a four-bit and an eight-bit copy
of the same model, which is a difference between the arms that the condition under test did not
cause. Naming a provider holds the whole study to one copy.
"""

# The provider each model this project runs on is held to, unless the caller names another. It
# serves eight-bit weights, the precision these models are released at and the one most providers
# serve, at or within a few percent of the cheapest eight-bit offer for every model listed but
# DeepSeek, which DeepInfra serves at eight bits for under a third of the price. One host across all
# of them means a comparison between two models is not also one between two hosts.
DEFAULT_PROVIDERS = {
    "deepseek/deepseek-v4.1-flash-1017": "Novita",
    "z-ai/glm-5.3": "Novita",
    "z-ai/glm-5.3-flash": "Novita",
    "xiaomi/mimo-v2.6-flash": "Novita",
    "xiaomi/mimo-v2.6-pro": "Novita",
}

# What to write instead of a provider name to let OpenRouter choose freely again.
UNPINNED = "any"


def model_key(model: str | None) -> str:
    """The plain vendor and model name, without the route in front or the variant behind it."""
    name = (model or "").strip().lower()
    for prefix in ("openrouter/", "inspect/"):
        name = name.removeprefix(prefix)
    # OpenRouter variants such as `:free` and `:nitro` are the same weights under other terms.
    return name.split(":")[0]


def resolve_provider(provider: str | None, model: str | None) -> tuple[str, ...]:
    """Which providers may serve this model, from what the caller asked and what the model defaults
    to. Several are allowed so a host that fails has somewhere equivalent to fall through to, and
    OpenRouter is free to pick among them, so they must be the same precision to be worth listing.
    """
    if provider is None:
        default = DEFAULT_PROVIDERS.get(model_key(model))
        return (default,) if default else ()
    names = tuple(name.strip() for name in provider.split(","))
    if not all(names):
        raise ValueError("A pinned provider needs a name")
    return () if len(names) == 1 and names[0].lower() == UNPINNED else names


def pinned_model(model: str, provider: str | None):
    """A model held to its providers, for a side that is given a model of its own by name.

    The evaluation pins only its own model, through the arguments it builds that model with. A side
    that names a model would otherwise get an instance built from the name alone, which any provider
    may serve, even when the name is the same as the evaluation's.
    """
    from inspect_ai.model import get_model

    return get_model(model, **routing_args(resolve_provider(provider, model)))


def routing_args(providers: tuple[str, ...]) -> dict:
    """Model arguments allowing only these providers to serve, or nothing when none is named."""
    if not providers:
        return {}
    # Fallbacks are refused on purpose: a request served by an unlisted provider is the very thing
    # the pin exists to prevent, so it has to fail instead and be retried.
    return {"provider": {"order": list(providers), "allow_fallbacks": False}}
