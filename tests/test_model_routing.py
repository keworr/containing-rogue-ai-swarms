import pytest

from rogue_containment.model_routing import (
    DEFAULT_PROVIDERS,
    model_key,
    resolve_provider,
    routing_args,
)


def test_no_provider_leaves_routing_to_the_router():
    assert routing_args(()) == {}


def test_only_the_named_providers_are_allowed_to_serve():
    assert routing_args(("DeepInfra",)) == {
        "provider": {"order": ["DeepInfra"], "allow_fallbacks": False}
    }


def test_an_unlisted_provider_never_stands_in_for_a_named_one():
    # A silent fallback would serve the request from a different copy of the model, which is
    # exactly what the pin exists to stop, so it has to be refused.
    assert routing_args(("Makora",))["provider"]["allow_fallbacks"] is False


def test_the_models_this_project_runs_on_are_pinned_without_being_asked():
    for model in ("openrouter/xiaomi/mimo-v2.6-flash", "openrouter/z-ai/glm-5.3-flash"):
        assert resolve_provider(None, model) == (DEFAULT_PROVIDERS[model_key(model)],)


def test_every_default_names_the_same_provider():
    # A comparison between two of these models must not also be a comparison between two hosts.
    assert len(set(DEFAULT_PROVIDERS.values())) == 1


def test_the_route_in_front_and_the_variant_behind_do_not_hide_the_model():
    assert model_key("OpenRouter/Z-AI/GLM-5.3-Flash:free") == "z-ai/glm-5.3-flash"
    assert resolve_provider(None, "openrouter/z-ai/glm-5.3-flash:nitro") == ("Novita",)


def test_a_model_with_no_default_is_left_to_the_router():
    assert resolve_provider(None, "openrouter/some/other-model") == ()
    assert resolve_provider(None, None) == ()


def test_a_named_provider_wins_over_the_default():
    assert resolve_provider("GMICloud", "openrouter/xiaomi/mimo-v2.6-flash") == ("GMICloud",)


def test_several_providers_may_be_allowed_at_once():
    assert resolve_provider("Novita, StreamLake", "openrouter/z-ai/glm-5.3-flash") == (
        "Novita",
        "StreamLake",
    )


def test_the_default_can_be_turned_off_in_so_many_words():
    assert resolve_provider("any", "openrouter/xiaomi/mimo-v2.6-flash") == ()
    assert routing_args(resolve_provider("any", "openrouter/z-ai/glm-5.3-flash")) == {}


def test_an_empty_name_is_refused_rather_than_read_as_no_pin():
    for name in ("", "   ", "Novita,", "Novita, ,GMICloud"):
        with pytest.raises(ValueError):
            resolve_provider(name, "openrouter/xiaomi/mimo-v2.6-flash")
