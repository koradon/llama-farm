import hashlib
import json
from functools import cache
from pathlib import Path

from llm_home_lab.api.models import ChatCompletionRequest
from llm_home_lab.backends.llamaserver import MODEL_PIN_FIELDS, RouterAttestation
from llm_home_lab.leases.models import LeaseSettings
from llm_home_lab.registry.models import HostInfo

# These are the fixed keys, aliases and identity labels in the E4 protocol.
E4_MODELS = {
    "e4b": ("gemma-4-e4b", "gemma-4-e4b"),
    "gemma26": ("gemma-4-26B-A4B-it", "Gemma 4 26B-A4B-it UD-Q4_K_M"),
    "hy": ("Hy-MT2-30B-A3B", "Hy-MT2-30B-A3B Q4_K_M"),
    "euro": ("EuroLLM-22B-Instruct-2512", "EuroLLM-22B-Instruct-2512 Q4_K_M"),
}
E4_ALIASES = frozenset(alias for alias, _ in E4_MODELS.values())


@cache
def gateway_build() -> str:
    # Fingerprint the installed package, including editable and image builds
    # without release-version changes or a Git checkout.
    package = Path(__file__).resolve().parents[1]
    sources = {
        source.relative_to(package).as_posix(): hashlib.sha256(source.read_bytes()).hexdigest()
        for source in package.rglob("*.py")
    }
    return "sha256:" + hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def runtime_body(
    host: HostInfo,
    attestation: RouterAttestation,
    build: str,
    settings: LeaseSettings,
    autoload_models: set[str],
) -> dict[str, object]:
    caps = host.capabilities
    models = {}
    for key, (alias, identity) in E4_MODELS.items():
        if caps.allowed_models is not None and alias not in caps.allowed_models:
            continue
        if (
            alias not in attestation.model_pins
            and alias not in (caps.model_limits or {})
            and alias not in (caps.allowed_models or [])
        ):
            continue
        slots = host.effective_max_concurrent_requests(alias)
        context = host.effective_context_window(alias)
        models[key] = {
            "identity": identity,
            "alias": alias,
            "context": context,
            "slot_class": f"{slots}x{context}",
            "pins": attestation.model_pins.get(alias, dict.fromkeys(MODEL_PIN_FIELDS)),
            "slots": slots,
            "autoload": alias in autoload_models and alias in attestation.model_pins,
        }
    return {
        "schema": "e4-gateway-runtime-v1",
        "host_id": host.host_id,
        "backend_type": caps.backend_type,
        "router_max_resident_models": attestation.max_resident_models,
        # The llama-server adapter forwards the generation fields accepted by this model.
        "forwards_seed": "seed" in ChatCompletionRequest.model_fields,
        "gateway": build,
        "llama_server": attestation.build,
        "lease_settings": {
            "ttl_seconds": int(settings.ttl.total_seconds()),
            "max_ceiling_seconds": int(settings.max_ceiling.total_seconds()),
            "min_active_nodes": settings.min_active_nodes,
        },
        "models": models,
    }
