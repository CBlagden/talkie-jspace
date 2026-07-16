"""RunPod serverless entrypoint with an injection-friendly local service."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from .manifest import public_manifest
from .schema import RequestError, parse_analyze_request


class Runtime(Protocol):
    def analyze(self, request): ...

    def health(self) -> dict[str, object]: ...


def _default_runtime_factory() -> Runtime:
    from .runtime import RuntimeRegistry

    return RuntimeRegistry()


class WorkerService:
    def __init__(self, runtime_factory: Callable[[], Runtime] = _default_runtime_factory) -> None:
        self._runtime_factory = runtime_factory
        self._runtime: Runtime | None = None

    def _get_runtime(self) -> Runtime:
        if self._runtime is None:
            self._runtime = self._runtime_factory()
        return self._runtime

    def handle(self, payload: dict[str, Any]) -> dict[str, object]:
        if not isinstance(payload, dict):
            raise RequestError("input must be a JSON object")
        action = payload.get("action", "analyze")
        if action == "models":
            return {"models": public_manifest()}
        if action == "health":
            health = self._get_runtime().health()
            health["models"] = public_manifest()
            return health
        if action != "analyze":
            raise RequestError("action must be one of: analyze, health, models")
        request, _ = parse_analyze_request(payload)
        return self._get_runtime().analyze(request)


SERVICE = WorkerService()


def handler(event: dict[str, Any]) -> dict[str, object]:
    """RunPod handler. Validation failures remain JSON instead of worker crashes."""

    payload = event.get("input", event) if isinstance(event, dict) else event
    try:
        return SERVICE.handle(payload)
    except RequestError as exc:
        return {"error": {"type": "validation_error", "message": str(exc)}}
    except FileNotFoundError as exc:
        return {"error": {"type": "missing_artifact", "message": str(exc)}}
    except ValueError as exc:
        return {"error": {"type": "invalid_artifact", "message": str(exc)}}


def main() -> None:
    import runpod

    # A single 13B checkpoint is resident at once, so endpoint concurrency must
    # remain one. RunPod may still scale to zero between requests.
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
