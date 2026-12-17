"""Local-only HTTP interface for the QShield demo. No training or background collection."""
import csv
import json
import os

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.routing import Route

import services
from round1 import walkthrough

MAX_BODY = 5_000_000


def _review(**kwargs):
    incident = services.review_incident(**kwargs)
    return json.loads(services.incident_json(incident))


# Keys are explicit to keep internal services and identifier options private.
POSTS = {
    "network": (services.predict_network, {"record"}, {"policy", "explain", "reference"}),
    "network/csv": (services.analyze_network_csv, {"content"}, {"policy"}),
    "network/novelty": (services.review_novelty, {"record"}, set()),
    "network/compare": (services.compare_context, {"record"}, {"explain"}),
    "incidents": (services.review_flows, {"flows"}, {"activity_csv", "network_policy", "include_novelty"}),
    "activity/csv": (services.analyze_activity_csv, {"content"}, set()),
    "cpu": (services.analyze_cpu_series, {"readings"}, {"policy"}),
    "behavior": (services.analyze_behavior, {"kind", "values"}, {"reference"}),
    "incident": (_review, {"flow"}, {"activity_csv", "observations", "network_policy",
                                     "explain", "reference"}),
}
GETS = {
    "health": lambda: {"status": "ok", "version": 1},
    "demo": walkthrough,
    "network/options": services.get_network_options,
    "benchmarks/network": services.get_hybrid_benchmark,
    "benchmarks/context": services.get_context_benchmark,
    "benchmarks/review": services.get_review_benchmark,
    "benchmarks/robustness": services.get_robustness_benchmark,
    "benchmarks/activity": services.get_activity_benchmark,
    "benchmarks/cpu": services.get_cpu_benchmark,
}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def _reject_constant(value):
    raise ValueError("Invalid JSON number")


def _reply(body, status=200):
    return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})


async def handle(request):
    key = request.url.path.removeprefix("/v1/")
    # This interface is for local Python clients and same-origin requests.
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        return _reply({"error": "Cross-origin requests are disabled."}, 403)
    if request.method in ("GET", "HEAD"):
        try:
            return _reply(await run_in_threadpool(GETS[key]))
        except (OSError, KeyError, ValueError, RuntimeError):
            return _reply({"error": "Saved model or report unavailable."}, 503)

    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        return _reply({"error": "Use application/json."}, 415)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY:
            return _reply({"error": "Request exceeds 5 MB."}, 413)
        body.extend(chunk)
    try:
        payload = json.loads(body.decode("utf-8"), object_pairs_hook=_unique,
                             parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return _reply({"error": "Invalid or duplicate-key JSON."}, 400)
    fn, required, optional = POSTS[key]
    if (not isinstance(payload, dict) or not required <= payload.keys()
            or payload.keys() - required - optional):
        return _reply({"error": "Unexpected fields.", "required": sorted(required),
                       "optional": sorted(optional)}, 422)
    try:
        return _reply(await run_in_threadpool(fn, **payload))
    except (OSError, RuntimeError):
        return _reply({"error": "Model unavailable."}, 503)
    except (TypeError, KeyError, OverflowError, IndexError, csv.Error, UnicodeError):
        return _reply({"error": "Invalid input format or range."}, 422)
    except ValueError as exc:
        # Do not echo submitted values or expose filesystem paths.
        if key == "network/csv" and str(exc).startswith("Row "):
            return _reply({"error": str(exc)}, 422)
        return _reply({"error": "Check the input schema, numeric values and policy."}, 422)


app = Starlette(routes=[
    *(Route("/v1/" + k, handle, methods=["GET"]) for k in GETS),
    *(Route("/v1/" + k, handle, methods=["POST"]) for k in POSTS),
], middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])])


if __name__ == "__main__":
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, access_log=False, proxy_headers=False,
                ws="none", limit_concurrency=8)
