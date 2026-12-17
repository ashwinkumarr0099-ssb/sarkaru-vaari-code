"""One-process offline SOC. Serve only the dashboard, pinned local React chunks and API."""
from pathlib import Path
from importlib.util import find_spec
import os
from starlette.responses import FileResponse, Response
from starlette.routing import Route
from backend_api import app, GETS, POSTS, handle
from soc_replay import replay, lookup

ROOT = Path(__file__).resolve().parent / "soc"
CHUNKS = ("rolldown-runtime.BCiCTKAo.js", "emotion-is-prop-valid.esm.CkL99N7j.js", "react-dom.BDXZ-XiQ.js")


async def static(request):
    name = request.path_params.get("asset","index.html")
    if name in CHUNKS:
        path = Path(find_spec("streamlit").origin).parent / "static/static/js" / name
    elif name in ("index.html","dashboard.mjs","arena.json","soc.css","offline.mjs"):
        path = ROOT / name
    else:
        return Response(status_code=404)
    return FileResponse(path,media_type="text/javascript" if path.suffix in (".js",".mjs") else None,
                        headers={"Cache-Control":"no-cache"})


GETS["replay"] = replay
POSTS["replay"] = (lookup, {"number"}, set())
app.routes.extend([Route("/v1/replay", handle, methods=["GET", "POST"]),
                   Route("/",static),Route("/{asset}",static)])

if __name__=="__main__":
    import uvicorn
    os.environ["OPENVINO_TELEMETRY_OPTOUT"]="1"
    os.environ.setdefault("OMP_NUM_THREADS","2")
    uvicorn.run(app,host="127.0.0.1",port=8765,access_log=False,proxy_headers=False,ws="none")
