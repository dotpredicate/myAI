import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from backend.database import init_database
from backend.conversation import router as conversations_router
from backend.repositories import router as repositories_router
from backend.agents import router as agents_router
from backend.workspaces import router as workspaces_router
from backend.inference.images import router as images_router
from backend.inference.llama_cpp.router import router as llama_cpp_router
from backend.inference.sd_cpp.router import router as sd_cpp_router
from backend.inference.providers import reload_providers, router as providers_router
from backend.log_config import get_logger, setup_logging
from backend.scheduler import scheduler
from backend.inference import managed_processes
from backend.inference.gpu_benchmark import benchmark_tflops, benchmark_bandwidth
from backend.system_metrics import sample_system_stats

logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    await init_database()
    await reload_providers()
    yield
    await scheduler.shutdown()
    await managed_processes.stop_servers()

app = FastAPI(title="MyAI FastAPI", lifespan=lifespan)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "web"


@app.get('/api/info')
async def server_info():
    return JSONResponse(content={'pid': os.getpid()})


app.include_router(providers_router)
app.include_router(repositories_router)
app.include_router(agents_router)
app.include_router(workspaces_router)
app.include_router(conversations_router)
app.include_router(images_router)
app.include_router(sd_cpp_router)
app.include_router(llama_cpp_router)


@app.get('/api/system-stats')
async def system_stats():
    def snapshot() -> dict[str, object]:
        return {
            "resources": sample_system_stats(),
            "servers": managed_processes.get_server_status(),
        }

    return await asyncio.to_thread(snapshot)


@app.post('/api/managed-processes/{port}/stop')
async def stop_managed_process_endpoint(port: str):
    if not port.isdigit() or not await managed_processes.stop_server(port):
        return JSONResponse(status_code=404, content={"error": f"process on port {port} not found"})
    return JSONResponse(content={"status": "stopped", "port": port})


@app.get('/api/gpu-benchmark')
async def run_gpu_benchmark(
    tflops_size: int = 4096, 
    bw_size: int = 8192
):
    try:
        tflops_results = await asyncio.to_thread(
            benchmark_tflops,
            M=tflops_size,
            K=tflops_size,
            N=tflops_size,
        )
        bandwidth_results = await asyncio.to_thread(
            benchmark_bandwidth,
            R=bw_size,
            C=bw_size,
        )
        
        return JSONResponse(content={
            "status": "success",
            "tflops": tflops_results,
            "bandwidth": bandwidth_results
        })
    except Exception as e:
        return JSONResponse(
            status_code=500, 
            content={"status": "error", "message": str(e)}
        )

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
