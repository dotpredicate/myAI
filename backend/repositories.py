import asyncio
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple, Literal
from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse
from backend import database
from backend.log_config import get_logger
from backend.domain import RepositoryConfig

logger = get_logger(__name__)

router = APIRouter()

async def get_repositories() -> List[RepositoryConfig]:
    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute("SELECT id, display_name, internal_name, repo_type, path, index_enabled FROM repositories ORDER BY display_name")
        rows = await cur.fetchall()
        return [RepositoryConfig(id=r[0], display_name=r[1], internal_name=r[2], repo_type=r[3], path=r[4], index_enabled=bool(r[5])) for r in rows]


async def get_repo_by_name(name: str) -> Optional[RepositoryConfig]:
    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute("SELECT id, display_name, internal_name, repo_type, path, index_enabled FROM repositories WHERE internal_name = %s", (name,))
        row = await cur.fetchone()
        if row:
            return RepositoryConfig(id=row[0], display_name=row[1], internal_name=row[2], repo_type=row[3], path=row[4], index_enabled=bool(row[5]))
        return None


async def get_repo_by_id(repo_id: int) -> Optional[RepositoryConfig]:
    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute("SELECT id, display_name, internal_name, repo_type, path, index_enabled FROM repositories WHERE id = %s", (repo_id,))
        row = await cur.fetchone()
        if row:
            return RepositoryConfig(id=row[0], display_name=row[1], internal_name=row[2], repo_type=row[3], path=row[4], index_enabled=bool(row[5]))
        return None


async def _auto_detect_repo_type(path: str) -> Literal['plain', 'git']:
    result = await asyncio.to_thread(
        subprocess.run,
        ["git", "-C", path, "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    return 'git' if result.returncode == 0 else 'plain'


@dataclass(frozen=True)
class RepoScan:
    status: Literal['ok', 'missing', 'error']
    files: List[Tuple[str, Path]]
    error: str = ''


async def scan_repo_documents(repo: RepositoryConfig) -> RepoScan:
    repo_path = Path(repo.path)
    if not repo_path.is_dir():
        return RepoScan('missing', [])

    try:
        if repo.repo_type == 'git':
            result = await asyncio.to_thread(
                subprocess.run,
                ["git", "-C", str(repo_path), "ls-files"],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                return RepoScan('error', [], result.stderr.strip() or 'git ls-files failed')
            rel_names = [f for f in result.stdout.splitlines() if f]
            ignored = await asyncio.to_thread(
                subprocess.run,
                ["git", "-C", str(repo_path), "ls-files", "-i", "-c", "--exclude-standard"],
                capture_output=True,
                text=True,
            )
            if ignored.returncode != 0:
                return RepoScan('error', [], ignored.stderr.strip() or 'git ls-files -i failed')
            ignored_names = {f for f in ignored.stdout.splitlines() if f}
            rel_names = [f for f in rel_names if f not in ignored_names]
        else:
            errors: list[OSError] = []
            rel_names = []
            for root, _, fnames in os.walk(str(repo_path), onerror=errors.append):
                for fname in fnames:
                    rel = Path(root) / fname
                    rel_names.append(str(rel.relative_to(repo_path)))
            if errors:
                return RepoScan('error', [], str(errors[0]))

        files = [(name, repo_path / name) for name in sorted(rel_names)]
        return RepoScan('ok', [(name, path) for name, path in files if path.is_file()])
    except Exception as exc:
        return RepoScan('error', [], str(exc))


async def get_repo_documents(repo_name: str) -> List[Tuple[str, Path]]:
    repo = await get_repo_by_name(repo_name)
    if not repo:
        return []
    scan = await scan_repo_documents(repo)
    return scan.files if scan.status == 'ok' else []


async def get_repository_files(repo_name: str) -> List[str]:
    """List file names in a repository directory (relative paths)."""
    return [rel for rel, _ in await get_repo_documents(repo_name)]


@router.get('/api/repositories')
async def list_repositories():
    repos = await get_repositories()
    return JSONResponse(content={
        "repositories": [r.model_dump() for r in repos]
    })


@router.post('/api/repositories')
async def create_repository(payload: dict = Body(...)):
    display_name = payload.get('display_name', '').strip()
    internal_name = payload.get('internal_name', '').strip()
    path = payload.get('path', '').strip()

    if not display_name or not internal_name or not path:
        return JSONResponse(status_code=400, content={'error': 'display_name, internal_name and path are required'})

    if not re.match(r'^[a-zA-Z0-9_-]+$', internal_name):
        return JSONResponse(status_code=400, content={'error': 'internal_name must contain only letters, numbers, hyphens and underscores'})

    path = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
    if not os.path.isdir(path):
        return JSONResponse(status_code=400, content={'error': f'path does not exist or is not a directory: {path}'})

    existing = await get_repo_by_name(internal_name)
    if existing:
        return JSONResponse(status_code=409, content={'error': f'repository with internal_name "{internal_name}" already exists'})
    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute("SELECT internal_name FROM repositories WHERE path = %s", (path,))
        if await cur.fetchone():
            return JSONResponse(status_code=409, content={'error': f'a repository for this path already exists: {path}'})

    repo_type = payload.get('type')
    if repo_type not in (None, 'plain', 'git'):
        return JSONResponse(status_code=400, content={'error': 'type must be "plain" or "git" if provided'})
    if not repo_type:
        repo_type = await _auto_detect_repo_type(path)

    index_enabled = payload.get('index_enabled', False)
    if not isinstance(index_enabled, bool):
        return JSONResponse(status_code=400, content={'error': 'index_enabled must be a boolean'})

    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO repositories (display_name, internal_name, repo_type, path, index_enabled) VALUES (%s, %s, %s, %s, %s)",
            (display_name, internal_name, repo_type, path, index_enabled)
        )

    repo = await get_repo_by_name(internal_name)
    assert repo is not None
    return JSONResponse(content=repo.model_dump(), status_code=201)


@router.put('/api/repositories/{name}')
async def update_repository(name: str, payload: dict = Body(...)):
    existing = await get_repo_by_name(name)
    if not existing:
        return JSONResponse(status_code=404, content={'error': 'repository not found'})

    display_name = payload.get('display_name', existing.display_name).strip()
    if not display_name:
        return JSONResponse(status_code=400, content={'error': 'display_name cannot be empty'})

    index_enabled = payload.get('index_enabled', existing.index_enabled)
    if not isinstance(index_enabled, bool):
        return JSONResponse(status_code=400, content={'error': 'index_enabled must be a boolean'})

    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute(
            "UPDATE repositories SET display_name = %s, index_enabled = %s WHERE id = %s",
            (display_name, index_enabled, existing.id)
        )

    if index_enabled != existing.index_enabled:
        from backend.search import drop_repository_index, schedule_sync
        if not index_enabled:
            await drop_repository_index(existing.id)
        schedule_sync()

    updated = await get_repo_by_name(name)
    assert updated is not None
    return JSONResponse(content=updated.model_dump())


@router.delete('/api/repositories/{name}')
async def delete_repository(name: str):
    existing = await get_repo_by_name(name)
    if not existing:
        return JSONResponse(status_code=404, content={'error': 'repository not found'})

    async with database.mk_conn() as conn, conn.cursor() as cur:
        await cur.execute("DELETE FROM repositories WHERE id = %s", (existing.id,))

    return JSONResponse(content={'status': 'deleted', 'internal_name': name})


@router.get('/api/browse')
async def browse_directory(path: str, include: list[str] = Query(['files', 'folders'])):
    abs_path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(abs_path):
        return JSONResponse(status_code=400, content={'error': 'path does not exist or is not a directory'})

    want_files = 'files' in include
    want_folders = 'folders' in include
    entries = []
    try:
        with os.scandir(abs_path) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False) and want_folders:
                    entries.append({'name': entry.name, 'type': 'folder', 'path': entry.path})
                elif entry.is_file(follow_symlinks=False) and want_files:
                    entries.append({'name': entry.name, 'type': 'file', 'path': entry.path})
    except PermissionError:
        return JSONResponse(status_code=403, content={'error': 'permission denied'})

    entries.sort(key=lambda e: (0 if e['type'] == 'folder' else 1, e['name'].lower()))
    return JSONResponse(content={'path': abs_path, 'entries': entries})


@router.get('/api/repositories/{repo_name}/files')
async def list_repository_files(repo_name: str):
    files = await get_repository_files(repo_name)
    return JSONResponse(content={"files": files})
