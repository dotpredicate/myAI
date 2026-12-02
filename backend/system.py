import asyncio
from contextlib import suppress
import fnmatch
import os
import shutil
from pathlib import Path
from typing import NamedTuple, Optional, List
from backend.domain import ScopeSpec, RepositoryConfig
from backend.repositories import get_repo_by_name


from backend import paths

# Paths and configuration
REPOSITORIES_VROOT = "/repositories"
WORKSPACE_VROOT = "/workspace"
MAX_OUTPUT_CHARS = 32 * 1024

# Credential-like entries at a repository root, hidden from sandboxed commands.
# Matched only at the root and not configurable; see README.
HIDDEN_ENTRY_NAMES = frozenset({
    ".aws", ".ssh", ".npmrc", ".netrc", ".git-credentials",
})
HIDDEN_ENTRY_GLOBS = (
    ".env*", "*.pem", "*.key", "*.p12", "*.pfx",
    "id_rsa*", "id_ed25519*", "id_ecdsa*", "*.kdbx",
)


def _is_hidden(name: str) -> bool:
    return name in HIDDEN_ENTRY_NAMES or any(
        fnmatch.fnmatchcase(name, pattern) for pattern in HIDDEN_ENTRY_GLOBS
    )


def _hidden_entries(repo_path: str) -> list[tuple[str, bool, bool]]:
    """credential-like root entries as (name, is_dir, is_mountpoint)."""
    entries: list[tuple[str, bool, bool]] = []
    with os.scandir(repo_path) as scan:
        for entry in scan:
            if not _is_hidden(entry.name):
                continue
            is_dir = entry.is_dir(follow_symlinks=False)
            entries.append((entry.name, is_dir, os.path.ismount(entry.path)))
    return entries


def _visible_entries(repo_path: str) -> list[str]:
    """root entries of a repository that are not credential-like."""
    with os.scandir(repo_path) as scan:
        return sorted(entry.name for entry in scan if not _is_hidden(entry.name))


def _truncate_output(text: str, label: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    omitted = len(text) - MAX_OUTPUT_CHARS
    return text[:MAX_OUTPUT_CHARS] + f"\n...[truncated {omitted} chars of {label}]"


def space_dir_for(workspace_id: int) -> Path:
    path = paths.SPACES_ROOT / str(workspace_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sandbox_dir_for(conversation_id: int) -> Path:
    path = paths.SANDBOXES_ROOT / str(conversation_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_sandbox(conversation_id: int) -> None:
    shutil.rmtree(paths.SANDBOXES_ROOT / str(conversation_id), ignore_errors=True)


def is_safe_vpath(vpath: Path, expected_vroot: Path, allowed_scopes: Optional[List[ScopeSpec]] = None) -> tuple[bool, str]:
    try:
        parts = vpath.parts
        if ".." in parts:
            return False, "Path traversal detected: '..' not allowed"

        if not vpath.is_relative_to(expected_vroot):
            return False, f"Path must be under {expected_vroot}"

        if allowed_scopes is not None:
            for scope in allowed_scopes:
                scope_root = expected_vroot / scope.internal_name
                if vpath == scope_root or vpath.is_relative_to(scope_root):
                    return True, ""

            names = [s.internal_name for s in allowed_scopes]
            return False, f"Access denied: path is not in allowed scopes {names}"

        return True, ""
    except Exception as e:
        return False, f"Path validation error: {str(e)}"


def is_safe_realpath(realpath: Path, expected_root: Path) -> bool:
    try:
        return realpath.resolve(strict=False).is_relative_to(expected_root.resolve(strict=False))
    except (OSError, RuntimeError):
        return False


def vpath_to_realpath(vpath: Path, vroot: str, base_dir: str) -> Path:
    parts = list(vpath.parts)
    if parts and parts[0] == "/":
        parts = parts[1:]

    if parts and parts[0] == vroot.lstrip("/"):
        parts = parts[1:]

    return Path(base_dir) / Path(*parts)


def resolve_space_vpath(vpath: Path, workspace_id: int) -> Optional[Path]:
    safe, _ = is_safe_vpath(vpath, Path(WORKSPACE_VROOT))
    if not safe:
        return None

    root = space_dir_for(workspace_id)
    realpath = vpath_to_realpath(vpath, WORKSPACE_VROOT, str(root))
    if not is_safe_realpath(realpath, root):
        return None
    return realpath


async def get_repo_from_vpath(vpath: Path) -> Optional[RepositoryConfig]:
    """Extract repo internal_name from a vpath like /repositories/myproject/... and return its RepositoryConfig."""

    try:
        vroot = Path(REPOSITORIES_VROOT)
        rel = vpath.relative_to(vroot)
        repo_name = rel.parts[0]
        return await get_repo_by_name(repo_name)
    except (ValueError, IndexError):
        return None


async def resolve_repo_vpath(vpath: Path) -> Optional[Path]:
    """Resolve a vpath under /repositories/ to a real filesystem path using the repo's stored path."""

    repo = await get_repo_from_vpath(vpath)
    if not repo:
        return None
    try:
        vroot = Path(REPOSITORIES_VROOT)
        rel = vpath.relative_to(vroot)
        # rel looks like: repo_internal_name/path/to/file, strip repo_internal_name
        rel_parts = rel.parts[1:]
        return Path(repo.path) / Path(*rel_parts)
    except (ValueError, IndexError):
        return None


class ShellResult(NamedTuple):
    returncode: Optional[int]
    stdout: str
    stderr: str


async def run_sandboxed_command(
    command: str,
    scopes: Optional[List[ScopeSpec]],
    workspace_id: int,
    conversation_id: int,
) -> ShellResult:
    workspace_path = os.path.abspath(str(space_dir_for(workspace_id)))
    sandbox_path = os.path.abspath(str(sandbox_dir_for(conversation_id)))

    bwrap_args = [
        "bwrap",
        "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/lib64", "/lib64",
        "--ro-bind", "/bin", "/bin",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", WORKSPACE_VROOT,
        "--setenv", "TMPDIR", "/tmp",
        # Without a locale, tools fall back to a non-UTF-8 character set and
        # their output decodes as replacement characters.
        "--setenv", "LANG", "C.UTF-8",
        "--unshare-all",
        "--die-with-parent",
        # A tty inherited from the server would let a command push input into it
        # (TIOCSTI) instead of only reading and writing its own pipes.
        "--new-session",
        "--cap-drop", "ALL",
        "--bind", workspace_path, WORKSPACE_VROOT,
        "--bind", sandbox_path, "/sandbox",
        "--chdir", WORKSPACE_VROOT,
        "--dir", REPOSITORIES_VROOT,
    ]

    if not scopes:
        scopes = []

    for scope in scopes:
        scope_path = scope.path
        if not scope_path or not os.path.isdir(scope_path):
            continue
        vroot = f"{REPOSITORIES_VROOT}/{scope.internal_name}"
        hidden = _hidden_entries(scope_path)
        # A hidden file that is itself a mountpoint cannot be shadowed by an
        # overmount; rebuild the root and leave it out instead.
        if any(not is_dir and is_mount for _, is_dir, is_mount in hidden):
            bwrap_args.extend(["--tmpfs", vroot])
            for name in _visible_entries(scope_path):
                bwrap_args.extend(["--ro-bind", os.path.join(scope_path, name), f"{vroot}/{name}"])
            continue
        bwrap_args.extend(["--ro-bind", scope_path, vroot])
        for name, is_dir, _ in hidden:
            vpath = f"{vroot}/{name}"
            if is_dir:
                bwrap_args.extend(["--tmpfs", vpath])
            else:
                bwrap_args.extend(["--ro-bind", "/dev/null", vpath])

    bwrap_args.extend([
        "bash", "-c", command
    ])

    try:
        process = await asyncio.create_subprocess_exec(
            *bwrap_args,
            # A command that reads stdin sees EOF instead of the server's stdin.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                process.kill()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.communicate(), timeout=5)
            raise

        return ShellResult(
            process.returncode,
            _truncate_output(stdout.decode(errors="replace"), "stdout"),
            _truncate_output(stderr.decode(errors="replace"), "stderr"),
        )
    except Exception as e:
        return ShellResult(
            returncode=None,
            stdout='',
            stderr=str(e),
        )
