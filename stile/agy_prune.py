"""Retention cleanup of ended Antigravity CLI brain and conversation data (WSL only).

Targets only strict UUID entries under `<root>/brain/<uuid>` (real directories) and
`<root>/conversations/<uuid>.pb` (real regular files). Never touches settings, config,
worktrees, logs, builtins, or symlinks.

`stile heal` prunes entries quiet past `keep_days` only when the machine file opts in with
`[placements.wsl.agy_prune]`. `stile agy prune` works even without that table (defaulting to
`~/.gemini/antigravity-cli` and `keep_days = 7.0`) and is a dry run unless `--apply` is given.

Every check that cannot answer keeps the UUID (fail closed). A brain directory holding a git
repository, a `KEEP` file, or a mount point is never deleted. Any live process holding a path
under `brain/<uuid>` or `conversations/<uuid>.pb`, or naming `<uuid>` on its command line,
keeps the UUID.
"""
from __future__ import annotations

import argparse
import bisect
import os
import re
import shutil
import stat
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import cli, confine, worktree_state, worktrees
from .errors import Refused, Usage
from .machine import Machine, Placement

PROC = "/proc"
MOUNTS = "/proc/self/mounts"
KEEP = "KEEP"
DEFAULT_KEEP_DAYS = 7.0
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class Unknown(Exception):
    """A check that could not answer; its text says which."""


@dataclass(frozen=True, slots=True)
class Entry:
    uuid: str
    brain_path: str | None
    conv_path: str | None
    quiet_since: float | None  # newest mtime or ctime across all entries; None if it could not be judged
    size: int  # bytes on disk
    kept: str | None  # why it must not be deleted, or None


# ---------------------------------------------------------------- filesystem helpers

def _stat(path: str, follow: bool = False) -> os.stat_result | None:
    """None only when the path does not exist; any other error raises Unknown."""
    try:
        return os.stat(path, follow_symlinks=follow)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as e:
        raise Unknown(f"cannot look at {path}: {e.strerror}") from None


def _names(folder: str) -> list[str]:
    """Entries of a directory, empty only when the directory does not exist."""
    try:
        return os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as e:
        raise Unknown(f"cannot list {folder}: {e.strerror}") from None


def _file_size(s: os.stat_result) -> int:
    return s.st_blocks * 512 if s.st_blocks else s.st_size


def _text(x: str) -> str:
    return os.fsencode(x).decode("utf-8", "replace")


def _mb(n: int) -> str:
    return f"{n / 1024 ** 2:.1f} MB"


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(t))


# ---------------------------------------------------------------- one UUID

@dataclass(slots=True)
class _Walk:
    newest: float
    size: int = 0
    error: str | None = None
    mounted: bool = False
    repos: int = 0


def _walk_brain(top: str, st: os.stat_result, stop_after: float) -> _Walk:
    """Walk `top` without following symlinks or crossing filesystems. Stops early if anything
    is newer than `stop_after`."""
    w = _Walk(max(st.st_mtime, st.st_ctime), _file_size(st))
    stack = [top]
    while stack and w.newest <= stop_after:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                entries = list(it)
            names = {e.name for e in entries}
            if ".git" not in d[len(top):].split(os.sep) and (".git" in names or {"HEAD", "objects", "refs"} <= names):
                w.repos += 1
            for e in entries:
                s = e.stat(follow_symlinks=False)
                w.newest = max(w.newest, s.st_mtime, s.st_ctime)
                w.size += _file_size(s)
                if w.newest > stop_after:
                    return w
                if stat.S_ISDIR(s.st_mode):
                    if s.st_dev != st.st_dev:
                        w.mounted = True
                    else:
                        stack.append(e.path)
        except OSError as e:
            w.error = f"cannot read {d}: {e.strerror}"
    return w


def _mounted_under(path: str, mounts: str) -> bool:
    try:
        with open(mounts, "rb") as f:
            lines = f.read().split(b"\n")
    except OSError as e:
        raise Unknown(f"cannot read the mount table: {e.strerror}") from None
    for line in lines:
        parts = line.split()
        if len(parts) > 1:
            at = os.fsdecode(re.sub(rb"\\([0-7]{3})", lambda x: bytes([int(x[1], 8)]), parts[1]))
            if at == path or at.startswith(path + os.sep):
                return True
    return False


class _Processes:
    """One look at /proc: processes with cwd/exe/map/fd under a path, or mentioning the UUID on cmdline."""

    def __init__(self, proc: str):
        try:
            pids = [n for n in os.listdir(proc) if n.isdigit() and int(n) != os.getpid()]
        except OSError as e:
            raise Unknown(f"cannot list processes: {e.strerror}") from None
        self.snapshot = worktree_state.ProcSnapshot(proc, once=True)
        self.index = self.snapshot._load()
        self.lines = [(pid, "\0".join(b[1])) for pid in pids if (b := worktree_state.proc_basics(proc, pid)) is not None]

    def _file_holder(self, path: str) -> tuple[str, str] | None:
        # ProcSnapshot appends os.sep for fd/cwd but not for map/exe; check both.
        if (held := self.snapshot.holders(path)):
            return held[0].pid, held[0].kind
        norm = worktrees._norm(path)
        for i in range(bisect.bisect_left(self.index, (norm,)), len(self.index)):
            p_, pid, kind = self.index[i]
            if p_ != norm:
                break
            return pid, kind
        return None

    def using(self, uuid: str, brain_path: str | None, conv_path: str | None) -> str | None:
        if brain_path and (held := self.snapshot.holders(brain_path)):
            return f"in use: process {held[0].pid} ({held[0].kind})"
        if conv_path and (fheld := self._file_holder(conv_path)):
            return f"in use: process {fheld[0]} ({fheld[1]})"
        return next((f"in use: process {pid} mentions {uuid} on its command line" for pid, line in self.lines if uuid in line), None)


@dataclass
class _Run:
    root: str
    now: float
    proc: str
    mounts: str
    _procs: _Processes | None = None

    def procs(self) -> _Processes:
        if self._procs is None:
            self._procs = _Processes(self.proc)
        return self._procs

    def fresh(self) -> "_Run":
        return _Run(self.root, self.now, self.proc, self.mounts)

    def candidates(self) -> list[tuple[str, str | None, str | None]]:
        """Sorted list of (uuid, brain_path_or_None, conv_path_or_None) for strict UUID real entries."""
        brain_dir = os.path.join(self.root, "brain")
        conv_dir = os.path.join(self.root, "conversations")
        found: dict[str, tuple[str | None, str | None]] = {}

        bst = _stat(brain_dir, follow=False)
        if bst is not None and stat.S_ISDIR(bst.st_mode):
            for name in _names(brain_dir):
                if not _UUID.fullmatch(name):
                    continue
                path = os.path.join(brain_dir, name)
                try:
                    st = os.lstat(path)
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
                    found[name] = (path, None)

        cst = _stat(conv_dir, follow=False)
        if cst is not None and stat.S_ISDIR(cst.st_mode):
            for name in _names(conv_dir):
                if not name.endswith(".pb"):
                    continue
                uuid = name[:-3]
                if not _UUID.fullmatch(uuid):
                    continue
                path = os.path.join(conv_dir, name)
                try:
                    st = os.lstat(path)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                    prev_brain, _ = found.get(uuid, (None, None))
                    found[uuid] = (prev_brain, path)

        return [(u, found[u][0], found[u][1]) for u in sorted(found)]

    def assess(self, uuid: str, brain_path: str | None, conv_path: str | None, keep_days: float) -> Entry | None:
        """Assess one UUID; return None if gone or modified within `keep_days`."""
        stop = self.now - keep_days * 86400
        newest = 0.0
        size = 0
        walk: _Walk | None = None
        seen_any = False

        if conv_path is not None:
            try:
                cst = os.lstat(conv_path)
            except FileNotFoundError:
                conv_path = None
            else:
                if not stat.S_ISREG(cst.st_mode) or cst.st_uid != os.getuid():
                    conv_path = None
                else:
                    seen_any = True
                    newest = max(newest, cst.st_mtime, cst.st_ctime)
                    size += _file_size(cst)
                    if newest > stop:
                        return None

        if brain_path is not None:
            try:
                bst = os.lstat(brain_path)
            except FileNotFoundError:
                brain_path = None
            else:
                if not stat.S_ISDIR(bst.st_mode) or bst.st_uid != os.getuid():
                    brain_path = None
                else:
                    seen_any = True
                    walk = _walk_brain(brain_path, bst, stop)
                    newest = max(newest, walk.newest)
                    size += walk.size
                    if newest > stop:
                        return None

        if not seen_any:
            return None

        reason = self._refusal(uuid, brain_path, conv_path, walk)
        return Entry(uuid, brain_path, conv_path, newest, size, None if reason is None else _text(reason))

    def _refusal(self, uuid: str, brain_path: str | None, conv_path: str | None, walk: _Walk | None) -> str | None:
        try:
            if walk is not None:
                if walk.error:
                    return walk.error
                if walk.repos:
                    return f"holds {walk.repos} git repo(s), a person decides"
                if _stat(os.path.join(brain_path, KEEP), follow=False) is not None:  # type: ignore[arg-type]
                    return "has a KEEP file"
                if walk.mounted or _mounted_under(brain_path, self.mounts):  # type: ignore[arg-type]
                    return "a filesystem is mounted on or under it"
            return self.procs().using(uuid, brain_path, conv_path)
        except Unknown as e:
            return str(e)


def _resolve_config(m: Machine, p: Placement, *, home: str | None = None,
                    root: str | None = None, keep_days: float | None = None) -> tuple[str, float, bool] | None:
    if p != "wsl":
        return None
    facts = m.placements[p].agy_prune
    if facts is None and root is None and keep_days is None:
        return None
    eff_home = home if home is not None else os.environ.get("HOME", "")
    eff_root = root if root is not None else (facts.root if facts else os.path.join(eff_home, ".gemini", "antigravity-cli"))
    eff_days = float(keep_days) if keep_days is not None else (facts.keep_days if facts else DEFAULT_KEEP_DAYS)
    eff_report = facts.report_only if facts is not None else False
    return eff_root, eff_days, eff_report


def survey(m: Machine, p: Placement, *, now: float | None = None, home: str | None = None,
           proc: str | None = None, mounts: str | None = None, root: str | None = None,
           keep_days: float | None = None) -> list[Entry]:
    """Every UUID entry quiet for `keep_days` or longer. Read-only."""
    cfg = _resolve_config(m, p, home=home, root=root, keep_days=keep_days)
    if cfg is None:
        return []
    eff_root, eff_days, _ = cfg
    run = _Run(eff_root, time.time() if now is None else now, proc or PROC, mounts or MOUNTS)
    try:
        cands = run.candidates()
    except Unknown as e:
        return [Entry("*", None, None, None, 0, _text(str(e)))]
    out: list[Entry] = []
    for uuid, brain_path, conv_path in cands:
        try:
            if (entry := run.assess(uuid, brain_path, conv_path, eff_days)) is not None:
                out.append(entry)
        except OSError as e:
            out.append(Entry(uuid, brain_path, conv_path, None, 0, _text(f"cannot be judged: {e}")))
    return out


# ---------------------------------------------------------------- deletion

def _delete_brain(path: str) -> None:
    def retry(fn, failed, exc):  # chmod directories only, never through a symlink
        for d in (os.path.dirname(failed), failed):
            if stat.S_ISDIR(os.lstat(d).st_mode):
                os.chmod(d, 0o700)
        if fn not in (os.unlink, os.rmdir):
            raise exc
        fn(failed)
    shutil.rmtree(path, onexc=retry)


def _delete_conv(path: str) -> None:
    os.unlink(path)


def sweep(m: Machine, p: Placement, *, dry: bool, now: float | None = None, home: str | None = None,
          proc: str | None = None, mounts: str | None = None, root: str | None = None,
          keep_days: float | None = None, report_only: bool | None = None,
          delete: Callable[[str], None] | None = None,
          report: Callable[[str, str], None] = lambda status, text: None) -> list[tuple[str, str]]:
    """Delete (or, with `dry` or `report_only`, name) every UUID quiet past `keep_days` with no keep reason.
    Each due unkept UUID is re-assessed from a fresh look immediately before deleting."""
    cfg = _resolve_config(m, p, home=home, root=root, keep_days=keep_days)
    if cfg is None:
        return []
    eff_root, eff_days, cfg_report_only = cfg
    eff_report_only = cfg_report_only if report_only is None else report_only
    run = _Run(eff_root, time.time() if now is None else now, proc or PROC, mounts or MOUNTS)
    out: list[tuple[str, str]] = []

    def say(status: str, text: str) -> None:
        out.append((status, _text(text)))
        report(status, _text(text))

    try:
        cands = run.candidates()
    except Unknown as e:
        say("failed", f"cannot list {eff_root}: {e}")
        return out

    for uuid, brain_path, conv_path in cands:
        try:
            entry = run.assess(uuid, brain_path, conv_path, eff_days)
            if entry is None or entry.kept:
                continue
            only_name = dry or eff_report_only
            if not only_name:
                entry = run.fresh().assess(uuid, brain_path, conv_path, eff_days)
                if entry is None or entry.kept:
                    continue
            age_d = (run.now - entry.quiet_since) / 86400 if entry.quiet_since is not None else 0.0
            parts = []
            if entry.brain_path:
                parts.append("brain")
            if entry.conv_path:
                parts.append("conv")
            what = f"{entry.uuid} [{','.join(parts)}] ({_mb(entry.size)}, quiet {age_d:.1f} d)"
            if only_name:
                say("would", f"would delete {what}" + (" (report-only)" if eff_report_only else ""))
                continue
            if entry.brain_path:
                try:
                    if delete is not None:
                        delete(entry.brain_path)
                    else:
                        _delete_brain(entry.brain_path)
                except FileNotFoundError:
                    pass
            if entry.conv_path:
                try:
                    if delete is not None:
                        delete(entry.conv_path)
                    else:
                        _delete_conv(entry.conv_path)
                except FileNotFoundError:
                    pass
            say("fixed", f"deleted {what}")
        except Exception as e:  # noqa: BLE001 - foreign files; one UUID error must not abort the sweep
            say("failed", f"{uuid} was not deleted, or not all of it: {type(e).__name__}: {e}")
    return out


# ---------------------------------------------------------------- CLI

def _args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--keep-days", dest="keep_days", type=float, default=None,
                     help="keep UUIDs modified within this many days (default: config or 7, minimum 1)")
    sub.add_argument("--root", default=None,
                     help="override the Antigravity CLI root directory (default: config or ~/.gemini/antigravity-cli)")
    sub.add_argument("--apply", action="store_true",
                     help="delete eligible UUIDs (dry run by default)")


def _entry_row(e: Entry) -> dict:
    return {
        "uuid": e.uuid,
        "brain_path": e.brain_path,
        "conv_path": e.conv_path,
        "quiet_since": e.quiet_since,
        "bytes": e.size,
        "kept": e.kept,
    }


def _render_lines(entries: list[Entry], actions: list[tuple[str, str]], root: str, keep_days: float, dry: bool) -> list[str]:
    due = [e for e in entries if not e.kept]
    kept = [e for e in entries if e.kept]
    reclaimable = sum(e.size for e in due)
    head = (f"agy prune ({root}, keep_days={keep_days:g}, {'dry-run' if dry else 'apply'}): "
            f"{len(due)} due ({_mb(reclaimable)}), {len(kept)} kept")
    out = [head]
    for e in kept:
        when = _when(e.quiet_since) if e.quiet_since is not None else "unknown"
        out.append(f"  kept {e.uuid} ({_mb(e.size)}, quiet since {when}): {e.kept}")
    for status, detail in actions:
        out.append(f"  {status}: {detail}")
    if not due and not kept:
        out.append(f"  nothing quiet for {keep_days:g} d")
    return out


def cmd_agy_prune(m: Machine, p: Placement, args: argparse.Namespace) -> dict:
    if p != "wsl":
        raise Refused("stile agy prune is WSL only (it reads /proc and mounts)")
    if (why := confine.confined(p, lane_env=m.lanes.env)):
        return {"placement": p, "confined": why, "entries": [], "actions": [],
                "text": f"stile agy prune does not run here ({why}): {confine.HINT}."}
    if args.keep_days is not None and args.keep_days < 1:
        raise Usage("--keep-days must be at least 1")
    facts = m.placements[p].agy_prune
    home = os.environ.get("HOME", "")
    eff_root = args.root or (facts.root if facts else os.path.join(home, ".gemini", "antigravity-cli"))
    eff_keep_days = args.keep_days if args.keep_days is not None else (facts.keep_days if facts else DEFAULT_KEEP_DAYS)
    dry = not args.apply
    now = time.time()
    entries = survey(m, p, now=now, home=home, root=eff_root, keep_days=eff_keep_days)
    due = [e for e in entries if not e.kept]
    kept = [e for e in entries if e.kept]
    reclaimable = sum(e.size for e in due)
    actions = sweep(m, p, dry=dry, now=now, home=home, root=eff_root, keep_days=eff_keep_days, report_only=False)
    deleted = sum(1 for st, _ in actions if st == "fixed")
    failed = sum(1 for st, _ in actions if st == "failed")
    text = "\n".join(_render_lines(entries, actions, eff_root, eff_keep_days, dry))
    return {
        "placement": p,
        "root": eff_root,
        "keep_days": eff_keep_days,
        "dry_run": dry,
        "due_count": len(due),
        "kept_count": len(kept),
        "deleted_count": deleted,
        "failed_count": failed,
        "reclaimable_bytes": reclaimable,
        "entries": [_entry_row(e) for e in entries],
        "actions": [{"status": st, "detail": d} for st, d in actions],
        "text": text,
    }


cli.register("agy prune", _args, cmd_agy_prune,
             help="List or prune old ended Antigravity CLI brain/conversation data (WSL only).")
