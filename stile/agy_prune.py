"""Retention cleanup of ended Antigravity CLI brain and conversation data (WSL only).

Targets only strict UUID entries under `<root>/brain/<uuid>` (real directories) and
`<root>/conversations/<uuid><ext>` (real regular files for ext in `.pb`, `.db`, `.db-wal`,
`.db-shm`). Never touches settings, config, worktrees, logs, builtins, or symlinks.

All matching conversation files for a UUID are grouped with `brain/<uuid>` as one atomic
per-UUID entry: a recent `.db-wal`/`.db-shm`, a live `/proc` reference to any part, or any
safety refusal keeps the entire UUID.

`stile heal` prunes entries quiet past `keep_days` only when the machine file opts in with
`[placements.wsl.agy_prune]`. `stile agy prune` works even without that table (defaulting to
`~/.gemini/antigravity-cli` and `keep_days = 7.0`) and is a dry run unless `--apply` is given.

Every check that cannot answer keeps the UUID (fail closed). A brain directory holding a git
repository, a `KEEP` file, or a mount point is never deleted. Any live process holding a path
under `brain/<uuid>` or any matching `conversations/<uuid><ext>` file, or naming `<uuid>` on
its command line, keeps the UUID.
"""
from __future__ import annotations

import argparse
import bisect
import math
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
CONV_EXTS = (".pb", ".db", ".db-wal", ".db-shm")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class Unknown(Exception):
    """A check that could not answer; its text says which."""


@dataclass(frozen=True, slots=True)
class Entry:
    uuid: str
    brain_path: str | None
    conv_paths: tuple[str, ...]
    quiet_since: float | None  # newest mtime or ctime across all entries; None if it could not be judged
    size: int  # bytes on disk
    kept: str | None  # why it must not be deleted, or None


# ---------------------------------------------------------------- helpers

def _validate_keep_days(value: float, flag: str = "keep_days") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1:
        raise Usage(f"{flag} must be a finite number >= 1")
    return float(value)


def _validate_root(raw: str, label: str = "--root") -> str:
    if not raw or not os.path.isabs(raw):
        raise Usage(f"{label} must be an absolute path: {raw!r}")
    trimmed = raw.rstrip("/")
    if not trimmed:
        raise Usage(f"{label} must not be /")
    norm = os.path.normpath(raw)
    if norm != trimmed:
        raise Usage(f"{label} must be normalized (no '.' or '..' segments): {raw!r}")
    return norm


def _parse_conv_name(name: str) -> tuple[str, str] | None:
    """Return (uuid, ext) for strict `<uuid><ext>` conversation files, else None."""
    for ext in CONV_EXTS:
        if name.endswith(ext):
            stem = name[:-len(ext)]
            if _UUID.fullmatch(stem):
                return stem, ext
            return None
    return None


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


def _conv_ext(path: str) -> str:
    name = os.path.basename(path)
    parsed = _parse_conv_name(name)
    return parsed[1] if parsed else name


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
    real = os.path.realpath(path)
    try:
        with open(mounts, "rb") as f:
            lines = f.read().split(b"\n")
    except OSError as e:
        raise Unknown(f"cannot read the mount table: {e.strerror}") from None
    for line in lines:
        parts = line.split()
        if len(parts) > 1:
            at = os.fsdecode(re.sub(rb"\\([0-7]{3})", lambda x: bytes([int(x[1], 8)]), parts[1]))
            if at == real or at.startswith(real + os.sep):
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

    def using(self, uuid: str, brain_path: str | None, conv_paths: tuple[str, ...]) -> str | None:
        if brain_path and (held := self.snapshot.holders(brain_path)):
            return f"in use: process {held[0].pid} ({held[0].kind})"
        for conv_path in conv_paths:
            if (fheld := self._file_holder(conv_path)):
                return f"in use: process {fheld[0]} ({fheld[1]}) holding {_conv_ext(conv_path)}"
        return next((f"in use: process {pid} mentions {uuid} on its command line" for pid, line in self.lines if uuid in line), None)


@dataclass
class _Candidate:
    uuid: str
    brain_path: str | None
    conv_paths: tuple[str, ...]
    error: str | None = None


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

    def candidates(self) -> list[_Candidate]:
        """Sorted list of atomic per-UUID candidates for strict UUID real entries."""
        brain_dir = os.path.join(self.root, "brain")
        conv_dir = os.path.join(self.root, "conversations")
        uid = os.getuid()
        brains: dict[str, str] = {}
        convs: dict[str, list[str]] = {}
        errors: dict[str, str] = {}

        def record_err(uuid: str, msg: str) -> None:
            errors.setdefault(uuid, msg)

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
                except OSError as e:
                    record_err(name, f"cannot look at {path}: {e.strerror}")
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    continue
                if st.st_uid != uid:
                    record_err(name, f"{path} is owned by uid {st.st_uid}, not current user")
                    continue
                brains[name] = path

        cst = _stat(conv_dir, follow=False)
        if cst is not None and stat.S_ISDIR(cst.st_mode):
            for name in _names(conv_dir):
                parsed = _parse_conv_name(name)
                if parsed is None:
                    continue
                uuid, _ = parsed
                path = os.path.join(conv_dir, name)
                try:
                    st = os.lstat(path)
                except FileNotFoundError:
                    continue
                except OSError as e:
                    record_err(uuid, f"cannot look at {path}: {e.strerror}")
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_uid != uid:
                    record_err(uuid, f"{path} is owned by uid {st.st_uid}, not current user")
                    continue
                convs.setdefault(uuid, []).append(path)

        all_uuids = sorted(set(brains) | set(convs) | set(errors))
        return [
            _Candidate(u, brains.get(u), tuple(sorted(convs.get(u, ()))), errors.get(u))
            for u in all_uuids
        ]

    def fresh_candidate(self, uuid: str) -> _Candidate | None:
        """O(1) re-discovery of a single UUID's brain dir and conversation files (catches newly appeared .db-wal/.db-shm)."""
        uid = os.getuid()
        brain_path: str | None = None
        conv_paths: list[str] = []
        error: str | None = None

        bpath = os.path.join(self.root, "brain", uuid)
        try:
            bst = os.lstat(bpath)
        except FileNotFoundError:
            pass
        except OSError as e:
            error = f"cannot look at {bpath}: {e.strerror}"
        else:
            if not stat.S_ISLNK(bst.st_mode) and stat.S_ISDIR(bst.st_mode):
                if bst.st_uid != uid:
                    error = f"{bpath} is owned by uid {bst.st_uid}, not current user"
                else:
                    brain_path = bpath

        for ext in CONV_EXTS:
            cpath = os.path.join(self.root, "conversations", uuid + ext)
            try:
                cst = os.lstat(cpath)
            except FileNotFoundError:
                continue
            except OSError as e:
                error = error or f"cannot look at {cpath}: {e.strerror}"
                continue
            if not stat.S_ISLNK(cst.st_mode) and stat.S_ISREG(cst.st_mode):
                if cst.st_uid != uid:
                    error = error or f"{cpath} is owned by uid {cst.st_uid}, not current user"
                else:
                    conv_paths.append(cpath)

        if brain_path is None and not conv_paths and error is None:
            return None
        return _Candidate(uuid, brain_path, tuple(sorted(conv_paths)), error)

    def assess(self, cand: _Candidate, keep_days: float) -> Entry | None:
        """Assess one UUID atomically; return None if gone or modified within `keep_days`."""
        uuid = cand.uuid
        if cand.error:
            return Entry(uuid, cand.brain_path, cand.conv_paths, None, 0, _text(cand.error))

        stop = self.now - keep_days * 86400
        newest = 0.0
        size = 0
        walk: _Walk | None = None
        live_convs: list[str] = []
        brain_path = cand.brain_path
        uid = os.getuid()
        seen_any = False

        for conv_path in cand.conv_paths:
            try:
                cst = os.lstat(conv_path)
            except FileNotFoundError:
                continue
            except OSError as e:
                return Entry(uuid, brain_path, cand.conv_paths, None, size,
                             _text(f"cannot look at {conv_path}: {e.strerror}"))
            if not stat.S_ISREG(cst.st_mode):
                continue
            if cst.st_uid != uid:
                return Entry(uuid, brain_path, cand.conv_paths, None, size,
                             _text(f"{conv_path} is owned by uid {cst.st_uid}, not current user"))
            seen_any = True
            live_convs.append(conv_path)
            newest = max(newest, cst.st_mtime, cst.st_ctime)
            size += _file_size(cst)
            if newest > stop:
                return None

        if brain_path is not None:
            try:
                bst = os.lstat(brain_path)
            except FileNotFoundError:
                brain_path = None
            except OSError as e:
                return Entry(uuid, brain_path, tuple(live_convs), None, size,
                             _text(f"cannot look at {brain_path}: {e.strerror}"))
            else:
                if not stat.S_ISDIR(bst.st_mode):
                    brain_path = None
                elif bst.st_uid != uid:
                    return Entry(uuid, brain_path, tuple(live_convs), None, size,
                                 _text(f"{brain_path} is owned by uid {bst.st_uid}, not current user"))
                else:
                    seen_any = True
                    walk = _walk_brain(brain_path, bst, stop)
                    newest = max(newest, walk.newest)
                    size += walk.size
                    if newest > stop:
                        return None

        if not seen_any:
            return None

        conv_paths = tuple(live_convs)
        reason = self._refusal(uuid, brain_path, conv_paths, walk)
        return Entry(uuid, brain_path, conv_paths, newest, size, None if reason is None else _text(reason))

    def _refusal(self, uuid: str, brain_path: str | None, conv_paths: tuple[str, ...], walk: _Walk | None) -> str | None:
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
            return self.procs().using(uuid, brain_path, conv_paths)
        except Unknown as e:
            return str(e)


def _resolve_config(m: Machine, p: Placement, *, home: str | None = None,
                    root: str | None = None, keep_days: float | None = None) -> tuple[str, float, bool] | None:
    if p != "wsl":
        return None
    facts = m.placements[p].agy_prune
    if facts is None and root is None and keep_days is None:
        return None
    if root is not None:
        eff_root = _validate_root(root, "--root")
    elif facts is not None:
        eff_root = _validate_root(facts.root, "placements.wsl.agy_prune.root")
    else:
        eff_home = home if home is not None else os.environ.get("HOME", "")
        if not eff_home or not os.path.isabs(eff_home):
            raise Usage("HOME must be an absolute path when --root and placements.wsl.agy_prune.root are unset")
        eff_root = _validate_root(os.path.join(eff_home, ".gemini", "antigravity-cli"), "default root")
    eff_days = _validate_keep_days(
        keep_days if keep_days is not None else (facts.keep_days if facts else DEFAULT_KEEP_DAYS),
        "--keep-days" if keep_days is not None else "keep_days",
    )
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
        return [Entry("*", None, (), None, 0, _text(str(e)))]
    out: list[Entry] = []
    for cand in cands:
        try:
            if (entry := run.assess(cand, eff_days)) is not None:
                out.append(entry)
        except OSError as e:
            out.append(Entry(cand.uuid, cand.brain_path, cand.conv_paths, None, 0, _text(f"cannot be judged: {e}")))
    return out


# ---------------------------------------------------------------- deletion

def _delete_brain(path: str) -> None:
    top = os.path.realpath(path)

    def retry(fn, failed, exc):
        # Refuse anything other than unlink/rmdir before touching permissions, and never chmod
        # outside brain/<uuid> (in particular never chmod <root>/brain or follow a swapped symlink).
        if fn not in (os.unlink, os.rmdir):
            raise exc
        for d in (os.path.dirname(failed), failed):
            try:
                st = os.lstat(d)
            except OSError:
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue
            real_d = os.path.realpath(d)
            if real_d == top or real_d.startswith(top + os.sep):
                os.chmod(d, 0o700)
        fn(failed)

    shutil.rmtree(path, onexc=retry)


def _delete_conv(path: str) -> None:
    os.unlink(path)


def _entry_label(entry: Entry) -> str:
    parts = []
    if entry.brain_path:
        parts.append("brain")
    for cp in entry.conv_paths:
        parts.append(_conv_ext(cp))
    return ",".join(parts)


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

    for cand in cands:
        try:
            entry = run.assess(cand, eff_days)
            if entry is None or entry.kept:
                continue
            only_name = dry or eff_report_only
            if not only_name:
                fresh_run = run.fresh()
                fresh_cand = fresh_run.fresh_candidate(cand.uuid)
                if fresh_cand is None:
                    continue
                entry = fresh_run.assess(fresh_cand, eff_days)
                if entry is None or entry.kept:
                    continue
            age_d = (run.now - entry.quiet_since) / 86400 if entry.quiet_since is not None else 0.0
            what = f"{entry.uuid} [{_entry_label(entry)}] ({_mb(entry.size)}, quiet {age_d:.1f} d)"
            if only_name:
                say("would", f"would delete {what}" + (" (report-only)" if eff_report_only else ""))
                continue

            deleted_parts: list[str] = []
            failed_parts: list[str] = []
            targets: list[tuple[str, str, Callable[[str], None]]] = []
            if entry.brain_path:
                targets.append(("brain", entry.brain_path, delete or _delete_brain))
            for cp in entry.conv_paths:
                targets.append((_conv_ext(cp), cp, delete or _delete_conv))

            for label, path, fn in targets:
                try:
                    fn(path)
                except FileNotFoundError:
                    continue
                except Exception as e:  # noqa: BLE001 - report partial failure clearly
                    failed_parts.append(f"{label} ({type(e).__name__}: {e})")
                else:
                    deleted_parts.append(label)

            if failed_parts:
                done = f" (deleted {', '.join(deleted_parts)})" if deleted_parts else ""
                say("failed", f"{entry.uuid} incomplete delete{done}; failed: {'; '.join(failed_parts)}")
            elif deleted_parts:
                say("fixed", f"deleted {what}")
        except Exception as e:  # noqa: BLE001 - foreign files; one UUID error must not abort the sweep
            say("failed", f"{cand.uuid} was not deleted, or not all of it: {type(e).__name__}: {e}")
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
        "conv_paths": list(e.conv_paths),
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
    if args.keep_days is not None:
        _validate_keep_days(args.keep_days, "--keep-days")
    facts = m.placements[p].agy_prune
    home = os.environ.get("HOME", "")
    if args.root is not None:
        eff_root = _validate_root(args.root, "--root")
    elif facts is not None:
        eff_root = _validate_root(facts.root, "placements.wsl.agy_prune.root")
    else:
        if not home or not os.path.isabs(home):
            raise Usage("HOME must be an absolute path when --root and placements.wsl.agy_prune.root are unset")
        eff_root = _validate_root(os.path.join(home, ".gemini", "antigravity-cli"), "default root")
    eff_keep_days = _validate_keep_days(
        args.keep_days if args.keep_days is not None else (facts.keep_days if facts else DEFAULT_KEEP_DAYS),
        "--keep-days" if args.keep_days is not None else "keep_days",
    )
    dry = not args.apply
    now = time.time()
    entries = survey(m, p, now=now, home=home, root=eff_root, keep_days=eff_keep_days)
    due = [e for e in entries if not e.kept]
    kept = [e for e in entries if e.kept]
    reclaimable = sum(e.size for e in due)
    actions = sweep(m, p, dry=dry, now=now, home=home, root=eff_root, keep_days=eff_keep_days, report_only=False)
    if not dry:
        rec = [{"repo": "*", "kind": "agy-prune", "status": st, "detail": d}
               for st, d in actions if st != "would"]
        if rec:
            from . import heal
            try:
                heal.record(p, rec, now)
            except OSError:
                pass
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
