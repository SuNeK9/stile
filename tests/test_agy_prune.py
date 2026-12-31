"""Antigravity CLI retention cleanup (stile/agy_prune.py): strict UUID scoping, .pb/.db/.db-wal/.db-shm
atomic grouping, fail-closed safety checks, fresh re-check before delete, dry-run default CLI, and heal opt-in."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from stile import agy_prune, heal
from stile.errors import Refused, Usage
from stile.machine import AgyPruneFacts
from tests.fixtures import git, machine_from_raw, min_raw

DAY = 86400.0
UUID_A = "11111111-1111-1111-1111-111111111111"
UUID_B = "22222222-2222-2222-2222-222222222222"
UUID_C = "33333333-3333-3333-3333-333333333333"
UUID_D = "44444444-4444-4444-4444-444444444444"


@unittest.skipUnless(sys.platform.startswith("linux"), "agy prune is WSL only: it reads /proc and mounts")
class AgyPruneCase(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name).resolve()
        self.root = self.tmp / "agy"
        self.brain = self.root / "brain"
        self.convs = self.root / "conversations"
        self.brain.mkdir(parents=True)
        self.convs.mkdir(parents=True)
        self.proc = self.tmp / "proc"
        self.proc.mkdir()
        self.mounts = self.tmp / "mounts"
        self.mounts.write_text("proc /proc proc rw 0 0\n")
        self.now = time.time() + 10 * DAY
        self.old = self.now - 10 * DAY
        self.m = self.machine()

    def machine(self, *, agy_prune_facts: AgyPruneFacts | None = None):
        m = machine_from_raw(min_raw())
        if agy_prune_facts is None:
            agy_prune_facts = AgyPruneFacts(root=str(self.root), keep_days=7.0, report_only=False)
        wsl = dataclasses.replace(m.placements["wsl"], agy_prune=agy_prune_facts, git=shutil.which("git"))
        return dataclasses.replace(m, placements={**m.placements, "wsl": wsl})

    def kw(self, **extra):
        base = dict(now=self.now, proc=str(self.proc), mounts=str(self.mounts))
        base.update(extra)
        return base

    def make_brain(self, uuid: str, *, age_days: float = 10.0, files: dict[str, str] | None = None) -> Path:
        d = self.brain / uuid
        d.mkdir(parents=True, exist_ok=True)
        t = self.now - age_days * DAY
        for rel, content in (files or {"note.txt": "hello\n"}).items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
            os.utime(p, (t, t))
        os.utime(d, (t, t))
        return d

    def make_conv(self, uuid: str, ext: str = ".pb", *, age_days: float = 10.0, content: bytes = b"convdata") -> Path:
        p = self.convs / f"{uuid}{ext}"
        p.write_bytes(content)
        t = self.now - age_days * DAY
        os.utime(p, (t, t))
        return p

    def set_tree_mtime(self, path: Path, t: float) -> None:
        for dirpath, _dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
            for n in filenames:
                p = os.path.join(dirpath, n)
                if not os.path.islink(p):
                    os.utime(p, (t, t))
            os.utime(dirpath, (t, t))

    def process(self, pid: int, *, cwd: Path | None = None, fd_target: Path | None = None,
                argv: tuple[str, ...] = ("sleep", "10"), mapped: Path | None = None):
        d = self.proc / str(pid)
        (d / "fd").mkdir(parents=True)
        (d / "comm").write_text(f"{argv[0]}\n")
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        (d / "stat").write_text(f"{pid} ({argv[0]}) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100 0 0 0\n")
        os.symlink(str(cwd or self.tmp), d / "cwd")
        if fd_target is not None:
            os.symlink(str(fd_target), d / "fd" / "3")
        if mapped is not None:
            (d / "maps").write_text(f"00400000-00401000 r--p 00000000 00:01 1 {mapped}\n")
        return d

    def test_ignores_non_uuid_unknown_ext_symlinks_and_other_dirs(self):
        self.make_brain("not-a-uuid")
        self.make_conv("not-a-uuid", ".db")
        self.make_conv(UUID_C, ".tmp")
        (self.root / "settings.json").write_text("{}")
        (self.root / "config").mkdir()
        (self.root / "worktrees").mkdir()
        (self.root / "log").mkdir()
        (self.root / "builtin").mkdir()
        outside_dir = self.tmp / "outside-dir"
        outside_dir.mkdir()
        outside_file = self.tmp / "outside.db"
        outside_file.write_bytes(b"keep")
        os.symlink(outside_dir, self.brain / UUID_A)
        os.symlink(outside_file, self.convs / f"{UUID_B}.db")

        self.assertEqual(agy_prune.survey(self.m, "wsl", **self.kw()), [])
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, **self.kw()), [])
        self.assertTrue((self.root / "settings.json").exists())
        self.assertTrue(outside_dir.exists())
        self.assertTrue(outside_file.exists())

    def test_surveys_brain_only_conv_only_and_atomic_db_group(self):
        self.make_brain(UUID_A)
        self.make_conv(UUID_A, ".db")
        wal = self.make_conv(UUID_A, ".db-wal")
        shm = self.make_conv(UUID_A, ".db-shm")
        self.make_brain(UUID_B)
        self.make_conv(UUID_C, ".pb")
        entries = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertEqual([e.uuid for e in entries], [UUID_A, UUID_B, UUID_C])
        by_id = {e.uuid: e for e in entries}
        self.assertIsNotNone(by_id[UUID_A].brain_path)
        self.assertEqual(sorted(os.path.basename(p) for p in by_id[UUID_A].conv_paths),
                         sorted([f"{UUID_A}.db", wal.name, shm.name]))
        self.assertEqual(by_id[UUID_B].conv_paths, ())
        self.assertIsNone(by_id[UUID_C].brain_path)
        self.assertEqual(len(by_id[UUID_C].conv_paths), 1)
        self.assertTrue(all(e.kept is None and e.size > 0 for e in entries))

    def test_recent_db_wal_or_brain_file_keeps_entire_uuid(self):
        # Old brain, .db, .db-shm, but recent .db-wal -> entire UUID is not due
        self.make_brain(UUID_A, age_days=10.0)
        self.make_conv(UUID_A, ".db", age_days=10.0)
        self.make_conv(UUID_A, ".db-shm", age_days=10.0)
        self.make_conv(UUID_A, ".db-wal", age_days=1.0)
        # Old conv, recent file inside brain
        b = self.make_brain(UUID_B, age_days=10.0, files={"sub/recent.txt": "hi"})
        self.make_conv(UUID_B, ".db", age_days=10.0)
        os.utime(b / "sub" / "recent.txt", (self.now - DAY, self.now - DAY))
        # All old
        self.make_brain(UUID_C, age_days=10.0)
        self.make_conv(UUID_C, ".pb", age_days=10.0)

        entries = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertEqual([e.uuid for e in entries], [UUID_C])

    def test_keeps_uuid_with_git_repo_normal_or_bare(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        git("init", "-q", str(a / "repo"), cwd=self.tmp)
        self.set_tree_mtime(a, self.old)

        b = self.make_brain(UUID_B, age_days=10.0)
        git("init", "-q", "--bare", str(b / "bare.git"), cwd=self.tmp)
        self.set_tree_mtime(b, self.old)

        entries = {e.uuid: e for e in agy_prune.survey(self.m, "wsl", **self.kw())}
        self.assertIn("git repo", entries[UUID_A].kept)
        self.assertIn("git repo", entries[UUID_B].kept)
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, **self.kw()), [])
        self.assertTrue(a.exists() and b.exists())

    def test_keeps_uuid_with_keep_file(self):
        a = self.make_brain(UUID_A, age_days=10.0, files={"KEEP": ""})
        self.make_conv(UUID_A, ".db", age_days=10.0)
        [e] = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertEqual(e.kept, "has a KEEP file")
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, **self.kw()), [])
        self.assertTrue(a.exists())

    def test_keeps_uuid_with_mount_under_brain_and_symlinked_root(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        link_root = self.tmp / "agy-link"
        os.symlink(self.root, link_root)
        self.mounts.write_text(f"none {a}/sub tmpfs rw 0 0\n")
        [e] = agy_prune.survey(self.m, "wsl", **self.kw(root=str(link_root)))
        self.assertIn("mounted", e.kept)

    def test_keeps_uuid_held_by_process_cwd_fd_map_wal_or_cmdline(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        b = self.make_brain(UUID_B, age_days=10.0)
        c_db = self.make_conv(UUID_C, ".db", age_days=10.0)
        self.make_brain(UUID_D, age_days=10.0)
        d_wal = self.make_conv(UUID_D, ".db-wal", age_days=10.0)

        self.process(101, cwd=a)
        self.process(102, argv=("tool", f"--session={UUID_B}"))
        self.process(103, mapped=c_db)
        self.process(104, fd_target=d_wal)

        entries = {e.uuid: e for e in agy_prune.survey(self.m, "wsl", **self.kw())}
        self.assertIn("101", entries[UUID_A].kept)
        self.assertIn("102", entries[UUID_B].kept)
        self.assertIn("103", entries[UUID_C].kept)
        self.assertIn("104", entries[UUID_D].kept)
        self.assertTrue(a.exists() and b.exists() and c_db.exists() and d_wal.exists())

    def test_fails_closed_when_proc_or_mounts_unreadable(self):
        self.make_brain(UUID_A, age_days=10.0)
        [e_mounts] = agy_prune.survey(self.m, "wsl", **self.kw(mounts=str(self.tmp / "missing-mounts")))
        self.assertIn("mount table", e_mounts.kept)
        [e_proc] = agy_prune.survey(self.m, "wsl", **self.kw(proc=str(self.tmp / "missing-proc")))
        self.assertIn("cannot list processes", e_proc.kept)

    def test_candidates_handles_eacces_and_wrong_uid_fail_closed(self):
        self.make_brain(UUID_A, age_days=10.0)
        self.make_conv(UUID_B, ".db", age_days=10.0)
        real_lstat = os.lstat

        def fake_lstat(path, *a, **kw):
            if UUID_A in str(path):
                raise PermissionError(13, "Permission denied")
            st = real_lstat(path, *a, **kw)
            if UUID_B in str(path):
                # Clone stat result with a different uid
                return type("St", (), {k: getattr(st, k) for k in dir(st) if k.startswith("st_")} | {"st_uid": st.st_uid + 1})()
            return st

        with mock.patch("os.lstat", side_effect=fake_lstat):
            entries = {e.uuid: e for e in agy_prune.survey(self.m, "wsl", **self.kw())}
        self.assertIn("Permission denied", entries[UUID_A].kept)
        self.assertIn("owned by uid", entries[UUID_B].kept)

    def test_delete_brain_never_chmod_parent_or_swapped_symlink(self):
        a = self.make_brain(UUID_A, age_days=10.0, files={"sub/file.txt": "x"})
        os.chmod(self.brain, 0o755)
        before_brain_mode = stat.S_IMODE(os.lstat(self.brain).st_mode)
        outside = self.tmp / "outside-target"
        outside.mkdir()
        os.chmod(outside, 0o555)
        self.addCleanup(lambda: os.chmod(outside, 0o755))
        os.symlink(outside, a / "evil-link")

        def fake_rmtree(path, onexc=None):
            # Trigger onexc on a non-unlink/rmdir fn: must re-raise before any chmod
            with self.assertRaises(PermissionError):
                onexc(os.open, str(a / "evil-link"), PermissionError(13, "nope"))
            # Trigger onexc on a path through a symlink outside top: must NOT chmod outside
            with mock.patch("os.unlink"):
                onexc(os.unlink, str(a / "evil-link" / "x"), PermissionError(13, "nope"))
            # Even if fn=os.rmdir targets <root>/brain, <root>/brain must NOT be chmod'd to 0o700
            with mock.patch("os.rmdir"):
                onexc(os.rmdir, str(self.brain), PermissionError(13, "nope"))

        with mock.patch("shutil.rmtree", side_effect=fake_rmtree):
            agy_prune._delete_brain(str(a))
        self.assertEqual(stat.S_IMODE(os.lstat(self.brain).st_mode), before_brain_mode)
        self.assertEqual(stat.S_IMODE(os.lstat(outside).st_mode), 0o555)

    def test_dry_run_and_report_only_delete_nothing(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        db = self.make_conv(UUID_A, ".db", age_days=10.0)
        acts = agy_prune.sweep(self.m, "wsl", dry=True, **self.kw())
        self.assertEqual(acts[0][0], "would")
        self.assertTrue(a.exists() and db.exists())

        m_ro = self.machine(agy_prune_facts=AgyPruneFacts(root=str(self.root), keep_days=7.0, report_only=True))
        acts_ro = agy_prune.sweep(m_ro, "wsl", dry=False, **self.kw())
        self.assertEqual(acts_ro[0][0], "would")
        self.assertIn("report-only", acts_ro[0][1])
        self.assertTrue(a.exists() and db.exists())

    def test_sweep_deletes_atomic_db_group_and_handles_missing_and_partial_failure(self):
        a = self.make_brain(UUID_A, age_days=10.0, files={"ro/item.txt": "x"})
        os.chmod(a / "ro", 0o500)
        self.addCleanup(lambda: (a / "ro").exists() and os.chmod(a / "ro", 0o700))
        db_a = self.make_conv(UUID_A, ".db", age_days=10.0)
        wal_a = self.make_conv(UUID_A, ".db-wal", age_days=10.0)
        shm_a = self.make_conv(UUID_A, ".db-shm", age_days=10.0)
        b = self.make_brain(UUID_B, age_days=10.0)
        pb_b = self.make_conv(UUID_B, ".pb", age_days=10.0)

        acts = agy_prune.sweep(self.m, "wsl", dry=False, **self.kw())
        self.assertEqual([s for s, _ in acts], ["fixed", "fixed"])
        self.assertIn(".db-wal", acts[0][1])
        self.assertFalse(a.exists() or db_a.exists() or wal_a.exists() or shm_a.exists() or b.exists() or pb_b.exists())

        # All targets raising FileNotFoundError emits NO "fixed"
        c_only = self.make_brain(UUID_C, age_days=10.0)
        def vanish(path: str):
            raise FileNotFoundError(path)
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, delete=vanish, **self.kw()), [])
        shutil.rmtree(c_only)

        # Partial failure after brain is deleted reports both deleted and failed
        self.make_brain(UUID_A, age_days=10.0)
        self.make_conv(UUID_A, ".db", age_days=10.0)
        self.make_brain(UUID_B, age_days=10.0)

        def flaky(path: str):
            if path.endswith(".db"):
                raise PermissionError("busy")
            shutil.rmtree(path)

        acts2 = agy_prune.sweep(self.m, "wsl", dry=False, delete=flaky, **self.kw())
        self.assertEqual([s for s, _ in acts2], ["failed", "fixed"])
        self.assertIn("deleted brain", acts2[0][1])
        self.assertIn(".db", acts2[0][1])
        self.assertIn("busy", acts2[0][1])

    def test_sweep_rechecks_fresh_and_catches_new_wal(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        self.make_conv(UUID_A, ".db", age_days=10.0)
        real_fresh = agy_prune._Run.fresh

        def racing_fresh(run_self):
            # A live .db-wal appears right before delete
            self.make_conv(UUID_A, ".db-wal", age_days=0.5)
            return real_fresh(run_self)

        with mock.patch.object(agy_prune._Run, "fresh", racing_fresh):
            acts = agy_prune.sweep(self.m, "wsl", dry=False, **self.kw())
        self.assertEqual(acts, [])
        self.assertTrue(a.exists())

    def test_opt_in_absent_returns_empty_without_overrides(self):
        self.make_brain(UUID_A, age_days=10.0)
        wsl = dataclasses.replace(self.m.placements["wsl"], agy_prune=None)
        m_none = dataclasses.replace(self.m, placements={**self.m.placements, "wsl": wsl})
        self.assertEqual(agy_prune.survey(m_none, "wsl", **self.kw()), [])
        self.assertEqual(agy_prune.sweep(m_none, "wsl", dry=False, **self.kw()), [])
        self.assertEqual(heal.heal_agy_prune(m_none, "wsl", False, **self.kw()), [])
        self.assertEqual(agy_prune.survey(self.m, "windows", **self.kw()), [])

    def test_rejects_nan_inf_and_bad_root(self):
        for bad_days in (float("nan"), float("inf"), float("-inf"), 0.5, -1.0):
            with self.assertRaises(Usage):
                agy_prune.survey(self.m, "wsl", **self.kw(keep_days=bad_days))
            with self.assertRaises(Usage):
                agy_prune.cmd_agy_prune(self.m, "wsl", argparse.Namespace(keep_days=bad_days, root=str(self.root), apply=False))
        for bad_root in ("relative/dir", "/tmp/../etc", "/", ""):
            with self.assertRaises(Usage):
                agy_prune.cmd_agy_prune(self.m, "wsl", argparse.Namespace(keep_days=7.0, root=bad_root, apply=False))
        # Empty HOME when no config root and no --root
        wsl = dataclasses.replace(self.m.placements["wsl"], agy_prune=None)
        m_none = dataclasses.replace(self.m, placements={**self.m.placements, "wsl": wsl})
        with mock.patch.dict(os.environ, {"HOME": ""}):
            with self.assertRaises(Usage):
                agy_prune.cmd_agy_prune(m_none, "wsl", argparse.Namespace(keep_days=None, root=None, apply=False))

    def test_cli_works_without_machine_table_dry_run_default_and_records_apply(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        db = self.make_conv(UUID_A, ".db", age_days=10.0)
        wsl = dataclasses.replace(self.m.placements["wsl"], agy_prune=None)
        m_none = dataclasses.replace(self.m, placements={**self.m.placements, "wsl": wsl})
        log_path = self.tmp / "heal.jsonl"

        with mock.patch.multiple(agy_prune, PROC=str(self.proc), MOUNTS=str(self.mounts)), \
                mock.patch("stile.agy_prune.time.time", return_value=self.now), \
                mock.patch("stile.heal._log", lambda pl: str(log_path)):
            ns_dry = argparse.Namespace(keep_days=None, root=str(self.root), apply=False)
            out_dry = agy_prune.cmd_agy_prune(m_none, "wsl", ns_dry)
            self.assertTrue(out_dry["dry_run"])
            self.assertEqual(out_dry["due_count"], 1)
            self.assertGreater(out_dry["reclaimable_bytes"], 0)
            self.assertTrue(a.exists() and db.exists())
            self.assertFalse(log_path.exists())

            ns_apply = argparse.Namespace(keep_days=7.0, root=str(self.root), apply=True)
            out_apply = agy_prune.cmd_agy_prune(m_none, "wsl", ns_apply)
            self.assertFalse(out_apply["dry_run"])
            self.assertEqual(out_apply["deleted_count"], 1)
            self.assertFalse(a.exists() or db.exists())
            row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["actions"][0]["kind"], "agy-prune")
            self.assertEqual(row["actions"][0]["status"], "fixed")

            with self.assertRaises(Refused):
                agy_prune.cmd_agy_prune(m_none, "windows", ns_dry)

    def test_cli_respects_confine(self):
        wsl = dataclasses.replace(self.m.placements["wsl"], agy_prune=None)
        m_none = dataclasses.replace(self.m, placements={**self.m.placements, "wsl": wsl})
        with mock.patch("stile.agy_prune.confine.confined", return_value="lane jail"):
            out = agy_prune.cmd_agy_prune(m_none, "wsl", argparse.Namespace(keep_days=None, root=str(self.root), apply=True))
        self.assertEqual(out["confined"], "lane jail")
        self.assertEqual(out["actions"], [])

    def test_file_size_uses_blocks_or_st_size(self):
        s_blocks = type("S", (), {"st_blocks": 8, "st_size": 10})()
        s_zero = type("S", (), {"st_blocks": 0, "st_size": 123})()
        self.assertEqual(agy_prune._file_size(s_blocks), 4096)
        self.assertEqual(agy_prune._file_size(s_zero), 123)


if __name__ == "__main__":
    unittest.main()
