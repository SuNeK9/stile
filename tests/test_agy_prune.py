"""Antigravity CLI retention cleanup (stile/agy_prune.py): strict UUID scoping, fail-closed safety checks,
fresh re-check before delete, dry-run default CLI, and heal opt-in."""
from __future__ import annotations

import dataclasses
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

    def make_conv(self, uuid: str, *, age_days: float = 10.0, content: bytes = b"pbdata") -> Path:
        p = self.convs / f"{uuid}.pb"
        p.write_bytes(content)
        t = self.now - age_days * DAY
        os.utime(p, (t, t))
        return p

    def set_tree_mtime(self, path: Path, t: float) -> None:
        for dirpath, dirnames, filenames in os.walk(path, topdown=False, followlinks=False):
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

    def test_ignores_non_uuid_and_symlinks_and_other_dirs(self):
        self.make_brain("not-a-uuid")
        self.make_conv("not-a-uuid")
        (self.root / "settings.json").write_text("{}")
        (self.root / "config").mkdir()
        (self.root / "worktrees").mkdir()
        (self.root / "log").mkdir()
        (self.root / "builtin").mkdir()
        outside_dir = self.tmp / "outside-dir"
        outside_dir.mkdir()
        outside_file = self.tmp / "outside.pb"
        outside_file.write_bytes(b"keep")
        os.symlink(outside_dir, self.brain / UUID_A)
        os.symlink(outside_file, self.convs / f"{UUID_B}.pb")

        self.assertEqual(agy_prune.survey(self.m, "wsl", **self.kw()), [])
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, **self.kw()), [])
        self.assertTrue((self.root / "settings.json").exists())
        self.assertTrue(outside_dir.exists())
        self.assertTrue(outside_file.exists())

    def test_surveys_brain_only_conv_only_and_both(self):
        self.make_brain(UUID_A)
        self.make_conv(UUID_A)
        self.make_brain(UUID_B)
        self.make_conv(UUID_C)
        entries = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertEqual([e.uuid for e in entries], [UUID_A, UUID_B, UUID_C])
        by_id = {e.uuid: e for e in entries}
        self.assertIsNotNone(by_id[UUID_A].brain_path)
        self.assertIsNotNone(by_id[UUID_A].conv_path)
        self.assertIsNone(by_id[UUID_B].conv_path)
        self.assertIsNone(by_id[UUID_C].brain_path)
        self.assertTrue(all(e.kept is None and e.size > 0 for e in entries))

    def test_recent_brain_file_or_conv_keeps_entire_uuid_not_due(self):
        # Old brain, recent conv
        self.make_brain(UUID_A, age_days=10.0)
        self.make_conv(UUID_A, age_days=2.0)
        # Old conv, recent file inside brain
        b = self.make_brain(UUID_B, age_days=10.0, files={"sub/recent.txt": "hi"})
        self.make_conv(UUID_B, age_days=10.0)
        os.utime(b / "sub" / "recent.txt", (self.now - DAY, self.now - DAY))
        # Both old
        self.make_brain(UUID_C, age_days=10.0)
        self.make_conv(UUID_C, age_days=10.0)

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
        self.make_conv(UUID_A, age_days=10.0)
        [e] = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertEqual(e.kept, "has a KEEP file")
        self.assertEqual(agy_prune.sweep(self.m, "wsl", dry=False, **self.kw()), [])
        self.assertTrue(a.exists())

    def test_keeps_uuid_with_mount_under_brain(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        self.mounts.write_text(f"none {a}/sub tmpfs rw 0 0\n")
        [e] = agy_prune.survey(self.m, "wsl", **self.kw())
        self.assertIn("mounted", e.kept)

    def test_keeps_uuid_held_by_process_cwd_fd_map_or_cmdline(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        b = self.make_brain(UUID_B, age_days=10.0)
        c_pb = self.make_conv(UUID_C, age_days=10.0)
        d_uuid = "44444444-4444-4444-4444-444444444444"
        self.make_conv(d_uuid, age_days=10.0)

        self.process(101, cwd=a)
        self.process(102, argv=("tool", f"--session={UUID_B}"))
        self.process(103, mapped=c_pb)
        self.process(104, fd_target=self.convs / f"{d_uuid}.pb")

        entries = {e.uuid: e for e in agy_prune.survey(self.m, "wsl", **self.kw())}
        self.assertIn("101", entries[UUID_A].kept)
        self.assertIn("102", entries[UUID_B].kept)
        self.assertIn("103", entries[UUID_C].kept)
        self.assertIn("104", entries[d_uuid].kept)
        self.assertTrue(a.exists() and b.exists() and c_pb.exists())

    def test_fails_closed_when_proc_or_mounts_unreadable(self):
        self.make_brain(UUID_A, age_days=10.0)
        [e_mounts] = agy_prune.survey(self.m, "wsl", **self.kw(mounts=str(self.tmp / "missing-mounts")))
        self.assertIn("mount table", e_mounts.kept)
        [e_proc] = agy_prune.survey(self.m, "wsl", **self.kw(proc=str(self.tmp / "missing-proc")))
        self.assertIn("cannot list processes", e_proc.kept)

    def test_dry_run_and_report_only_delete_nothing(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        pb = self.make_conv(UUID_A, age_days=10.0)
        acts = agy_prune.sweep(self.m, "wsl", dry=True, **self.kw())
        self.assertEqual(acts[0][0], "would")
        self.assertTrue(a.exists() and pb.exists())

        m_ro = self.machine(agy_prune_facts=AgyPruneFacts(root=str(self.root), keep_days=7.0, report_only=True))
        acts_ro = agy_prune.sweep(m_ro, "wsl", dry=False, **self.kw())
        self.assertEqual(acts_ro[0][0], "would")
        self.assertIn("report-only", acts_ro[0][1])
        self.assertTrue(a.exists() and pb.exists())

    def test_sweep_deletes_eligible_including_readonly_dir_and_handles_single_error(self):
        a = self.make_brain(UUID_A, age_days=10.0, files={"ro/item.txt": "x"})
        os.chmod(a / "ro", 0o500)
        self.addCleanup(lambda: (a / "ro").exists() and os.chmod(a / "ro", 0o700))
        pb_a = self.make_conv(UUID_A, age_days=10.0)
        b = self.make_brain(UUID_B, age_days=10.0)
        pb_b = self.make_conv(UUID_B, age_days=10.0)

        acts = agy_prune.sweep(self.m, "wsl", dry=False, **self.kw())
        self.assertEqual([s for s, _ in acts], ["fixed", "fixed"])
        self.assertFalse(a.exists() or pb_a.exists() or b.exists() or pb_b.exists())

        # Single-UUID delete error does not abort sweep
        c = self.make_brain(UUID_A, age_days=10.0)
        d = self.make_brain(UUID_B, age_days=10.0)

        def flaky(path: str):
            if UUID_A in path:
                raise PermissionError("busy")
            shutil.rmtree(path)

        acts2 = agy_prune.sweep(self.m, "wsl", dry=False, delete=flaky, **self.kw())
        self.assertEqual([s for s, _ in acts2], ["failed", "fixed"])
        self.assertTrue(c.exists())
        self.assertFalse(d.exists())

    def test_sweep_rechecks_fresh_before_deleting(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        real_fresh = agy_prune._Run.fresh

        def racing_fresh(run_self):
            self.process(202, cwd=a)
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

    def test_cli_works_without_machine_table_and_is_dry_run_by_default(self):
        a = self.make_brain(UUID_A, age_days=10.0)
        pb = self.make_conv(UUID_A, age_days=10.0)
        wsl = dataclasses.replace(self.m.placements["wsl"], agy_prune=None)
        m_none = dataclasses.replace(self.m, placements={**self.m.placements, "wsl": wsl})

        import argparse
        with mock.patch.multiple(agy_prune, PROC=str(self.proc), MOUNTS=str(self.mounts)), \
                mock.patch("stile.agy_prune.time.time", return_value=self.now):
            ns_dry = argparse.Namespace(keep_days=None, root=str(self.root), apply=False)
            out_dry = agy_prune.cmd_agy_prune(m_none, "wsl", ns_dry)
            self.assertTrue(out_dry["dry_run"])
            self.assertEqual(out_dry["due_count"], 1)
            self.assertGreater(out_dry["reclaimable_bytes"], 0)
            self.assertTrue(a.exists() and pb.exists())

            ns_apply = argparse.Namespace(keep_days=7.0, root=str(self.root), apply=True)
            out_apply = agy_prune.cmd_agy_prune(m_none, "wsl", ns_apply)
            self.assertFalse(out_apply["dry_run"])
            self.assertEqual(out_apply["deleted_count"], 1)
            self.assertFalse(a.exists() or pb.exists())

            with self.assertRaises(Usage):
                agy_prune.cmd_agy_prune(m_none, "wsl", argparse.Namespace(keep_days=0.5, root=str(self.root), apply=False))
            with self.assertRaises(Refused):
                agy_prune.cmd_agy_prune(m_none, "windows", ns_dry)

    def test_cli_respects_confine(self):
        import argparse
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
