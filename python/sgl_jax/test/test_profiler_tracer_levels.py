import tempfile
import unittest
from unittest import mock

import jax

from sgl_jax.srt.managers.scheduler_profiler_mixing import _ProfileManager


class TestProfilerTracerLevels(unittest.TestCase):
    """An explicit tracer level of 0 must reach jax.profiler.ProfileOptions.

    0 disables the corresponding tracer; None means "unset, keep JAX's default".
    """

    def _captured_options(self, **levels):
        manager = _ProfileManager()
        with tempfile.TemporaryDirectory() as tmpdir:
            manager.configure(
                output_dir=tmpdir,
                num_steps=1,
                interesting_stages=["decode"],
                **levels,
            )
            with mock.patch.object(jax.profiler, "start_trace") as start_trace:
                manager._do_start(stage="decode")
        return start_trace.call_args.kwargs["profiler_options"]

    def test_explicit_zero_disables_tracers(self):
        options = self._captured_options(host_tracer_level=0, python_tracer_level=0)
        self.assertEqual(options.host_tracer_level, 0)
        self.assertEqual(options.python_tracer_level, 0)

    def test_none_keeps_jax_defaults(self):
        options = self._captured_options()
        defaults = jax.profiler.ProfileOptions()
        self.assertEqual(options.host_tracer_level, defaults.host_tracer_level)
        self.assertEqual(options.python_tracer_level, defaults.python_tracer_level)

    def test_explicit_nonzero_is_applied(self):
        options = self._captured_options(host_tracer_level=3, python_tracer_level=1)
        self.assertEqual(options.host_tracer_level, 3)
        self.assertEqual(options.python_tracer_level, 1)


class TestStandaloneProfileHandshake(unittest.TestCase):
    def scheduler(self):
        from sgl_jax.srt.managers.scheduler_profiler_mixing import (
            SchedulerProfilerMixin,
        )

        scheduler = SchedulerProfilerMixin()
        scheduler.init_profier()
        scheduler.forward_ct = 100
        scheduler.standalone_worker = mock.Mock()
        return scheduler

    def test_both_profilers_ready_before_scheduling_and_flushed_before_idle(self):
        scheduler = self.scheduler()
        calls = []
        scheduler.standalone_worker.profile_draft.side_effect = lambda path, *args: calls.append(
            "draft-start" if path else "draft-stop"
        )
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.dict("os.environ", {"JAX_PLATFORMS": "cpu"}),
            mock.patch.object(
                jax.profiler,
                "start_trace",
                side_effect=lambda *a, **kw: calls.append("target-start"),
            ),
            mock.patch.object(
                jax.profiler, "stop_trace", side_effect=lambda: calls.append("target-stop")
            ),
        ):
            scheduler.start_profile(tmpdir, None, 10, 2, 0, "test")
            self.assertEqual(calls, ["draft-start", "target-start"])
            self.assertTrue(scheduler.profile_in_progress)
            self.assertEqual(scheduler.profiler_target_forward_ct, 110)
            scheduler.stop_profile()
            self.assertFalse(scheduler.profile_in_progress)
            self.assertEqual(calls, ["draft-start", "target-start", "target-stop", "draft-stop"])

    def test_target_start_failure_stops_draft_trace(self):
        scheduler = self.scheduler()
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.dict("os.environ", {"JAX_PLATFORMS": "cpu"}),
            mock.patch.object(
                jax.profiler, "start_trace", side_effect=RuntimeError("start failed")
            ),
            self.assertRaisesRegex(RuntimeError, "start failed"),
        ):
            scheduler.start_profile(tmpdir, None, 10, 2, 0, "test")
        scheduler.standalone_worker.profile_draft.assert_called_with(None)
        self.assertFalse(scheduler.profile_in_progress)


if __name__ == "__main__":
    unittest.main()
