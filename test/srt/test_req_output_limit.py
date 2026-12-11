"""Output limits must also hold when one speculative step accepts many tokens."""

import unittest

from sgl_jax.srt.managers.schedule_batch import Req
from sgl_jax.srt.sampling.sampling_params import SamplingParams


class TestReqOutputLimit(unittest.TestCase):
    def make_req(self, limit):
        return Req(
            rid="output-limit",
            origin_input_text="",
            origin_input_ids=[42],
            sampling_params=SamplingParams(max_new_tokens=limit, ignore_eos=True),
        )

    def test_speculative_step_crosses_output_limit(self):
        for overshoot in (0, 1, 2, 3):
            with self.subTest(overshoot=overshoot):
                req = self.make_req(1024)
                req.output_ids = list(range(1023))
                req.check_finished()
                self.assertFalse(req.finished())
                req.output_ids.extend(range(1023, 1024 + overshoot))
                req.check_finished(1 + overshoot)
                self.assertTrue(req.finished())
                self.assertEqual(req.output_ids_through_stop, list(range(1024)))
                self.assertEqual(len(req.output_ids), 1024 + overshoot)

    def test_delayed_overlap_token_does_not_extend_finished_output(self):
        req = self.make_req(2)
        req.output_ids = [10, 11]
        req.check_finished()
        req.output_ids.append(12)
        req.check_finished()
        self.assertEqual(req.output_ids_through_stop, [10, 11])

    def test_incremental_detokenizer_receives_only_bounded_tail(self):
        req = self.make_req(4)
        req.output_ids = [10, 11]
        ids, _ = req.init_incremental_detokenize()
        self.assertEqual(ids, [42, 10, 11])
        req.output_ids.extend([12, 13, 14, 15])
        req.check_finished(4)
        ids, _ = req.init_incremental_detokenize()
        self.assertEqual(ids, [42, 10, 11, 12, 13])


if __name__ == "__main__":
    unittest.main()
