import unittest
from array import array
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import build_kv_layer_ids, setup_state_kv_args
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_pp_mixin import (
    PPBatchMetadata,
    SchedulerPPMixin,
    _pp_can_skip_output_comm,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    PPProxyTensors,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2ForCausalLM, _owns_input_embedding
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPPNextN(CustomTestCase):
    def test_argument_scope(self):
        args = ServerArgs.__new__(ServerArgs)
        args.pp_size = 2
        args.speculative_algorithm = "EAGLE"
        args.model_path = args.speculative_draft_model_path = "checkpoint"
        args.revision = args.speculative_draft_model_revision = "main"
        args.speculative_eagle_topk = 1
        args.enable_multi_layer_eagle = False
        args.load_format = "auto"
        args.speculative_draft_load_format = None
        config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[]), num_nextn_predict_layers=1
        )
        with patch.object(ServerArgs, "get_model_config", return_value=config):
            for architecture in (
                "GlmMoeDsaForCausalLM",
                "DeepseekV3ForCausalLM",
                "DeepseekV32ForCausalLM",
            ):
                config.hf_config.architectures = [architecture]
                for mode in ("null", "prefill"):
                    args.disaggregation_mode = mode
                    self.assertTrue(args.pp_nextn)
                    args._check_pp_nextn()
            for field, value in (
                ("disaggregation_mode", "decode"),
                ("speculative_eagle_topk", 2),
                ("enable_multi_layer_eagle", True),
                ("speculative_draft_model_path", "other"),
                ("speculative_draft_model_revision", "other"),
                ("speculative_draft_load_format", "presharded"),
            ):
                with self.subTest(field=field), patch.object(args, field, value):
                    with self.assertRaises(ValueError):
                        args._check_pp_nextn()
            with patch.object(config, "num_nextn_predict_layers", 2):
                with self.assertRaises(ValueError):
                    args._check_pp_nextn()
            config.hf_config.architectures = ["OtherModel"]
            with self.assertRaises(ValueError):
                args._check_pp_nextn()
        args.pp_size = 1
        self.assertFalse(args.pp_nextn)

    def test_pp_graph_defaults_and_explicit_backend(self):
        args = ServerArgs.__new__(ServerArgs)
        args.pp_size = 2
        args.speculative_algorithm = "EAGLE"
        args.cuda_graph_config = SimpleNamespace(
            prefill=SimpleNamespace(backend=Backend.BREAKABLE),
            decode=SimpleNamespace(backend=Backend.DISABLED),
        )
        args._cuda_graph_config_locked = {(Phase.PREFILL, "backend")}
        with self.assertRaisesRegex(ValueError, "eager prefill"):
            args._apply_cuda_graph_compatibility()
        args._cuda_graph_config_locked.clear()
        args._apply_cuda_graph_compatibility()
        self.assertEqual(args.cuda_graph_config.prefill.backend, Backend.DISABLED)
        self.assertEqual(args.cuda_graph_config.decode.backend, Backend.DISABLED)

    def test_embedding_ownership_and_sharing(self):
        for rank in range(3):
            pp = SimpleNamespace(is_first_rank=rank == 0, is_last_rank=rank == 2)
            self.assertEqual(_owns_input_embedding(pp, "EAGLE"), rank in (0, 2))
            self.assertEqual(_owns_input_embedding(pp, None), rank == 0)

        target = DeepseekV2ForCausalLM.__new__(DeepseekV2ForCausalLM)
        torch.nn.Module.__init__(target)
        target.model = torch.nn.Module()
        target.model.embed_tokens = torch.nn.Embedding(7, 4)
        target.lm_head = torch.nn.Linear(4, 7, bias=False)
        draft = Mock(spec=["set_embed_and_head", "set_lm_head_from_target"])
        worker = EagleDraftWorker.__new__(EagleDraftWorker)
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=target)
        )
        worker.draft_runner = SimpleNamespace(model=draft)
        worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        worker.hot_token_id = None
        with get_context().override_server_args(speculative_draft_lm_head_vp_size=1):
            worker.init_lm_head()
        embed, head = draft.set_embed_and_head.call_args.args
        self.assertIs(embed, target.model.embed_tokens.weight)
        self.assertIs(head, target.lm_head.weight)
        draft.set_lm_head_from_target.assert_called_once_with(target.lm_head)

    def test_chunked_prefill_and_scalar_decode_extend_draft_kv(self):
        proxy = PPProxyTensors({"hidden_states": torch.ones(1, 2)})
        worker = EAGLEWorkerV2.__new__(EAGLEWorkerV2)
        worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        worker.need_hidden_states_before_norm = False
        worker._target_worker = Mock()
        draft = EagleDraftWorker.__new__(EagleDraftWorker)
        worker._draft_worker = draft
        draft.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        draft.need_hidden_states_before_norm = False
        draft.seed_dsa_topk_from_draft_extend = False
        draft.topk = 1
        draft.draft_tp_context = lambda _: nullcontext()
        draft.draft_runner = Mock(canary_manager=None)
        draft.draft_runner.forward.return_value.logits_output = SimpleNamespace(
            next_token_logits=torch.tensor([[1.0, 2.0]]),
            hidden_states=torch.tensor([[7.0, 8.0]]),
        )
        inspected = []

        def build_forward(draft_batch, runner, **kwargs):
            self.assertIs(runner, draft.draft_runner)
            self.assertIs(draft_batch.out_cache_loc, batch.out_cache_loc)
            self.assertIs(draft_batch.spec_info.hidden_states, target_hidden)
            self.assertEqual(kwargs["capture_hidden_mode"], CaptureHiddenMode.LAST)
            inspected.append(draft_batch)
            return draft_batch

        with (
            patch.object(ForwardBatch, "init_new", side_effect=build_forward),
            patch.object(
                eagle_worker_v2, "speculative_moe_backend_context", nullcontext
            ),
            patch.object(
                eagle_worker_v2, "speculative_moe_a2a_backend_context", nullcontext
            ),
            patch.object(eagle_worker_v2, "fast_topk", torch.topk),
            get_context().override_server_args(
                speculative_use_rejection_sampling=False
            ),
        ):
            warm_req, hit_req = object(), object()
            length = 112640
            chunks = [
                (i, min(i + 32768, length), warm_req) for i in range(0, length, 32768)
            ]
            chunks.extend(
                [
                    (107008, length, hit_req),
                    (length, length + 1, hit_req),
                    (length + 1, length + 2, hit_req),
                ]
            )
            for start, end, req in chunks:
                decode = start >= length
                sampled = 97 + max(0, end - length)
                next_prompt = end if end < length else None
                batch = ScheduleBatch(
                    reqs=[req],
                    forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    input_ids=(
                        torch.tensor([sampled - 1])
                        if decode
                        else torch.arange(start, end)
                    ),
                    out_cache_loc=torch.arange(start, end),
                    prefix_lens=None if decode else [start],
                    extend_lens=None if decode else [end - start],
                    seq_lens=torch.tensor([end]),
                    seq_lens_cpu=torch.tensor([end]),
                    chunked_req=req if next_prompt is not None else None,
                    chunked_req_next_prompt_token=next_prompt,
                    contains_last_prefill_chunk=next_prompt is None,
                )
                original_ids = batch.input_ids.clone()
                target_hidden = torch.zeros(batch.input_ids.numel(), 2)
                worker.target_worker.forward_batch_generation.return_value = (
                    GenerationBatchResult(
                        logits_output=SimpleNamespace(
                            hidden_states=target_hidden, mm_input_embeds=None
                        ),
                        next_token_ids=torch.tensor([sampled]),
                    )
                )
                result = worker.forward_batch_generation(batch, pp_proxy_tensors=proxy)
                target_call = worker.target_worker.forward_batch_generation.call_args
                self.assertIs(target_call.kwargs["pp_proxy_tensors"], proxy)
                self.assertEqual(
                    target_call.kwargs["capture_hidden_mode"], CaptureHiddenMode.FULL
                )
                self.assertEqual(result.next_draft_input.bonus_tokens.item(), sampled)
                self.assertEqual(inspected[-1].forward_mode, ForwardMode.EXTEND)
                self.assertEqual(inspected[-1].prefix_lens, [start])
                self.assertEqual(inspected[-1].extend_lens, [end - start])
                expected_tail = sampled if next_prompt is None else next_prompt
                torch.testing.assert_close(
                    inspected[-1].input_ids,
                    torch.cat((original_ids[1:], torch.tensor([expected_tail]))),
                )
                torch.testing.assert_close(batch.input_ids, original_ids)
                self.assertIsNone(batch.spec_info)
        self.assertEqual(draft.draft_runner.forward.call_count, len(chunks))

    def test_prefix_and_middle_chunk_output(self):
        shared = array("q", range(107009))
        prompt = RadixKey(
            shared + array("q", [10]) * (112640 - len(shared)), is_bigram=True
        )
        warm = RadixKey(shared + array("q", [11]), is_bigram=True)
        self.assertEqual(warm.match(prompt, page_size=64), 107008)
        batch = ScheduleBatch(
            reqs=[object()],
            forward_mode=ForwardMode.EXTEND,
            contains_last_prefill_chunk=False,
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin.envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.get",
            return_value=True,
        ):
            self.assertTrue(_pp_can_skip_output_comm(batch, pp_nextn=False))
            self.assertFalse(_pp_can_skip_output_comm(batch, pp_nextn=True))

    def test_pd_and_ifb_result_ring(self):
        scheduler = SchedulerPPMixin()
        scheduler.future_map = Mock()
        tokens = torch.tensor([10, 20])
        seed = EagleDraftInput(
            topk_p=torch.tensor([[0.9], [0.8]]),
            topk_index=torch.tensor([[2], [7]]),
            hidden_states=torch.randn(2, 4),
            bonus_tokens=tokens,
        )
        for algorithm in (SpeculativeAlgorithm.EAGLE, SpeculativeAlgorithm.NONE):
            for has_dsa_seed in (True, False):
                seed.dsa_topk_indices = (
                    torch.tensor([[1, -1], [0, 1]], dtype=torch.int32)
                    if has_dsa_seed
                    else None
                )
                batch = ScheduleBatch(
                    reqs=[],
                    req_pool_indices=torch.tensor([4, 1]),
                    spec_algorithm=algorithm,
                )
                fields = scheduler._pp_prepare_tensor_dict(
                    GenerationBatchResult(next_token_ids=tokens, next_draft_input=seed),
                    batch,
                )
                for rank in (0, 1):
                    scheduler.pp_group = SimpleNamespace(is_first_rank=rank == 0)
                    scheduler.tp_worker = SimpleNamespace(
                        model_runner=SimpleNamespace(sampling_observer=None)
                    )
                    result = scheduler._pp_prep_batch_result(
                        batch,
                        PPBatchMetadata(can_run_cuda_graph=False),
                        PPProxyTensors(dict(fields)),
                    )
                    torch.testing.assert_close(result.next_token_ids, tokens)
                    self.assertIs(batch.spec_info, result.next_draft_input)
                    indices, payload = scheduler.future_map.stash.call_args.args
                    self.assertIs(indices, batch.req_pool_indices)
                    torch.testing.assert_close(payload.bonus_tokens, tokens)
                    if algorithm.is_none():
                        self.assertEqual(set(fields), {"next_token_ids"})
                        self.assertIsNone(result.next_draft_input)
                    else:
                        for key in (
                            "topk_p",
                            "topk_index",
                            "hidden_states",
                            "bonus_tokens",
                            "dsa_topk_indices",
                        ):
                            torch.testing.assert_close(
                                getattr(result.next_draft_input, key),
                                getattr(seed, key),
                            )

    def test_last_stage_shares_layer_split_scratch_and_allocator(self):
        target_pool = Mock(spec=LayerSplitDSATokenToKVPool)
        for pp_rank in (0, 1):
            worker = EagleDraftWorker.__new__(EagleDraftWorker)
            worker.ps = SimpleNamespace(pp_rank=pp_rank, pp_size=2)
            worker.server_args = SimpleNamespace(disaggregation_mode="prefill")
            worker.target_worker = SimpleNamespace(
                model_runner=SimpleNamespace(token_to_kv_pool=target_pool)
            )
            worker.draft_runner = SimpleNamespace(
                layer_info=SimpleNamespace(num_effective_layers=1),
                model_config=SimpleNamespace(num_nextn_predict_layers=1),
            )
            worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
            worker.draft_worker = Mock()
            config, req_pool, allocator = object(), object(), object()
            with (
                patch.object(worker, "init_token_map"),
                patch.object(worker, "init_lm_head"),
                patch("sglang.srt.utils.common.is_hcu", return_value=True),
                get_context().override_server_args(
                    speculative_use_rejection_sampling=False
                ),
            ):
                worker.alloc_memory_pool(config, req_pool, allocator)
            self.assertIs(
                worker.draft_runner.dsa_layer_split_scratch_source,
                target_pool if pp_rank == 1 else None,
            )
            worker.draft_worker.alloc_memory_pool.assert_called_once_with(
                memory_pool_config=config,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
            )

    def test_layer_split_mooncake_main_and_index_k_layer_ids(self):
        def make_pool(start, count, rank, offset=0):
            pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
            pool.start_layer = start
            pool.layer_num = count
            pool.indexer_layer_ids = range(start, start + count)
            pool.layer_shard_rank = rank
            pool.layer_shard_size = 8
            pool.layer_shard_rank_offset = offset
            ids = pool.get_kv_layer_ids()
            infos = ([100 + i for i in ids], [512] * len(ids), [64] * len(ids))
            pool.get_contiguous_buf_infos = Mock(return_value=infos)
            pool.get_state_buf_infos = Mock(return_value=infos)
            pool.get_index_k_cache_transfer_abi = Mock(return_value="same-index-layout")
            return pool

        # Six layers ensure CP7 owns only the draft on the final stage.
        all_ids = []
        for pp_rank in range(2):
            for cp_rank in range(8):
                ids = [3 * pp_rank + cp_rank] if cp_rank < 3 else []
                target = make_pool(3 * pp_rank, 3, cp_rank)
                draft = make_pool(0, 1, cp_rank, offset=7) if pp_rank == 1 else None
                owns_draft = (pp_rank, cp_rank) == (1, 7)
                if draft is not None:
                    self.assertEqual(
                        draft.get_kv_layer_ids(), [0] if owns_draft else []
                    )
                sender_draft = draft if owns_draft else None
                kv_ids = build_kv_layer_ids(
                    token_to_kv_pool=target,
                    draft_token_to_kv_pool=sender_draft,
                    num_draft_entries=int(owns_draft),
                    num_hidden_layers=6,
                )
                args = SimpleNamespace()
                setup_state_kv_args(args, target, sender_draft, total_kv_layers=6)
                self.assertEqual(kv_ids, ids + ([6] if owns_draft else []))
                self.assertEqual(
                    [i for group in args.state_layer_ids for i in group], kv_ids
                )
                all_ids.extend(kv_ids)
        self.assertEqual(sorted(all_ids), list(range(7)))


if __name__ == "__main__":
    unittest.main()
