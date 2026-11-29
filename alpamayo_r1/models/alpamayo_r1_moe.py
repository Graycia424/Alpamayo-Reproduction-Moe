"""MoE variant of Alpamayo R1 ?C 3 lightweight experts with a learned router."""

import copy
import logging
from typing import Any

import einops
import hydra.utils as hyu
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, StoppingCriteriaList
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import LogitsProcessorList

from alpamayo_r1.action_space import ActionSpace
from alpamayo_r1.config import AlpamayoR1MoEConfig
from alpamayo_r1.diffusion.base import BaseDiffusion
from alpamayo_r1.models.base_model import ReasoningVLA, SPECIAL_TOKENS
from alpamayo_r1.models.alpamayo_r1 import ExpertLogitsProcessor
from alpamayo_r1.models.router import ExpertRouter
from alpamayo_r1.models.moe_loss import load_balancing_loss
from alpamayo_r1.models.token_utils import (
    StopAfterEOS,
    extract_text_tokens,
    replace_padding_after_eos,
    to_special_token,
)

logger = logging.getLogger(__name__)


class AlpamayoR1MoE(ReasoningVLA):
    """Mixture-of-Experts variant: 3 lightweight experts + router."""

    config_class = AlpamayoR1MoEConfig
    base_model_prefix = "vlm"

    def __init__(
        self,
        config: AlpamayoR1MoEConfig,
        pretrained_modules: dict[str, nn.Module] | None = None,
        original_vocab_size: int | None = None,
    ):
        super().__init__(config, pretrained_modules, original_vocab_size, print_param_count=False)

        num_experts = config.num_experts
        expert_text_config = copy.deepcopy(self.vlm.config.text_config)
        if config.expert_cfg is not None:
            for k, v in config.expert_cfg.items():
                setattr(expert_text_config, k, v)

        # Shared modules
        self.action_space: ActionSpace = hyu.instantiate(config.action_space_cfg)
        self.diffusion: BaseDiffusion = hyu.instantiate(
            config.diffusion_cfg, x_dims=self.action_space.get_action_space_dims()
        )

        # Per-expert modules
        experts, in_projs, out_projs = [], [], []
        for _ in range(num_experts):
            expert = AutoModel.from_config(copy.deepcopy(expert_text_config))
            del expert.embed_tokens
            experts.append(expert)
            in_projs.append(
                hyu.instantiate(
                    config.action_in_proj_cfg,
                    in_dims=self.action_space.get_action_space_dims(),
                    out_dim=expert_text_config.hidden_size,
                )
            )
            out_projs.append(
                hyu.instantiate(
                    config.action_out_proj_cfg,
                    in_features=expert_text_config.hidden_size,
                    out_features=self.action_space.get_action_space_dims()[-1],
                )
            )
        self.experts = nn.ModuleList(experts)
        self.action_in_projs = nn.ModuleList(in_projs)
        self.action_out_projs = nn.ModuleList(out_projs)

        # Router
        vlm_hidden_dim = self.vlm.config.text_config.hidden_size
        self.router = ExpertRouter(vlm_hidden_dim, config.router_hidden_dim, num_experts)

        # Dtype alignment
        if config.keep_same_dtype:
            dtype = self.experts[0].dtype
            for m in [self.diffusion, *self.action_in_projs, *self.action_out_projs, self.router]:
                m.to(dtype=dtype)

        # Freeze VLM
        for p in self.vlm.parameters():
            p.requires_grad = False

        self.post_init()

    # ------------------------------------------------------------------
    # Hidden-state extraction helpers
    # ------------------------------------------------------------------
    def _extract_hidden_ranges(
        self, hidden_states: torch.Tensor, token_ids: torch.Tensor, start_id: int, end_id: int
    ) -> torch.Tensor:
        """Pool the first complete token span whose hidden states are available."""
        batch_size, length, width = hidden_states.shape
        pooled = hidden_states.new_zeros((batch_size, 1, width))
        for i, ids in enumerate(token_ids):
            starts = (ids == start_id).nonzero(as_tuple=True)[0]
            if len(starts) == 0:
                continue
            start = starts[0].item() + 1
            ends = (ids[start:] == end_id).nonzero(as_tuple=True)[0]
            if len(ends):
                stop = min(start + ends[0].item(), length)
                if stop > start:
                    pooled[i, 0] = hidden_states[i, start:stop].mean(dim=0)
        return pooled

    def _pool_image_hidden(self, hidden_states, token_ids):
        image_mask = (token_ids == self.vlm.config.image_token_id).unsqueeze(-1)
        count = image_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return (hidden_states * image_mask).sum(dim=1, keepdim=True) / count

    @torch.no_grad()
    def sample_trajectories_from_data_with_vlm_rollout(
        self,
        data: dict[str, Any],
        top_p: float = 0.98,
        top_k: int | None = None,
        temperature: float = 0.6,
        num_traj_samples: int = 6,
        num_traj_sets: int = 1,
        diffusion_kwargs: dict[str, Any] | None = None,
        *args: Any,
        use_coc_for_routing: bool = True,
        use_coc_for_decoding: bool = True,
        routing_checkpoint: str | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
        """Choose one expert per input and control CoC routing and decoding separately."""
        num_samples = num_traj_samples * num_traj_sets
        history_xyz = data["ego_history_xyz"]
        history_rot = data["ego_history_rot"]
        batch_size = history_xyz.shape[0]
        tokenized_data = dict(data["tokenized_data"])
        input_ids = self.fuse_traj_tokens(tokenized_data.pop("input_ids"), {
            "ego_history_xyz": history_xyz, "ego_history_rot": history_rot,
        })
        device = input_ids.device
        input_len = input_ids.size(1)
        input_mask = tokenized_data.get("attention_mask", torch.ones_like(input_ids)).bool()
        eos_id = self.tokenizer.convert_tokens_to_ids(to_special_token("traj_future_start"))
        generate_coc = use_coc_for_routing or use_coc_for_decoding

        if not use_coc_for_routing and routing_checkpoint != "image-only":
            raise ValueError("Image-only routing requires an image-only router checkpoint")

        if generate_coc:
            gen_cfg = copy.deepcopy(self.vlm.generation_config)
            gen_cfg.top_p = top_p
            gen_cfg.temperature = temperature
            gen_cfg.do_sample = True
            gen_cfg.num_return_sequences = 1  # All trajectory candidates share one CoC and route.
            gen_cfg.max_new_tokens = kwargs.get("max_generation_length", self.config.tokens_per_future_traj)
            gen_cfg.output_hidden_states = True
            gen_cfg.return_dict_in_generate = True
            gen_cfg.top_k = top_k
            gen_cfg.pad_token_id = self.tokenizer.pad_token_id
            output = self.vlm.generate(
                input_ids=input_ids, generation_config=gen_cfg,
                stopping_criteria=StoppingCriteriaList([StopAfterEOS(eos_token_id=eos_id)]),
                logits_processor=LogitsProcessorList([ExpertLogitsProcessor(
                    traj_token_offset=self.config.traj_token_start_idx,
                    traj_vocab_size=self.config.traj_vocab_size,
                )]),
                **tokenized_data,
            )
            sequence_ids = replace_padding_after_eos(
                token_ids=output.sequences, eos_token_id=eos_id, pad_token_id=self.tokenizer.pad_token_id,
            )
            prefill_hidden = output.hidden_states[0][-1]
            if use_coc_for_routing:
                # The first hidden-state chunk spans the prompt. Later chunks
                # encode generated tokens, up to but excluding the final token.
                combined = torch.cat([step[-1] for step in output.hidden_states], dim=1)
                cot_hidden = self._extract_hidden_ranges(
                    combined, sequence_ids, self.special_token_ids["cot_start"],
                    self.special_token_ids["cot_end"],
                )
        else:
            output = self.vlm(
                input_ids=input_ids, use_cache=True, output_hidden_states=True, **tokenized_data,
            )
            sequence_ids = input_ids
            prefill_hidden = output.hidden_states[-1]

        image_hidden = self._pool_image_hidden(prefill_hidden, input_ids)
        if not use_coc_for_routing:
            cot_hidden = torch.zeros_like(image_hidden)
        _, expert_idx = self.router(cot_hidden, image_hidden)

        context = output.past_key_values
        if not use_coc_for_decoding:
            context.crop(input_len)
        context_len = context.get_seq_length()
        if use_coc_for_decoding:
            eos_is_present = sequence_ids == eos_id
            ends = eos_is_present.int().argmax(dim=1) + 1
            offsets = torch.where(eos_is_present.any(dim=1), ends, context_len).clamp(max=context_len)
        else:
            offsets = torch.full((batch_size,), context_len, device=device, dtype=torch.long)

        rope_deltas = self.vlm.model.rope_deltas
        position_offset = offsets if rope_deltas is None else offsets + rope_deltas.reshape(-1)
        action_dims = self.action_space.get_action_space_dims()
        num_tokens = action_dims[0]
        positions = torch.arange(num_tokens, device=device)
        positions = positions[None, None, :] + position_offset[None, :, None]
        positions = positions.expand(3, -1, -1)
        context_mask = torch.arange(context_len, device=device)[None, :] < offsets[:, None]
        context_mask[:, :input_len] &= input_mask

        selected_batches = {}
        for eid in range(self.config.num_experts):
            examples = (expert_idx == eid).nonzero(as_tuple=True)[0]
            if len(examples) == 0:
                continue
            trajectory_rows = (examples[:, None] * num_samples + torch.arange(num_samples, device=device)).flatten()
            repeated_examples = examples.repeat_interleave(num_samples)
            cache = DynamicCache()
            for layer_idx, layer in enumerate(context.layers[:len(self.experts[eid].layers)]):
                cache.update(layer.keys[repeated_examples], layer.values[repeated_examples], layer_idx)
            mask = torch.zeros((len(trajectory_rows), 1, num_tokens, context_len + num_tokens), device=device)
            mask[..., :context_len].masked_fill_(
                ~context_mask[repeated_examples, None, None, :], torch.finfo(mask.dtype).min,
            )
            selected_batches[eid] = trajectory_rows, cache, positions[:, repeated_examples], mask
        del context, output
        forward_kwargs = {"is_causal": False} if self.config.expert_non_causal_attention else {}

        def step_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            prediction = torch.empty_like(x)
            for eid, (rows, cache, position_ids, mask) in selected_batches.items():
                embeds = self.action_in_projs[eid](x[rows], t[rows])
                if embeds.ndim == 2:
                    embeds = embeds.reshape(len(rows), num_tokens, -1)
                out = self.experts[eid](
                    inputs_embeds=embeds, position_ids=position_ids, past_key_values=cache,
                    attention_mask=mask, use_cache=True, **forward_kwargs,
                )
                cache.crop(context_len)
                prediction[rows] = self.action_out_projs[eid](
                    out.last_hidden_state[:, -num_tokens:]
                ).reshape(-1, *action_dims).to(prediction.dtype)
            return prediction

        sampled_action = self.diffusion.sample(
            batch_size=batch_size * num_samples, step_fn=step_fn, device=device,
            **(diffusion_kwargs or {}),
        )
        pred_xyz, pred_rot = self.action_space.action_to_traj(
            sampled_action, history_xyz[:, -1].repeat_interleave(num_samples, dim=0),
            history_rot[:, -1].repeat_interleave(num_samples, dim=0),
        )
        shape = (batch_size, num_traj_sets, num_traj_samples)
        pred_xyz = pred_xyz.reshape(*shape, *pred_xyz.shape[1:])
        pred_rot = pred_rot.reshape(*shape, *pred_rot.shape[1:])

        if kwargs.get("return_extra", False):
            text = extract_text_tokens(self.tokenizer, sequence_ids) if generate_coc else {"cot": [""] * batch_size}
            extra = {name: np.repeat(values, num_samples).reshape(shape) for name, values in text.items()}
            extra["expert_idx"] = expert_idx.repeat_interleave(num_samples).cpu().numpy()
            return pred_xyz, pred_rot, extra
        return pred_xyz, pred_rot

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        traj_data: dict[str, Any],
        gt_actions: torch.Tensor,
        **vlm_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Training forward pass.

        Args:
            input_ids: [B, L] tokenized input.
            attention_mask: [B, L].
            traj_data: dict with ego_history_xyz/rot.
            gt_actions: [B, *action_dims] ground-truth actions from flow matching.
            **vlm_kwargs: extra inputs for VLM (pixel_values, etc.).

        Returns:
            dict with 'loss', 'fm_loss', 'balance_loss', 'expert_idx'.
        """
        input_ids = self.fuse_traj_tokens(input_ids, traj_data)
        B = input_ids.shape[0]
        device = input_ids.device

        # VLM forward (frozen) to get hidden states + KV cache
        with torch.no_grad():
            vlm_out = self.vlm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=True,
                **vlm_kwargs,
            )
        last_hidden = vlm_out.hidden_states[-1]  # [B, L, D]
        full_kv_cache = vlm_out.past_key_values

        # Extract CoT and image hidden states
        cot_start_id = self.special_token_ids.get("cot_start")
        cot_end_id = self.special_token_ids.get("cot_end")
        cot_hidden = self._extract_hidden_ranges(last_hidden, input_ids, cot_start_id, cot_end_id)
        img_hidden = self._pool_image_hidden(last_hidden, input_ids)

        # Router
        gate_logits, expert_idx = self.router(cot_hidden, img_hidden)

        # Flow matching loss per expert
        t = torch.rand(B, 1, 1, device=device)
        noise = torch.randn_like(gt_actions)
        x_t = (1 - t) * noise + t * gt_actions
        v_target = gt_actions - noise

        # Predict velocity field using selected experts
        v_pred = torch.zeros_like(gt_actions)
        for eid in range(self.config.num_experts):
            mask = expert_idx == eid
            if not mask.any():
                continue
            idx = mask.nonzero(as_tuple=True)[0]

            # Slice KV cache for this expert's samples
            kv_cache_sliced = DynamicCache(
                ddp_cache_data=[(k[idx], v[idx]) for k, v in full_kv_cache]
            )

            n_diff = self.action_space.get_action_space_dims()[0]
            embeds = self.action_in_projs[eid](x_t[idx], t[idx].squeeze(-1))
            if embeds.dim() == 2:
                embeds = embeds.view(idx.shape[0], n_diff, -1)

            expert_out = self.experts[eid](
                inputs_embeds=embeds,
                past_key_values=kv_cache_sliced,
                use_cache=False,
            )
            h = expert_out.last_hidden_state[:, -n_diff:]
            v_pred[idx] = self.action_out_projs[eid](h).view(-1, *self.action_space.get_action_space_dims())

        fm_loss = torch.nn.functional.mse_loss(v_pred, v_target)
        bal_loss = load_balancing_loss(gate_logits, expert_idx, self.config.num_experts)
        loss = fm_loss + self.config.balance_loss_weight * bal_loss

        return {
            "loss": loss,
            "fm_loss": fm_loss.detach(),
            "balance_loss": bal_loss.detach(),
            "expert_idx": expert_idx.detach(),
        }


AutoConfig.register("alpamayo_r1_moe", AlpamayoR1MoEConfig)
AutoModel.register(AlpamayoR1MoEConfig, AlpamayoR1MoE)
