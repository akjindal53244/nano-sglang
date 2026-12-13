"""Inkling-2-Mini, one unpadded request at a time.

Transformers unpacks the mixed-precision checkpoint and supplies the image tower,
attention, convolutions and learned residuals. Follow forward() for the repeated
layers and InklingMoE for the computation inside each feed-forward block.
"""

from copy import deepcopy

import torch
from nanosgl.core import SamplingParams
from nanosgl.inkling_moe import InklingMoE
from transformers import AutoProcessor, DynamicCache, Inkling2LoopForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance


def sample_token(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Sample one row [1, vocabulary] with PyTorch's seeded random stream."""
    if params.is_greedy:
        return logits.argmax(dim=-1)
    scores = logits.float() / max(params.temperature, 1e-6)
    if 0 < params.top_k < scores.shape[-1]:
        # Include every tie at the kth score.
        cutoff = scores.topk(params.top_k).values[:, -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if params.top_p < 1:
        # Start at the least likely word and discard at most 1-p probability.
        # Scatter the sorted mask back into vocabulary order before drawing.
        sorted_scores, token_ids = scores.sort(dim=-1)
        discard = sorted_scores.softmax(-1).cumsum(-1) <= 1 - params.top_p
        discard[:, -1] = False
        scores = scores.masked_fill(discard.scatter(1, token_ids, discard), -torch.inf)
    return torch.multinomial(scores.softmax(-1), num_samples=1).squeeze(1)


class Inkling:
    """Own one set of weights. Each generation gets a fresh cache."""

    @classmethod
    def from_pretrained(cls, model_path: str):
        processor = AutoProcessor.from_pretrained(model_path)
        checkpoint = Inkling2LoopForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda"
        )
        return cls(checkpoint, processor)

    def __init__(self, checkpoint, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model = checkpoint.model
        self.lm_head = checkpoint.lm_head
        self.logit_softcap = checkpoint.logit_softcap
        self.config = self.model.config.text_config
        for layer in self.model.language_model.layers:
            layer.mlp = InklingMoE(self.config, layer.mlp)

    def encode(self, messages: list[dict], *, reasoning_effort=None):
        """Use Inkling's own chat template and image placeholder expansion."""
        for message in messages:
            content = message["content"]
            if isinstance(content, list) and any(part["type"] == "video" for part in content):
                raise ValueError("Inkling-2-Mini supports text and images only")
        return self.processor.apply_chat_template(
            messages,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

    def new_cache(self) -> DynamicCache:
        """The 24 sets of weights make 48 visits. Each owns KV and four conv histories."""
        config = self.config
        cache = DynamicCache(config=config)
        middle = cache.layers[config.loop_layer_index_start : config.loop_layer_index_end]
        # Copy each empty layer separately. Repeating references would let a
        # later pass read tokens written by an earlier pass of the same layer.
        for _ in range(1, config.loop_num_passes):
            cache.layers.extend(deepcopy(middle))
        return cache

    def forward(self, input_ids, cache, *, pixel_values=None, image_grid_thw=None):
        """Return [1, unpadded_vocab_size] logits after a prompt or one decode token."""
        decoder = self.model.language_model
        config = self.config
        hidden = decoder.embed_tokens(input_ids)
        if pixel_values is not None:
            images = self.model.get_image_features(pixel_values, image_grid_thw)
            # Concatenate images in chat order, flattening their patch grids to
            # [total_patches, hidden_size]. Each image placeholder in [1, T]
            # consumes exactly one of those rows in the [1, T, hidden_size] stream.
            features = torch.cat(images.pooler_output).to(hidden)
            mask = self.model.get_placeholder_mask(
                input_ids, hidden, features, self.model.config.image_token_id
            )
            hidden = hidden.masked_scatter(mask, features)

        # Compute both masks before any layer advances its cache. Relative distances
        # are [queries, keys], with different key offsets once the window fills.
        positions = (
            torch.arange(hidden.shape[1], device=hidden.device)[None] + cache.get_seq_length()
        )
        masks = {
            "full_attention": create_causal_mask(config, hidden, None, cache, positions),
            "sliding_attention": create_sliding_window_causal_mask(
                config, hidden, None, cache, positions
            ),
        }
        distances = {
            "full_attention": get_relative_distance(hidden, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(hidden, cache, is_sliding=True),
        }

        start, end = config.loop_layer_index_start, config.loop_layer_index_end
        # Completed residual blocks have shape [1, tokens, blocks, hidden_size].
        blocks = hidden.new_empty(1, hidden.shape[1], 0, config.hidden_size)

        def run_layers(first, stop, hidden, blocks, *, previous=None, cache_offset=0):
            for index in range(first, stop):
                layer = decoder.layers[index]
                layer_input = hidden
                loop_inputs = {}
                if previous is not None:
                    # Four messages per token feed the query, key, value and MoE inputs.
                    loop_inputs = {
                        "messages": decoder.message_input(*previous, index - start),
                        "cache_offset": cache_offset,
                    }
                hidden = layer(
                    hidden,
                    blocks,
                    attention_mask=masks[layer.attention_type],
                    relative_distance=distances[layer.attention_type],
                    position_ids=positions,
                    cache=cache,
                    **loop_inputs,
                )
                if layer.is_block_boundary:
                    blocks = torch.cat((blocks, layer_input.unsqueeze(2)), dim=2)
            return hidden, blocks

        # 0..5 once, 6..17 three times, then 18..23 once. The repeated section
        # restarts from the same input each time. Only the learned messages cross passes.
        prefix, prefix_blocks = run_layers(0, start, hidden, blocks)
        hidden, blocks = run_layers(start, end, prefix, prefix_blocks)
        for repeat in range(config.loop_num_passes - 1):
            # Skip the prefix blocks and the saved copy of the input to layer 6.
            previous_blocks = blocks[:, :, prefix_blocks.shape[2] + 1 :]
            first_cache = config.num_hidden_layers + repeat * (end - start)
            hidden, blocks = run_layers(
                start,
                end,
                prefix,
                prefix_blocks,
                previous=(previous_blocks, hidden),
                cache_offset=first_cache - start,
            )
        hidden, blocks = run_layers(end, config.num_hidden_layers, hidden, blocks)
        hidden = decoder.final_input(blocks, hidden)[0]
        # One row [1, 1, hidden_size] suffices to predict the next token. Apply
        # the learned vocabulary projection before bounding each logit in FP32.
        last_token = decoder.norm(hidden).to(self.lm_head.weight.dtype)[:, -1:]
        return self.logit_softcap(self.lm_head(last_token).float())[:, 0]

    @torch.inference_mode()
    def generate(self, prompt, params: SamplingParams) -> list[int]:
        """Prefill once with any images, then feed back one sampled token per step."""
        device = self.lm_head.weight.device
        if isinstance(prompt, list):
            if not prompt or any(
                type(token) is not int or not 0 <= token < self.config.unpadded_vocab_size
                for token in prompt
            ):
                raise ValueError("Expected a nonempty prompt of valid Inkling token IDs")
            prompt = {"input_ids": torch.tensor([prompt], dtype=torch.long)}
        input_ids = prompt["input_ids"].to(device)
        if input_ids.shape[1] + params.max_tokens > self.config.max_position_embeddings:
            raise ValueError("Prompt and generation exceed the Inkling context length")
        images = {}
        if "pixel_values" in prompt:
            images = {
                "pixel_values": prompt["pixel_values"].to(device),
                "image_grid_thw": prompt["image_grid_thw"],
            }
        cache = self.new_cache()
        generated = []
        for _ in range(params.max_tokens):
            logits = self.forward(input_ids, cache, **images)
            images = {}
            input_ids = sample_token(logits, params).view(1, 1)
            token = input_ids.item()
            if token == self.config.eos_token_id and not params.ignore_eos:
                break
            generated.append(token)
        return generated
