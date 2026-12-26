"""Historical MMStar greedy generation for VQ-UFC's four long-output points."""

from contextlib import contextmanager
from unittest.mock import patch


def use_lookup(quality, sample):
    # The archived T01 run fell back to serial greedy for five 150-image
    # ranges after parity checks. These are MMStar row offsets, not labels.
    if quality == "T01_N48":
        return 300 <= sample < 750 or 1200 <= sample < 1500
    return quality in ("S04_N192", "S05_N240", "T02_N72")


@contextmanager
def historical_generation(cfg):
    """Scope generated-suffix proposals to one independent evaluation process."""
    quality = str(cfg.args.quality)
    if "qwen_backbone" not in cfg.model or not use_lookup(quality, 300):
        yield
        return

    import torch
    from transformers import Qwen3VLForConditionalGeneration
    from transformers.generation import utils
    from transformers.generation.candidate_generator import PromptLookupCandidateGenerator

    class SuffixLookup(PromptLookupCandidateGenerator):
        def get_candidates(self, input_ids, **kwargs):
            if not hasattr(self, "prompt_length"):
                self.prompt_length = input_ids.shape[-1]
                self.max_length -= self.prompt_length
            tail = input_ids[:, self.prompt_length:]
            if tail.shape[-1] < 8 or tail.shape[-1] >= self.max_length - 1:
                return input_ids, None
            candidates, logits = super().get_candidates(tail, **kwargs)
            candidates = candidates[:, :self.max_length - 1]
            prefix = input_ids[:, :self.prompt_length]
            return torch.cat((prefix, candidates), dim=1), logits

    original = Qwen3VLForConditionalGeneration.generate
    indices = iter(cfg.dataloader.get("sampler", range(1500)))

    def generate(model, *args, **kwargs):
        index = next(indices)
        if not use_lookup(quality, index):
            return original(model, *args, **kwargs)
        if kwargs.get("do_sample") or kwargs.get("max_new_tokens") != 512:
            raise ValueError("Expected MMStar greedy generation with a 512-token limit")
        output = original(model, *args, prompt_lookup_num_tokens=16, max_matching_ngram_size=4, **kwargs)
        if output.shape[-1] - kwargs["input_ids"].shape[-1] > 512:
            raise ValueError("Generation exceeded the CTC limit")
        period = 150 if quality == "T01_N48" else 750
        if index % period == 0 or (index % period + 1) % 128 == 0:
            reference = original(model, *args, **kwargs)
            if not torch.equal(output, reference):
                raise RuntimeError(f"Greedy parity failed for {quality} at MMStar row {index}")
            print(f"Greedy parity passed at MMStar row {index}", flush=True)
        return output

    with patch.object(utils, "PromptLookupCandidateGenerator", SuffixLookup), patch.object(
        Qwen3VLForConditionalGeneration, "generate", generate
    ):
        yield
