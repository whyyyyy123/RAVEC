"""Frozen dense generator with charged prefix replay and a separate outcome selector."""

import torch

from .answers import format_answer
from .costs import DenseOperations


class Backend:
    def __init__(self, config):
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.config = config
        self.device = config["device"]
        self.tokenizer = AutoTokenizer.from_pretrained(config["generator"])
        self.generator = (
            AutoModelForCausalLM.from_pretrained(config["generator"], dtype=torch.bfloat16)
            .to(self.device)
            .eval()
        )
        self.selector_tokenizer = AutoTokenizer.from_pretrained(config["selector"])
        self.selector = (
            AutoModelForSequenceClassification.from_pretrained(
                config["selector"], dtype=torch.bfloat16
            )
            .to(self.device)
            .eval()
        )
        self.generator.requires_grad_(False)
        self.selector.requires_grad_(False)
        self.ops = DenseOperations(self.generator.config)
        self.selector_ops = DenseOperations(self.selector.config)
        self.width = self.generator.config.hidden_size
        # Monetary price uses thousands of generator-equivalent token ops.
        self.unit = 1000 * self.ops.forward(1, 2048)

    def prompt(self, question):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True
        )

    @torch.inference_mode()
    def complete(self, prompt_ids, retained, cap, domain, seed):
        """Sample exact-token continuation; forced answer cue counts in cap."""
        torch.manual_seed(seed)
        ids = prompt_ids + retained
        suffix = []
        past = None
        current = torch.tensor([ids], device=self.device)
        total = 0.0
        hidden_parts = []
        eos = self.generator.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        for step in range(cap):
            old_length = 0 if past is None else past.get_seq_length()
            output = self.generator.base_model(
                input_ids=current, past_key_values=past, use_cache=True
            )
            hidden_parts.append(output.last_hidden_state[0].float().cpu())
            total += (
                self.ops.forward(current.shape[1], old_length, lm_head=False)
                + 2 * self.ops.d * self.ops.vocab
            )
            past = output.past_key_values
            logits = (
                self.generator.lm_head(output.last_hidden_state[:, -1])[0].float()
                / self.config["temperature"]
            )
            ordered, indices = logits.sort(descending=True)
            prob = ordered.softmax(-1)
            remove = prob.cumsum(-1) - prob > self.config["top_p"]
            ordered[remove] = -torch.inf
            token = int(indices[torch.multinomial(ordered.softmax(-1), 1)])
            suffix.append(token)
            if token in eos:
                current = torch.tensor([[token]], device=self.device)
                break
            # Insert a cue once at the start of the common final-answer allowance.
            if len(suffix) == cap - 128 and domain != "code":
                text = self.tokenizer.decode(retained + suffix, skip_special_tokens=False)
                terminator = self.config.get("thinking_terminator", "")
                cue = terminator if terminator and terminator.strip() not in text else ""
                if not terminator:
                    cue = "\nFinal answer: "
                forced = self.tokenizer.encode(cue, add_special_tokens=False)
                forced = forced[: cap - len(suffix)]
                suffix.extend(forced)
                # The sampled token and cue have not yet entered the KV cache.
                current = torch.tensor([[token] + forced], device=self.device)
            else:
                current = torch.tensor([[token]], device=self.device)
            if len(suffix) >= cap:
                break
        # Only the final emitted token(s) lack a hidden state; process them once.
        # All earlier states came from already charged generation operations.
        old_length = past.get_seq_length()
        endpoint = self.generator.base_model(
            input_ids=current, past_key_values=past, use_cache=True
        )
        hidden_parts.append(endpoint.last_hidden_state[0].float().cpu())
        feature_cost = self.ops.forward(current.shape[1], old_length, lm_head=False) / self.unit
        return (
            retained + suffix,
            len(suffix),
            total / self.unit,
            torch.cat(hidden_parts),
            feature_cost,
        )

    @torch.inference_mode()
    def score(self, question, text):
        encoded = self.selector_tokenizer(question + "\n\n" + text, return_tensors="pt")
        n = encoded["input_ids"].shape[1]
        if n > self.config["selector_max_tokens"]:
            raise ValueError("Selector context limit exceeded: do not silently truncate candidates")
        logits = self.selector(**encoded.to(self.device)).logits.float().reshape(())
        score = (logits / self.config["selector_temperature"]).sigmoid().item()
        operations = self.selector_ops.forward(n, lm_head=False) + 2 * self.selector_ops.d * n
        return score, operations / self.unit

    def bound(self, prompt_ids, offset, cap, source_length):
        n = len(prompt_ids) + offset
        # The prefix and every emitted token enter the decoder once, including
        # the final endpoint. Forced cue tokens need no vocabulary projection.
        generator = self.ops.forward(n + cap, lm_head=False) + cap * 2 * self.ops.d * self.ops.vocab
        # A fixed maximum selector length is conservative and independent of labels.
        selector = self.selector_ops.forward(self.config["selector_max_tokens"], lm_head=False)
        return (
            generator + selector + 2 * self.selector_ops.d * self.config["selector_max_tokens"]
        ) / self.unit

    def candidate(self, question, prompt_ids, retained, cap, domain, seed):
        tokens, decoded, generation, hidden, feature = self.complete(
            prompt_ids, retained, cap, domain, seed
        )
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        # Keep the reasoning delimiter when parsing even when it is a special token.
        raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
        end = self.config["thinking_terminator"].strip()
        if end:
            final = raw.rpartition(end)[2] if end in raw else ""
            for special in self.tokenizer.all_special_tokens:
                final = final.replace(special, "")
        else:
            final = text
        answer = format_answer(final, domain)
        score, selector = self.score(question, text) if answer is not None else (-1.0, 0.0)
        return {
            "tokens": tokens,
            "text": text,
            "answer": answer,
            "score": score,
            "hidden": hidden,
            "decoded": decoded,
            "cost": generation + feature + selector,
            "cost_parts": {
                "generation_and_replay": generation,
                "features": feature,
                "selector": selector,
            },
        }
