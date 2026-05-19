"""SpaceVLM: 1-D CNN encoder + projection bridge + GPT-2 decoder."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel


class SpaceVLM(nn.Module):
    def __init__(self, llm_name: str = "distilgpt2", seq_len: int = 256, vision_out_dim: int = 512):
        super().__init__()

        # After three stride-2 convs with same-padding: T -> T/8.
        feature_len = seq_len // 8

        self.vision_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.Flatten(),
            nn.Linear(128 * feature_len, vision_out_dim),
            nn.GELU(),
        )

        self.llm = GPT2LMHeadModel.from_pretrained(llm_name)
        embed_dim = self.llm.config.n_embd
        self.projection = nn.Linear(vision_out_dim, embed_dim)

    def forward(self, light_curve, input_ids, attention_mask, pad_token_id: int):
        device = light_curve.device
        features = self.vision_encoder(light_curve)
        visual_embeds = self.projection(features).unsqueeze(1)
        text_embeds = self.llm.transformer.wte(input_ids)

        inputs_embeds = torch.cat([visual_embeds, text_embeds], dim=1)
        extended_mask = torch.cat(
            [torch.ones(attention_mask.shape[0], 1, device=device), attention_mask], dim=1
        )
        labels = torch.cat(
            [torch.full((input_ids.shape[0], 1), -100, device=device), input_ids], dim=1
        )
        labels[labels == pad_token_id] = -100

        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=extended_mask, labels=labels)
        return outputs.loss

    @torch.no_grad()
    def generate_explanation(self, light_curve, tokenizer, max_tokens: int = 30) -> str:
        self.eval()
        features = self.vision_encoder(light_curve)
        visual_embeds = self.projection(features).unsqueeze(1)
        outputs = self.llm.generate(
            inputs_embeds=visual_embeds,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.eos_token_id,
            temperature=0.7,
            do_sample=True,
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
