import math
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


# Default image normalization values expected by pretrained ResNet-50 (ImageNet)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_image_transform(image_size: int = 224) -> transforms.Compose:
    """Standard deterministic preprocessing transform for validation, test, and inference."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_no_repeat_ngram_banned_ids(generated_ids: list[int], n: int = 3) -> set[int]:
    """Return next-token IDs that would create a repeated n-gram (default: 3-word phrase)."""
    if n <= 0 or len(generated_ids) < n - 1:
        return set()
    if n == 1:
        return set(generated_ids)

    prefix = tuple(generated_ids[-(n - 1):])
    banned: set[int] = set()
    limit = len(generated_ids) - (n - 1)
    for i in range(limit):
        if tuple(generated_ids[i : i + n - 1]) == prefix:
            banned.add(generated_ids[i + n - 1])
    return banned


class ResNetEncoder(nn.Module):
    """Pretrained ResNet-50 that outputs spatial image feature tokens.

    For an input image of shape (B, 3, 224, 224), ResNet-50 before global
    average pooling produces a (B, 2048, 7, 7) feature map. We flatten the
    7x7 grid into 49 spatial tokens, project them to `d_model`, and add
    learnable 2D grid positional embeddings.

    By default, the entire ResNet-50 backbone is frozen and stays in eval mode.
    For optional Stage 2 fine-tuning, call `unfreeze_layer4()` to train only
    the convolutional weights in `layer4` (`backbone[7]`) while keeping earlier
    layers frozen and keeping ALL BatchNorm2d layers frozen in eval mode.
    """

    def __init__(self, d_model: int = 256, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Keep everything except avgpool and fc so we retain the 7x7 spatial grid:
        # indices 0..6 = conv1..layer3, index 7 = layer4
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.layer4_unfrozen = False

        # Start fully frozen with BatchNorm layers in eval mode
        self.freeze_backbone()

        self.proj = nn.Linear(2048, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 49, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def _set_backbone_bn_eval(self):
        """Force every BatchNorm2d layer in the backbone into eval mode."""
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def freeze_backbone(self):
        """Freeze all ResNet-50 parameters and put the backbone in eval mode."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.layer4_unfrozen = False
        self.backbone.eval()

    def unfreeze_layer4(self):
        """Unfreeze only non-BatchNorm weights in ResNet-50's final block (`layer4`).

        Early blocks (`conv1`..`layer3`) remain frozen, and ALL BatchNorm2d layers
        (including those inside `layer4`) stay in eval mode with frozen weight/bias.
        """
        self.freeze_backbone()
        self.layer4_unfrozen = True

        layer4 = self.backbone[7]
        for module in layer4.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for param in module.parameters(recurse=False):
                    param.requires_grad = False
            else:
                for param in module.parameters(recurse=False):
                    param.requires_grad = True

        if self.training:
            layer4.train()
        self._set_backbone_bn_eval()

    def train(self, mode: bool = True):
        """Override train() so frozen blocks and ALL BatchNorm2d layers stay in eval mode."""
        super().train(mode)
        if not self.layer4_unfrozen:
            self.backbone.eval()
        else:
            for block in self.backbone[:7]:
                block.eval()
            self._set_backbone_bn_eval()
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Run the ResNet-50 backbone and return flattened spatial features (B, 49, 2048)."""
        if not self.layer4_unfrozen:
            with torch.no_grad():
                features = self.backbone(images)  # (B, 2048, 7, 7)
        else:
            with torch.no_grad():
                early = self.backbone[:7](images)
            features = self.backbone[7](early)    # (B, 2048, 7, 7) with grads for layer4
        return features.flatten(2).transpose(1, 2)  # (B, 49, 2048)

    def project_features(self, features: torch.Tensor) -> torch.Tensor:
        """Apply trainable projection, LayerNorm, positional embeddings, and dropout.

        Accepts either (B, 2048, 7, 7) or pre-flattened (B, 49, 2048) spatial features.
        """
        if features.dim() == 4:
            tokens = features.flatten(2).transpose(1, 2)
        else:
            tokens = features

        tokens = self.proj(tokens)            # (B, 49, d_model)
        tokens = self.norm(tokens)

        if tokens.size(1) == self.pos_embed.size(1):
            tokens = tokens + self.pos_embed

        return self.dropout(tokens)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(images)
        return self.project_features(features)


class CaptionDecoder(nn.Module):
    """Small Transformer decoder that predicts the next word token step by step."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
        max_len: int = 50,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pad_idx = pad_idx

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Boolean mask that stops position t from attending to future tokens > t."""
        return torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(self, tgt_tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        b, t = tgt_tokens.shape
        if t > self.max_len:
            raise ValueError(f"Sequence length {t} exceeds max_len {self.max_len}")

        positions = torch.arange(t, device=tgt_tokens.device).unsqueeze(0)  # (1, T)
        x = self.token_embed(tgt_tokens) * math.sqrt(self.d_model) + self.pos_embed(positions)
        x = self.dropout(x)

        tgt_mask = self._causal_mask(t, tgt_tokens.device)
        tgt_key_padding_mask = tgt_tokens.eq(self.pad_idx)

        out = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.fc_out(self.norm(out))  # (B, T, vocab_size)


class ImageCaptioner(nn.Module):
    """Full image captioning model: ResNet-50 encoder + Transformer decoder."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
        max_len: int = 50,
        pad_idx: int = 0,
        pretrained: bool = True,
    ):
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "max_len": max_len,
            "pad_idx": pad_idx,
        }
        self.encoder = ResNetEncoder(d_model=d_model, dropout=dropout, pretrained=pretrained)
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            pad_idx=pad_idx,
        )

    def forward(self, images: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        memory = self.encoder(images)
        return self.decoder(tgt_tokens, memory)

    def forward_from_features(self, features: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        """Run projection + positional embeddings + decoder from cached spatial features."""
        memory = self.encoder.project_features(features)
        return self.decoder(tgt_tokens, memory)

    def _mask_banned_logits(
        self,
        logits: torch.Tensor,
        banned_ids: set[int] | None,
        pad_idx: int | None = None,
        sos_idx: int | None = None,
    ) -> torch.Tensor:
        """Prevent banned/special tokens from being generated."""
        masked = logits
        if pad_idx is not None and 0 <= pad_idx < masked.size(-1):
            masked = masked.clone()
            masked[pad_idx] = float("-inf")
        if sos_idx is not None and 0 <= sos_idx < masked.size(-1):
            if masked is logits:
                masked = masked.clone()
            masked[sos_idx] = float("-inf")
        if banned_ids:
            if masked is logits:
                masked = masked.clone()
            for tok_id in banned_ids:
                if 0 <= tok_id < masked.size(-1):
                    masked[tok_id] = float("-inf")
        return masked

    @torch.no_grad()
    def _beam_search_top_k(
        self,
        memory: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int = 25,
        beam_size: int = 3,
        num_return: int = 1,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
        prefix_ids: list[int] | None = None,
        banned_ids: set[int] | None = None,
        pad_idx: int | None = None,
    ) -> list[list[int]]:
        """Run beam search with trigram repetition blocking and return up to `num_return` sequences."""
        device = memory.device
        prefix = list(prefix_ids or [])
        max_allowed = self.decoder.max_len - 1
        start_tokens = [sos_idx] + prefix[:max_allowed]
        remaining_steps = max(0, min(max_len, max_allowed - len(prefix)))
        effective_pad = self.decoder.pad_idx if pad_idx is None else pad_idx

        def norm_score(tokens: list[int], score: float) -> float:
            length = (len(tokens) - 1) or 1
            return score / (length ** length_penalty)

        # Active beams store (token_list, cumulative_log_prob)
        active = [(start_tokens, 0.0)]
        finished: list[tuple[list[int], float]] = []

        for _ in range(remaining_steps):
            if not active:
                break

            candidates: list[tuple[list[int], float, bool]] = []
            for tokens, score in active:
                tgt = torch.tensor([tokens], dtype=torch.long, device=device)
                logits = self.decoder(tgt, memory)[0, -1]

                step_banned = set(banned_ids or ())
                if no_repeat_ngram_size and no_repeat_ngram_size > 1:
                    step_banned.update(
                        get_no_repeat_ngram_banned_ids(tokens[1:], n=no_repeat_ngram_size)
                    )

                logits = self._mask_banned_logits(
                    logits,
                    banned_ids=step_banned,
                    pad_idx=effective_pad,
                    sos_idx=sos_idx,
                )
                log_probs = torch.log_softmax(logits, dim=-1)

                top_k = min(beam_size * 2, int(torch.isfinite(log_probs).sum().item()))
                if top_k <= 0:
                    finished.append((tokens, score))
                    continue

                top_log_probs, top_ids = torch.topk(log_probs, top_k)
                for lp, tok_id in zip(top_log_probs.tolist(), top_ids.tolist()):
                    new_tokens = tokens + [tok_id]
                    new_score = score + lp
                    candidates.append((new_tokens, new_score, tok_id == eos_idx))

            if not candidates:
                break

            candidates.sort(key=lambda item: norm_score(item[0], item[1]), reverse=True)

            next_active: list[tuple[list[int], float]] = []
            for new_tokens, new_score, is_eos in candidates:
                if is_eos:
                    finished.append((new_tokens, new_score))
                elif len(next_active) < beam_size:
                    next_active.append((new_tokens, new_score))
                if len(next_active) >= beam_size and len(finished) >= max(beam_size, num_return) * 2:
                    break

            active = next_active
            if len(finished) >= max(beam_size, num_return) * 2 and not active:
                break

        # Combine finished beams with any still-active beams if fewer than num_return finished
        pool = list(finished) + list(active)
        pool.sort(key=lambda item: norm_score(item[0], item[1]), reverse=True)

        unique_results: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for tokens, _ in pool:
            stripped: list[int] = []
            for tok in tokens[1:]:
                if tok == eos_idx:
                    break
                stripped.append(tok)
            key = tuple(stripped)
            if stripped and key not in seen:
                seen.add(key)
                unique_results.append(stripped)
                if len(unique_results) >= num_return:
                    break

        return unique_results

    @torch.no_grad()
    def _beam_search(
        self,
        memory: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int = 25,
        beam_size: int = 3,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
        prefix_ids: list[int] | None = None,
        banned_ids: set[int] | None = None,
        pad_idx: int | None = None,
    ) -> list[int]:
        """Return the single best beam search caption with trigram repetition blocking."""
        results = self._beam_search_top_k(
            memory,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_len=max_len,
            beam_size=beam_size,
            num_return=1,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            prefix_ids=prefix_ids,
            banned_ids=banned_ids,
            pad_idx=pad_idx,
        )
        return results[0] if results else []

    @torch.no_grad()
    def generate_beam(
        self,
        image: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int = 25,
        beam_size: int = 3,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
        prefix_ids: list[int] | None = None,
        banned_ids: set[int] | None = None,
    ) -> list[int]:
        """Generate a caption token-ID sequence for one raw image tensor using beam search."""
        self.eval()
        device = next(self.parameters()).device

        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)

        memory = self.encoder(image)  # (1, 49, d_model)
        return self._beam_search(
            memory,
            sos_idx,
            eos_idx,
            max_len=max_len,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            prefix_ids=prefix_ids,
            banned_ids=banned_ids,
        )

    @torch.no_grad()
    def generate_candidates(
        self,
        image: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        num_captions: int = 4,
        beam_size: int = 3,
        alt_beam_size: int = 12,
        max_len: int = 25,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
        prefix_ids: list[int] | None = None,
        banned_ids: set[int] | None = None,
        exclude_alt_tuples: set[tuple[int, ...]] | None = None,
    ) -> list[dict]:
        """Encode an image ONCE and return pure beam search captions (no random sampling).

        Item #1 is always the exact `beam_size=3` caption labelled `method="best_guess"`.
        Remaining items are the highest-scoring distinct beams from a wider beam search
        with `no_repeat_ngram_size=3` repetition blocking, labelled `method="beam_alt"`.
        """
        self.eval()
        device = next(self.parameters()).device

        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)

        memory = self.encoder(image)
        results: list[dict] = []

        # 1) Best guess: exact beam_size=3 result
        best_tokens = self._beam_search(
            memory,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_len=max_len,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            prefix_ids=prefix_ids,
            banned_ids=banned_ids,
        )
        seen_all: set[tuple[int, ...]] = set()
        if best_tokens:
            key = tuple(best_tokens)
            seen_all.add(key)
            results.append({"tokens": best_tokens, "method": "best_guess"})

        if len(results) >= num_captions:
            return results

        # 2) Safe alternatives: other top finished beams from a wider beam search
        excluded = set(exclude_alt_tuples or ())
        wider_beam = max(alt_beam_size, beam_size + 3)
        alt_pool = self._beam_search_top_k(
            memory,
            sos_idx=sos_idx,
            eos_idx=eos_idx,
            max_len=max_len,
            beam_size=wider_beam,
            num_return=wider_beam * 2,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            prefix_ids=prefix_ids,
            banned_ids=banned_ids,
        )

        for tok_seq in alt_pool:
            key = tuple(tok_seq)
            if key in seen_all or key in excluded:
                continue
            seen_all.add(key)
            results.append({"tokens": tok_seq, "method": "beam_alt"})
            if len(results) >= num_captions:
                break

        return results

    @torch.no_grad()
    def generate_beam_from_features(
        self,
        features: torch.Tensor,
        sos_idx: int,
        eos_idx: int,
        max_len: int = 25,
        beam_size: int = 3,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 3,
    ) -> list[int]:
        """Generate a caption token-ID sequence from one cached spatial feature map."""
        self.eval()
        device = next(self.parameters()).device

        if features.dim() == 2:
            features = features.unsqueeze(0)
        elif features.dim() == 3 and features.size(0) != 1:
            features = features.unsqueeze(0)
        features = features.to(device=device, dtype=self.encoder.proj.weight.dtype)

        memory = self.encoder.project_features(features)  # (1, 49, d_model)
        return self._beam_search(
            memory,
            sos_idx,
            eos_idx,
            max_len=max_len,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
