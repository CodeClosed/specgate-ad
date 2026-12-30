"""Stream A: Frozen Multi-Layer DINOv2 Semantic Patch Extractor."""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SemanticExtractor(nn.Module):
    """Extracts L2-normalized multi-layer patch tokens from frozen DINOv2."""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch14_dinov2.lvd142m",
        img_size: int = 448,
        layers: Tuple[int, ...] = (5, 8, 11),
        use_fp16: bool = True,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        import timm

        self.backbone_name = backbone_name
        self.img_size = img_size
        self.layers = tuple(layers)
        self.use_fp16 = use_fp16 and device.startswith("cuda") and torch.cuda.is_available()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.model = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.to(self.device)

        patch_size = self.model.patch_embed.patch_size
        self.patch_size = patch_size[0] if isinstance(patch_size, tuple) else int(patch_size)
        self.grid_size = img_size // self.patch_size
        self.embed_dim = int(self.model.embed_dim)

        mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _preprocess(self, img_rgb: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            img_rgb.to(self.device, dtype=torch.float32),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        return (x - self.mean) / self.std

    def _extract_layers_fallback(self, x: torch.Tensor, return_cls: bool = False):
        """Hook-based multi-layer extraction for older timm versions."""
        captured: List[torch.Tensor] = []
        handles = []
        max_layer = max(self.layers)
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)

        for idx in self.layers:
            def _hook(_module, _inp, out, store=captured):
                store.append(out)
            handles.append(self.model.blocks[idx].register_forward_hook(_hook))

        try:
            _ = self.model.forward_features(x)
        finally:
            for h in handles:
                h.remove()

        if len(captured) != len(self.layers):
            raise RuntimeError(
                f"Expected {len(self.layers)} intermediate layers (max={max_layer}), got {len(captured)}."
            )

        b = x.shape[0]
        grids = []
        cls_list = []
        for tok in captured:
            patch_tok = tok[:, n_prefix:, :]  # (B, G*G, D)
            patch_tok = F.layer_norm(patch_tok, (patch_tok.shape[-1],))
            grids.append(patch_tok.view(b, self.grid_size, self.grid_size, -1))
            if return_cls:
                cls_tok = F.layer_norm(tok[:, 0, :], (tok.shape[-1],))
                cls_list.append(cls_tok)
        if return_cls:
            return grids, cls_list
        return grids

    @torch.no_grad()
    def forward(self, img_rgb: torch.Tensor, return_cls: bool = False):
        """Extract multi-layer L2-normalized semantic patch grid (and optional CLS token).

        Args:
            img_rgb: Tensor in [0, 1] of shape (B, 3, H, W).
            return_cls: If True, returns (patch_grid, cls_token) with zero extra forward cost.
        Returns:
            Tensor of shape (B, G, G, D), or tuple (patch_grid, (B, D) L2-normalized CLS token).
        """
        x = self._preprocess(img_rgb)

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_fp16
            else torch.amp.autocast(device_type="cpu", enabled=False)
        )
        cls_list = None
        with amp_ctx:
            if hasattr(self.model, "get_intermediate_layers"):
                if return_cls:
                    try:
                        feats = self.model.get_intermediate_layers(
                            x,
                            n=list(self.layers),
                            reshape=True,
                            return_prefix_tokens=True,
                            norm=True,
                        )
                        grids = [f[0].permute(0, 2, 3, 1).float() for f in feats]
                        cls_list = [f[1][:, 0, :].float() for f in feats]
                    except TypeError:
                        grids, cls_list = self._extract_layers_fallback(x, return_cls=True)
                        grids = [g.float() for g in grids]
                        cls_list = [c.float() for c in cls_list]
                else:
                    feats = self.model.get_intermediate_layers(
                        x,
                        n=list(self.layers),
                        reshape=True,
                        norm=True,
                    )
                    grids = [f.permute(0, 2, 3, 1).float() for f in feats]
            else:
                if return_cls:
                    grids, cls_list = self._extract_layers_fallback(x, return_cls=True)
                    grids = [g.float() for g in grids]
                    cls_list = [c.float() for c in cls_list]
                else:
                    grids = [g.float() for g in self._extract_layers_fallback(x)]

        fused = torch.stack(grids, dim=0).mean(dim=0)  # (B, G, G, D)
        fused = F.normalize(fused, p=2, dim=-1)
        if return_cls:
            cls_fused = F.normalize(torch.stack(cls_list, dim=0).mean(dim=0), p=2, dim=-1)
            return fused, cls_fused
        return fused
