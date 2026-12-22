import numpy as np
import albumentations as A
import timm
import torch
from collections import OrderedDict
from torch import nn
import types
from pathlib import Path
import re

from PIL import Image
from sklearn.decomposition import PCA
from torchvision import transforms
from utils.local_dinov3_hub import configure_dinov3_local_hub


ADE_MEAN = np.array([123.675, 116.280, 103.530]) / 255
ADE_STD = np.array([58.395, 57.120, 57.375]) / 255


timm_model_card = {
    "dinov2_small": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_base": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_large": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_giant": "vit_giant_patch14_dinov2.lvd142m",
    "dinov2_reg_small": "vit_small_patch14_reg4_dinov2.lvd142m",
    "clip_base": "vit_base_patch16_clip_384.laion2b_ft_in12k_in1k",
    "mae_base": "vit_base_patch16_224.mae",
    "deit3_base": "deit3_base_patch16_224.fb_in1k"
}

DINO_V3_HUB_MODEL = {
    "dinov3_small": "dinov3_vits16",
    "dinov3_base": "dinov3_vitb16",
    "dinov3_large": "dinov3_vitl16",
    "dinov3_7b": "dinov3_vit7b16",
}

EMBED_DIM_TO_MODEL_NAME = {
    384: "dinov2_small",
    768: "dinov2_base",
    1024: "dinov2_large",
    1536: "dinov2_giant",
}

LOCAL_DINOV2_CONFIGS = {
    "dinov2_small": {"embed_dim": 384, "depth": 12, "num_heads": 6},
    "dinov2_base": {"embed_dim": 768, "depth": 12, "num_heads": 12},
    "dinov2_large": {"embed_dim": 1024, "depth": 24, "num_heads": 16},
}


class LocalPatchEmbed(nn.Module):
    def __init__(self, patch_size=14, embed_dim=384):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class LocalLayerScale(nn.Module):
    def __init__(self, dim, init_values=1.0):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class LocalAttention(nn.Module):
    def __init__(self, dim=384, num_heads=6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        batch_size, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, channels)
        return self.proj(x)


class LocalMlp(nn.Module):
    def __init__(self, dim=384, hidden_dim=1536):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LocalBlock(nn.Module):
    def __init__(self, dim=384, num_heads=6, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = LocalAttention(dim=dim, num_heads=num_heads)
        self.ls1 = LocalLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = LocalMlp(dim=dim, hidden_dim=int(dim * mlp_ratio))
        self.ls2 = LocalLayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class LocalDinoVisionTransformer(nn.Module):
    def __init__(self, patch_size=14, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4.0):
        super().__init__()
        self.num_prefix_tokens = 1
        self.embed_dim = embed_dim
        self.patch_embed = LocalPatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        # DINOv2 ViT-S/14 checkpoints use a 37x37 positional grid plus cls token.
        self.pos_embed = nn.Parameter(torch.zeros(1, 37 * 37 + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [LocalBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, x, height, width):
        num_patches = x.shape[1] - 1
        num_positions = self.pos_embed.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.pos_embed

        class_pos_embed = self.pos_embed[:, :1]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        grid_size = int(num_positions ** 0.5)
        patch_h = height // self.patch_embed.patch_size[0]
        patch_w = width // self.patch_embed.patch_size[1]
        patch_pos_embed = torch.nn.functional.interpolate(
            patch_pos_embed.reshape(1, grid_size, grid_size, dim).permute(0, 3, 1, 2),
            size=(patch_h, patch_w),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def prepare_tokens(self, x):
        batch_size, _, height, width = x.shape
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        return x + self.interpolate_pos_encoding(x, height, width)

    def _intermediate_layers(self, x, n=1):
        x = self.prepare_tokens(x)
        output = []
        if isinstance(n, int):
            take_blocks = set(range(len(self.blocks) - n, len(self.blocks)))
        else:
            take_blocks = set(n)
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in take_blocks:
                output.append(x)
        return output


def build_local_dinov2_model(model_name):
    if model_name not in LOCAL_DINOV2_CONFIGS:
        raise RuntimeError(
            "Local DINOv2 supports small/base/large official ViT checkpoints, "
            f"got {model_name}. DINOv2-G requires its SwiGLU architecture."
        )
    return LocalDinoVisionTransformer(**LOCAL_DINOV2_CONFIGS[model_name])


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base_layer = base_layer
        # Preserve the nn.Linear interface used by DINOv3 attention and by
        # downstream tooling after the base layer is wrapped.
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / max(rank, 1)
        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        for parameter in self.base_layer.parameters():
            parameter.requires_grad = False

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        return self.base_layer(x) + self.lora_up(self.lora_down(x)) * self.scaling


class LoRAQKV(nn.Module):
    """3DCorrEnhance-style LoRA: add low-rank updates only to q and v of a fused qkv layer."""

    def __init__(self, qkv: nn.Linear, rank: int = 4):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.in_features = qkv.in_features
        self.out_features = qkv.out_features
        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=np.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.zeros_(self.linear_b_v.weight)
        for parameter in self.qkv.parameters():
            parameter.requires_grad = False

    @property
    def weight(self):
        return self.qkv.weight

    @property
    def bias(self):
        return self.qkv.bias

    def forward(self, x):
        qkv = self.qkv(x)
        qkv = qkv.clone()
        qkv[:, :, : self.dim] += self.linear_b_q(self.linear_a_q(x))
        qkv[:, :, -self.dim :] += self.linear_b_v(self.linear_a_v(x))
        return qkv


def cast_frozen_linear_conv_parameters(
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, int]:
    """Persist only frozen Linear/Conv parameters in a reduced dtype."""
    converted_parameters = 0
    converted_numel = 0
    for module in model.modules():
        if not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        for parameter in module.parameters(recurse=False):
            if parameter.requires_grad or not parameter.is_floating_point():
                continue
            if parameter.dtype == dtype:
                continue
            if not hasattr(parameter, "_bridgeview_original_dtype"):
                parameter._bridgeview_original_dtype = parameter.dtype
            parameter.data = parameter.data.to(dtype=dtype)
            converted_parameters += 1
            converted_numel += int(parameter.numel())
    return {
        "converted_parameters": converted_parameters,
        "converted_numel": converted_numel,
    }


def merged_lora_state_dict(model: nn.Module) -> "OrderedDict[str, torch.Tensor]":
    """Return a plain-backbone CPU state dict with custom LoRA weights folded."""
    original_parameter_dtypes = {
        key: getattr(parameter, "_bridgeview_original_dtype", parameter.dtype)
        for key, parameter in model.named_parameters()
    }
    merged = OrderedDict()
    for key, value in model.state_dict().items():
        if key.startswith(("feature_adapter.", "refine_conv.")):
            continue
        exported = value.detach().cpu().clone()
        original_dtype = original_parameter_dtypes.get(key)
        if original_dtype is not None and exported.is_floating_point():
            exported = exported.to(dtype=original_dtype)
        merged[key] = exported

    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        if isinstance(module, LoRALinear):
            base_weight = module.base_layer.weight.detach().cpu().to(
                dtype=getattr(
                    module.base_layer.weight,
                    "_bridgeview_original_dtype",
                    module.base_layer.weight.dtype,
                )
            )
            delta = (
                module.lora_up.weight.detach().cpu().float()
                @ module.lora_down.weight.detach().cpu().float()
            ) * float(module.scaling)
            merged[f"{prefix}weight"] = base_weight + delta.to(base_weight.dtype)
            if module.base_layer.bias is not None:
                merged[f"{prefix}bias"] = module.base_layer.bias.detach().cpu().to(
                    dtype=getattr(
                        module.base_layer.bias,
                        "_bridgeview_original_dtype",
                        module.base_layer.bias.dtype,
                    )
                )
            for key, value in module.base_layer.state_dict().items():
                if key not in {"weight", "bias"}:
                    merged[f"{prefix}{key}"] = value.detach().cpu().clone()
            for key in list(merged):
                if key.startswith(f"{prefix}base_layer.") or key.startswith(f"{prefix}lora_"):
                    del merged[key]

        elif isinstance(module, LoRAQKV):
            base_weight = module.qkv.weight.detach().cpu().to(
                dtype=getattr(
                    module.qkv.weight,
                    "_bridgeview_original_dtype",
                    module.qkv.weight.dtype,
                )
            )
            delta = torch.zeros_like(base_weight)
            delta_q = (
                module.linear_b_q.weight.detach().cpu().float()
                @ module.linear_a_q.weight.detach().cpu().float()
            )
            delta_v = (
                module.linear_b_v.weight.detach().cpu().float()
                @ module.linear_a_v.weight.detach().cpu().float()
            )
            delta[: module.dim] = delta_q.to(delta.dtype)
            delta[-module.dim :] = delta_v.to(delta.dtype)
            merged[f"{prefix}weight"] = base_weight + delta
            if module.qkv.bias is not None:
                merged[f"{prefix}bias"] = module.qkv.bias.detach().cpu().to(
                    dtype=getattr(
                        module.qkv.bias,
                        "_bridgeview_original_dtype",
                        module.qkv.bias.dtype,
                    )
                )
            for key, value in module.qkv.state_dict().items():
                if key not in {"weight", "bias"}:
                    merged[f"{prefix}{key}"] = value.detach().cpu().clone()
            for key in list(merged):
                if key.startswith(f"{prefix}qkv.") or key.startswith(f"{prefix}linear_"):
                    del merged[key]

    return merged


class ResidualFeatureAdapter(nn.Module):
    """Small residual head that adds bounded 3D-aware corrections to DINO features."""

    def __init__(self, channels: int, hidden_dim: int = 128, scale: float = 0.1):
        super().__init__()
        self.scale = float(scale)
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels, kernel_size=1),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.last_residual = None

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        residual = self.adapter(feature)
        self.last_residual = residual
        return feature + self.scale * residual

    def regularization_loss(self) -> torch.Tensor:
        if self.last_residual is None:
            return next(self.parameters()).sum() * 0.0
        return self.last_residual.pow(2).mean()


def _replace_linear_with_lora(module: nn.Module, rank: int, alpha: float):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
        else:
            _replace_linear_with_lora(child, rank=rank, alpha=alpha)


def _replace_attention_with_lora(block: nn.Module, rank: int, alpha: float):
    attention = getattr(block, "attn", None)
    if attention is None:
        return
    _replace_linear_with_lora(attention, rank=rank, alpha=alpha)


def _replace_qv_with_lora(block: nn.Module, rank: int):
    attention = getattr(block, "attn", None)
    if attention is None or not hasattr(attention, "qkv"):
        return
    qkv = attention.qkv
    if not isinstance(qkv, nn.Linear):
        raise TypeError(f"Expected attention.qkv to be nn.Linear for qv LoRA, got {type(qkv)}")
    attention.qkv = LoRAQKV(qkv, rank=rank)


def configure_finetuning(
    model: nn.Module,
    mode: str = "lora",
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    last_blocks: int = 4,
    lora_target: str = "attention",
    train_norm: bool = False,
):
    """Configure trainable parameters for full, frozen, last-block, or LoRA finetuning."""
    if mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model

    for parameter in model.parameters():
        parameter.requires_grad = False
    if mode == "frozen":
        return model

    blocks = getattr(model, "blocks", [])
    selected_blocks = list(blocks)[-last_blocks:] if last_blocks > 0 else []
    if mode == "last_blocks":
        for block in selected_blocks:
            for parameter in block.parameters():
                parameter.requires_grad = True
        if train_norm and hasattr(model, "norm"):
            for parameter in model.norm.parameters():
                parameter.requires_grad = True
        return model

    if mode == "lora":
        for block in selected_blocks:
            if lora_target == "attention":
                _replace_attention_with_lora(block, rank=lora_rank, alpha=lora_alpha)
            elif lora_target == "qv":
                _replace_qv_with_lora(block, rank=lora_rank)
            elif lora_target == "all":
                _replace_linear_with_lora(block, rank=lora_rank, alpha=lora_alpha)
            else:
                raise ValueError(f"Unsupported LoRA target: {lora_target}")
        if train_norm and hasattr(model, "norm"):
            for parameter in model.norm.parameters():
                parameter.requires_grad = True
        return model

    raise ValueError(f"Unsupported finetune mode: {mode}")


def _feature_dim_from_model(model: nn.Module) -> int:
    if hasattr(model, "embed_dim"):
        return int(model.embed_dim)
    norm = getattr(model, "norm", None)
    if norm is not None and hasattr(norm, "normalized_shape"):
        return int(norm.normalized_shape[0])
    raise AttributeError("Cannot infer feature dimension for residual adapter")


def configure_feature_adapter(
    model: nn.Module,
    feature_head: str = "none",
    hidden_dim: int = 128,
    scale: float = 0.1,
):
    """Attach an optional feature head after the DINO feature map."""
    if feature_head == "none":
        if hasattr(model, "feature_adapter"):
            model.feature_adapter = None
        if hasattr(model, "refine_conv"):
            model.refine_conv = None
        return model
    channels = _feature_dim_from_model(model)
    if feature_head == "residual_adapter":
        model.feature_adapter = ResidualFeatureAdapter(channels, hidden_dim=hidden_dim, scale=scale)
        if hasattr(model, "refine_conv"):
            model.refine_conv = None
    elif feature_head == "refine_conv":
        if hasattr(model, "feature_adapter"):
            model.feature_adapter = None
        # Match 3DCorrEnhance: self.refine_conv = nn.Conv2d(C, C, kernel_size=3, stride=1, padding=1)
        model.refine_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
    else:
        raise ValueError(f"Unsupported feature head: {feature_head}")
    return model


def feature_adapter_regularization(model: nn.Module) -> torch.Tensor:
    adapter = getattr(model, "feature_adapter", None)
    if adapter is None:
        return next(model.parameters()).sum() * 0.0
    return adapter.regularization_loss()

def viz_feat(feat, file_path):

    _, _, h, w = feat.shape
    feat = feat.squeeze(0).permute((1,2,0))
    projected_featmap = feat.reshape(-1, feat.shape[-1]).cpu()

    pca = PCA(n_components=3)
    pca.fit(projected_featmap)
    pca_features = pca.transform(projected_featmap)
    pca_features = (pca_features - pca_features.min()) / (pca_features.max() - pca_features.min())
    pca_features = pca_features * 255
    res_pred = Image.fromarray(pca_features.reshape(h, w, 3).astype(np.uint8))
    res_pred.save(file_path)
    print("... saved to: ", file_path)

def get_intermediate_layers(
    self,
    x: torch.Tensor,
    n=1,
    reshape: bool = False,
    return_prefix_tokens: bool = False,
    return_class_token: bool = False,
    norm: bool = True,
):
    outputs = self._intermediate_layers(x, n)
    if norm:
        outputs = [self.norm(out) for out in outputs]
    if return_class_token:
        prefix_tokens = [out[:, 0] for out in outputs]
    else:
        prefix_tokens = [out[:, 0 : self.num_prefix_tokens] for out in outputs]
    outputs = [out[:, self.num_prefix_tokens :] for out in outputs]

    if reshape:
        B, C, H, W = x.shape
        grid_size = (
            (H - self.patch_embed.patch_size[0])
            // self.patch_embed.proj.stride[0]
            + 1,
            (W - self.patch_embed.patch_size[1])
            // self.patch_embed.proj.stride[1]
            + 1,
        )
        outputs = [
            out.reshape(x.shape[0], grid_size[0], grid_size[1], -1)
            .permute(0, 3, 1, 2)
            .contiguous()
            for out in outputs
        ]

    if return_prefix_tokens or return_class_token:
        return tuple(zip(outputs, prefix_tokens))
    return tuple(outputs)

def make_transform(size):
    return A.Compose([
            A.Resize(width=size[1], height=size[0]),
            A.Normalize(mean=list(ADE_MEAN), std=list(ADE_STD)),
    ])


def get_intermediate_feature_map(
    feature_extractor: nn.Module,
    batch: torch.Tensor,
    *,
    return_prefix_tokens: bool = False,
    return_class_token: bool = False,
    norm: bool = True,
):
    """Return last-block feature map [B,C,H,W] and optional prefix/extra tokens."""
    if hasattr(feature_extractor, "blocks"):
        last_block = len(feature_extractor.blocks) - 1
        layer_ids: int | list[int] = [last_block]
    else:
        layer_ids = 1
    wants_tokens = return_prefix_tokens or return_class_token

    def _call(**kwargs):
        return feature_extractor.get_intermediate_layers(batch, **kwargs)

    try:
        outputs = _call(
            n=layer_ids,
            reshape=True,
            return_prefix_tokens=return_prefix_tokens,
            return_class_token=return_class_token,
            norm=norm,
        )
    except TypeError:
        kwargs = {"n": 1 if isinstance(layer_ids, list) else layer_ids, "reshape": True, "norm": norm}
        if return_class_token:
            kwargs["return_class_token"] = True
        if return_prefix_tokens:
            kwargs["return_extra_tokens"] = True
        try:
            outputs = _call(**kwargs)
        except TypeError:
            outputs = _call(n=1, reshape=True, norm=norm)

    last = outputs[-1]
    prefix_tokens = None
    if wants_tokens and isinstance(last, tuple):
        featmap = last[0]
        prefix_tokens = last[1] if len(last) > 1 else None
    else:
        featmap = last[0] if isinstance(last, tuple) else last
    return featmap, prefix_tokens


def _last_intermediate_feature(feature_extractor: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    featmap, _ = get_intermediate_feature_map(feature_extractor, batch)
    return featmap


def _block_index_from_name(name: str):
    match = re.match(r"^blocks\.(\d+)(?:\.|$)", str(name))
    return int(match.group(1)) if match is not None else None


def _shared_prefix_state_name(name: str, split_block: int) -> bool:
    block_index = _block_index_from_name(name)
    if block_index is not None:
        return block_index < int(split_block)
    return not str(name).startswith(("norm.", "head.", "feature_adapter.", "refine_conv."))


def _stochastic_probability(module: nn.Module) -> float:
    for name in ("p", "drop_prob"):
        value = getattr(module, name, 0.0)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _prepare_dense_tokens(backbone: nn.Module, batch: torch.Tensor):
    grid_size = None
    if hasattr(backbone, "prepare_tokens_with_masks"):
        prepared = backbone.prepare_tokens_with_masks(batch)
    elif hasattr(backbone, "prepare_tokens"):
        prepared = backbone.prepare_tokens(batch)
    else:
        raise TypeError("backbone has no supported token preparation method")

    tokens = prepared
    if isinstance(prepared, tuple):
        tokens = prepared[0]
        for item in prepared[1:]:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and all(isinstance(value, int) for value in item)
            ):
                grid_size = (int(item[0]), int(item[1]))
                break
    if not torch.is_tensor(tokens) or tokens.ndim != 3:
        raise TypeError("token preparation did not return a [B,N,C] tensor")

    if grid_size is None:
        patch_size = backbone.patch_embed.patch_size
        if isinstance(patch_size, int):
            patch_h = patch_w = int(patch_size)
        else:
            patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
        grid_size = (int(batch.shape[-2]) // patch_h, int(batch.shape[-1]) // patch_w)
    return tokens, grid_size


def _dense_feature_from_prepared_tokens(
    backbone: nn.Module,
    prepared_tokens: torch.Tensor,
    grid_size,
    start_block: int,
) -> torch.Tensor:
    tokens = prepared_tokens
    blocks = list(getattr(backbone, "blocks", ()))
    if not 0 <= int(start_block) <= len(blocks):
        raise ValueError("shared-prefix split is outside the transformer block range")
    for block in blocks[int(start_block) :]:
        tokens = _forward_dense_block(backbone, block, tokens, grid_size)
    if not torch.is_tensor(tokens) or tokens.ndim != 3:
        raise TypeError("transformer suffix did not return a [B,N,C] tensor")
    norm = getattr(backbone, "norm", None)
    if norm is not None:
        tokens = norm(tokens)
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    patch_tokens = grid_h * grid_w
    prefix_tokens = int(tokens.shape[1]) - patch_tokens
    if prefix_tokens < 0:
        raise ValueError("prepared token count is smaller than the requested patch grid")
    tokens = tokens[:, prefix_tokens:]
    if int(tokens.shape[1]) != patch_tokens:
        raise ValueError("shared-prefix token layout does not match the patch grid")
    featmap = (
        tokens.reshape(tokens.shape[0], grid_h, grid_w, tokens.shape[-1])
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    adapter = getattr(backbone, "feature_adapter", None)
    if adapter is not None:
        featmap = adapter(featmap)
    refine_conv = getattr(backbone, "refine_conv", None)
    if refine_conv is not None:
        featmap = refine_conv(featmap)
    return featmap


def _forward_dense_block(
    backbone: nn.Module,
    block: nn.Module,
    tokens: torch.Tensor,
    grid_size,
) -> torch.Tensor:
    """Execute one ViT block with the backbone's native positional input."""
    rope_embed = getattr(backbone, "rope_embed", None)
    if rope_embed is None:
        return block(tokens)
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    return block(tokens, rope_embed(H=grid_h, W=grid_w))


def _stochastic_rope_reason(backbone: nn.Module):
    rope_embed = getattr(backbone, "rope_embed", None)
    if rope_embed is None or not rope_embed.training:
        return None
    active = [
        name
        for name in ("shift_coords", "jitter_coords", "rescale_coords")
        if getattr(rope_embed, name, None) is not None
    ]
    if not active:
        return None
    return ",".join(active)


def _dense_feature_forward(
    self: nn.Module,
    batch: torch.Tensor = None,
    *,
    prepared_tokens: torch.Tensor = None,
    grid_size=None,
    start_block: int = 0,
) -> torch.Tensor:
    """Backbone forward used by DDP so reducer setup is not bypassed."""
    if prepared_tokens is not None:
        if grid_size is None:
            raise ValueError("grid_size is required with prepared_tokens")
        return _dense_feature_from_prepared_tokens(
            self, prepared_tokens, grid_size, start_block
        )
    if batch is None:
        raise ValueError("batch is required without prepared_tokens")
    featmap = _last_intermediate_feature(self, batch)
    adapter = getattr(self, "feature_adapter", None)
    if adapter is not None:
        featmap = adapter(featmap)
    refine_conv = getattr(self, "refine_conv", None)
    if refine_conv is not None:
        featmap = refine_conv(featmap)
    return featmap


def _resize_dense_batch(images: torch.Tensor, backbone: nn.Module) -> torch.Tensor:
    patch_size = backbone.patch_embed.patch_size
    stride = patch_size[0] if isinstance(patch_size, tuple) else int(patch_size)
    width_int = (int(images.shape[-1]) // stride) * stride
    height_int = (int(images.shape[-2]) // stride) * stride
    return torch.nn.functional.interpolate(
        images, size=(height_int, width_int), mode="bilinear"
    )


def _capture_rng_state(device: torch.device):
    state = {"cpu": torch.random.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state, device: torch.device) -> None:
    torch.random.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def _reject_shared_prefix(backbone: nn.Module, teacher: nn.Module, split: int, reason: str):
    state = {
        "teacher_id": id(teacher),
        "split": int(split),
        "enabled": False,
        "reason": str(reason),
    }
    backbone._bridgeview_shared_prefix_state = state
    backbone._bridgeview_shared_prefix_tensor_guards = ()
    return state


def _shared_prefix_tensor_guards(
    student: nn.Module,
    teacher: nn.Module,
    split: int,
):
    guards = []
    for owner, backbone in (("student", student), ("teacher", teacher)):
        for kind, values in (
            ("parameter", backbone.named_parameters()),
            ("buffer", backbone.named_buffers()),
        ):
            for name, value in values:
                if _shared_prefix_state_name(name, split):
                    guards.append(
                        (
                            f"{owner} {kind} {name}",
                            value,
                            int(getattr(value, "_version", 0)),
                        )
                    )
    return tuple(guards)


def _changed_shared_prefix_tensor(backbone: nn.Module):
    for name, value, expected_version in getattr(
        backbone, "_bridgeview_shared_prefix_tensor_guards", ()
    ):
        if int(getattr(value, "_version", 0)) != int(expected_version):
            return name
    return None


def prepare_shared_frozen_prefix_batch(
    images: torch.Tensor,
    student,
    teacher,
    *,
    last_blocks: int,
):
    """Prepare one exact student/teacher frozen prefix or return a fallback state."""
    student_backbone = _unwrap_runtime_model(student)
    teacher_backbone = _unwrap_runtime_model(teacher)
    student_blocks = list(getattr(student_backbone, "blocks", ()))
    teacher_blocks = list(getattr(teacher_backbone, "blocks", ()))
    split = len(student_blocks) - int(last_blocks)
    cached = getattr(student_backbone, "_bridgeview_shared_prefix_state", None)
    state_matches = (
        isinstance(cached, dict)
        and cached.get("teacher_id") == id(teacher_backbone)
        and int(cached.get("split", -1)) == split
    )
    if state_matches and not bool(cached.get("enabled", False)):
        return dict(cached)
    if state_matches and bool(cached.get("enabled", False)):
        changed_tensor = _changed_shared_prefix_tensor(student_backbone)
        if changed_tensor is not None:
            return _reject_shared_prefix(
                student_backbone,
                teacher_backbone,
                split,
                f"verified prefix tensor changed: {changed_tensor}",
            )
        batch = _resize_dense_batch(images, student_backbone)
        try:
            with torch.no_grad():
                prefix, grid_size = _prepare_dense_tokens(student_backbone, batch)
                for block in student_blocks[:split]:
                    prefix = _forward_dense_block(
                        student_backbone, block, prefix, grid_size
                    )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            return _reject_shared_prefix(
                student_backbone,
                teacher_backbone,
                split,
                f"shared prefix runtime fallback: {type(exc).__name__}: {exc}",
            )
        return {
            **cached,
            "batch": batch,
            "prefix": prefix,
            "grid_size": grid_size,
            "teacher_features": None,
        }

    if split <= 0 or len(student_blocks) != len(teacher_blocks):
        return _reject_shared_prefix(
            student_backbone, teacher_backbone, split, "incompatible block topology"
        )
    for name, parameter in student_backbone.named_parameters():
        if not parameter.requires_grad:
            continue
        block_index = _block_index_from_name(name)
        if block_index is None or block_index < split:
            return _reject_shared_prefix(
                student_backbone,
                teacher_backbone,
                split,
                f"trainable parameter outside suffix: {name}",
            )
    for name, module in student_backbone.named_modules():
        block_index = _block_index_from_name(name)
        if block_index is not None and block_index >= split:
            continue
        if module.training and _stochastic_probability(module) > 0.0:
            return _reject_shared_prefix(
                student_backbone,
                teacher_backbone,
                split,
                f"active stochastic prefix module: {name or '<root>'}",
            )
    stochastic_rope = _stochastic_rope_reason(student_backbone)
    if stochastic_rope is not None:
        return _reject_shared_prefix(
            student_backbone,
            teacher_backbone,
            split,
            f"active stochastic prefix RoPE: {stochastic_rope}",
        )

    teacher_parameters = dict(teacher_backbone.named_parameters())
    teacher_buffers = dict(teacher_backbone.named_buffers())
    for name, value in student_backbone.named_parameters():
        if not _shared_prefix_state_name(name, split):
            continue
        other = teacher_parameters.get(name)
        if other is None or not torch.equal(value.detach(), other.detach()):
            return _reject_shared_prefix(
                student_backbone, teacher_backbone, split, f"prefix parameter mismatch: {name}"
            )
    for name, value in student_backbone.named_buffers():
        if not _shared_prefix_state_name(name, split):
            continue
        other = teacher_buffers.get(name)
        if other is None or not torch.equal(value.detach(), other.detach()):
            return _reject_shared_prefix(
                student_backbone, teacher_backbone, split, f"prefix buffer mismatch: {name}"
            )

    batch = _resize_dense_batch(images, student_backbone)
    rng_state = _capture_rng_state(batch.device)
    try:
        with torch.no_grad():
            reference_student = _dense_feature_forward(student_backbone, batch)
        _restore_rng_state(rng_state, batch.device)
        with torch.no_grad():
            student_prefix, grid_size = _prepare_dense_tokens(student_backbone, batch)
            teacher_prefix, teacher_grid = _prepare_dense_tokens(teacher_backbone, batch)
            for student_block, teacher_block in zip(
                student_blocks[:split], teacher_blocks[:split]
            ):
                student_prefix = _forward_dense_block(
                    student_backbone, student_block, student_prefix, grid_size
                )
                teacher_prefix = _forward_dense_block(
                    teacher_backbone, teacher_block, teacher_prefix, teacher_grid
                )
            if grid_size != teacher_grid or not torch.equal(student_prefix, teacher_prefix):
                return _reject_shared_prefix(
                    student_backbone, teacher_backbone, split, "prefix output mismatch"
                )
            fast_student = _dense_feature_from_prepared_tokens(
                student_backbone, student_prefix, grid_size, split
            )
        if not torch.equal(reference_student, fast_student):
            return _reject_shared_prefix(
                student_backbone, teacher_backbone, split, "student feature mismatch"
            )
        _restore_rng_state(rng_state, batch.device)
        with torch.no_grad():
            reference_teacher = _dense_feature_forward(teacher_backbone, batch)
            fast_teacher = _dense_feature_from_prepared_tokens(
                teacher_backbone, student_prefix, grid_size, split
            )
        if not torch.equal(reference_teacher, fast_teacher):
            return _reject_shared_prefix(
                student_backbone, teacher_backbone, split, "teacher feature mismatch"
            )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        return _reject_shared_prefix(
            student_backbone,
            teacher_backbone,
            split,
            f"unsupported backbone fast path: {type(exc).__name__}: {exc}",
        )
    finally:
        _restore_rng_state(rng_state, batch.device)

    cached = {
        "teacher_id": id(teacher_backbone),
        "split": int(split),
        "enabled": True,
        "reason": "exact first-batch feature parity",
    }
    student_backbone._bridgeview_shared_prefix_state = cached
    student_backbone._bridgeview_shared_prefix_tensor_guards = (
        _shared_prefix_tensor_guards(student_backbone, teacher_backbone, split)
    )
    return {
        **cached,
        "batch": batch,
        "prefix": student_prefix,
        "grid_size": grid_size,
        "teacher_features": fast_teacher,
    }


def forward_2d_model_from_shared_prefix(
    feature_extractor,
    prepared_tokens: torch.Tensor,
    grid_size,
    start_block: int,
) -> torch.Tensor:
    backbone = _unwrap_runtime_model(feature_extractor)
    if feature_extractor is not backbone:
        return feature_extractor(
            None,
            prepared_tokens=prepared_tokens,
            grid_size=grid_size,
            start_block=int(start_block),
        )
    return _dense_feature_from_prepared_tokens(
        backbone, prepared_tokens, grid_size, int(start_block)
    )


def enable_dense_feature_forward(model: nn.Module) -> nn.Module:
    """Install dense feature extraction as the model's official forward."""
    model.forward = types.MethodType(_dense_feature_forward, model)
    model._bridgeview_dense_forward_enabled = True
    return model


def _unwrap_runtime_model(model: nn.Module) -> nn.Module:
    """Find the backbone under DDP/torch.compile wrappers for metadata access."""
    current = model
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, torch.nn.parallel.DistributedDataParallel):
            current = current.module
            continue
        original = getattr(current, "_orig_mod", None)
        if isinstance(original, nn.Module):
            current = original
            continue
        break
    return current
def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "teacher", "student"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    return checkpoint


def _strip_checkpoint_prefixes(state_dict):
    prefixes = (
        "module.",
        "backbone.",
        "teacher.",
        "student.",
        "teacher.backbone.",
        "student.backbone.",
    )
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def normalize_checkpoint_state_dict(checkpoint):
    """Extract and normalize a state dict from an already loaded checkpoint."""
    return _strip_checkpoint_prefixes(_extract_state_dict(checkpoint))


def read_checkpoint_state_dict(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return normalize_checkpoint_state_dict(checkpoint)


def embed_dim_from_state_dict(state_dict) -> int:
    preferred_keys = (
        "patch_embed.proj.weight",
        "cls_token",
        "norm.weight",
        "blocks.0.norm1.weight",
    )
    for key in preferred_keys:
        if key not in state_dict:
            continue
        tensor = state_dict[key]
        if key == "patch_embed.proj.weight":
            if tensor.ndim == 4:
                return int(tensor.shape[0])
            return int(tensor.shape[1])
        if key == "cls_token":
            return int(tensor.shape[-1])
        return int(tensor.shape[0])

    for key, tensor in state_dict.items():
        if key.endswith("patch_embed.proj.weight") and tensor.ndim == 4:
            return int(tensor.shape[0])
        if key.endswith("cls_token") and tensor.ndim >= 2:
            return int(tensor.shape[-1])
        if key.endswith("blocks.0.norm1.weight"):
            return int(tensor.shape[0])
    raise ValueError("Cannot infer embedding dimension from checkpoint state dict")


def infer_model_name_from_checkpoint_path(checkpoint_path: str) -> str:
    name = Path(checkpoint_path).name.lower()
    if "dinov3" in name:
        if any(token in name for token in ("vit7b16", "vit_7b", "7b")):
            return "dinov3_7b"
        if any(token in name for token in ("vits16", "vit_small", "small")):
            return "dinov3_small"
        if any(token in name for token in ("vitb16", "vit_base", "base")):
            return "dinov3_base"
        if any(token in name for token in ("vitl16", "vit_large", "large")):
            return "dinov3_large"
    if any(token in name for token in ("vits14", "vit_small", "small")):
        return "dinov2_small"
    if any(token in name for token in ("vitb14", "vit_base", "base")):
        return "dinov2_base"
    if any(token in name for token in ("vitl14", "vit_large", "large")):
        return "dinov2_large"
    if any(token in name for token in ("vitg14", "vit_giant", "giant")):
        return "dinov2_giant"
    return ""


def resolve_model_name(model_name: str, checkpoint_path: str = "", state_dict=None) -> str:
    if state_dict is None and not checkpoint_path:
        return model_name

    inferred_name = ""
    if checkpoint_path:
        inferred_name = infer_model_name_from_checkpoint_path(checkpoint_path)

    if state_dict is None and checkpoint_path:
        state_dict = read_checkpoint_state_dict(checkpoint_path)

    if state_dict is not None:
        try:
            embed_dim = embed_dim_from_state_dict(state_dict)
            inferred_from_dim = EMBED_DIM_TO_MODEL_NAME.get(embed_dim)
            if inferred_from_dim and not str(model_name).startswith("dinov3"):
                inferred_name = inferred_from_dim
        except ValueError:
            pass

    if str(model_name).startswith("dinov3") and not str(inferred_name).startswith("dinov3"):
        return model_name
    if not inferred_name:
        return model_name
    if inferred_name != model_name:
        print(
            f"Resolved model_name '{model_name}' -> '{inferred_name}' "
            f"from checkpoint '{checkpoint_path or 'state_dict'}'"
        )
    return inferred_name


def filter_state_dict_by_shape(model: nn.Module, state_dict):
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        if key.startswith("head."):
            continue
        if key not in model_state:
            continue
        if model_state[key].shape == value.shape:
            filtered[key] = value
        else:
            skipped.append(key)
    return filtered, skipped


def load_matching_state_dict(
    model: nn.Module,
    state_dict,
    *,
    source: str = "checkpoint",
    report: bool = True,
):
    filtered, skipped = filter_state_dict_by_shape(model, state_dict)
    model_state = model.state_dict()
    loaded = 0
    with torch.no_grad():
        for key, value in filtered.items():
            model_state[key].copy_(value)
            loaded += 1

    missing_keys = [key for key in model_state if key not in filtered and not key.startswith("head.")]
    unexpected_keys = [
        key
        for key in state_dict
        if key not in model_state and not key.startswith("head.")
    ]
    if report:
        print(f"Loaded {source}: matched={loaded} skipped_shape={len(skipped)}")
        if skipped:
            print(f"Skipped {len(skipped)} shape-mismatched keys from {source}")
        if missing_keys:
            print(f"Missing keys when loading {source}: {missing_keys[:8]}{'...' if len(missing_keys) > 8 else ''}")
        if unexpected_keys:
            print(
                f"Unexpected keys when loading {source}: "
                f"{unexpected_keys[:8]}{'...' if len(unexpected_keys) > 8 else ''}"
            )
    return {
        "matched": loaded,
        "skipped_shape": len(skipped),
        "missing": missing_keys,
        "unexpected": unexpected_keys,
    }


def load_pretrained_checkpoint(
    model,
    checkpoint_path=None,
    state_dict=None,
    *,
    label: str = "",
):
    if state_dict is None:
        if not checkpoint_path:
            raise ValueError("checkpoint_path is required when state_dict is not provided")
        state_dict = read_checkpoint_state_dict(checkpoint_path)
    source = str(label or checkpoint_path or "in-memory checkpoint")
    load_matching_state_dict(model, state_dict, source=source)


def _load_timm_pretrained_into_model(model: nn.Module, model_name: str):
    timm_model = timm.create_model(
        timm_model_card[model_name],
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
        dynamic_img_pad=False,
    )
    load_matching_state_dict(model, timm_model.state_dict(), source=f"timm:{timm_model_card[model_name]}")


def _patch_get_intermediate_layers_if_needed(model: nn.Module) -> None:
    if hasattr(model, "_intermediate_layers"):
        model.get_intermediate_layers = types.MethodType(
                get_intermediate_layers,
                model,
        )


def _build_dinov3_model(
    model_name: str,
    *,
    pretrained: bool,
    dinov3_local_repo: str = "",
    dinov3_local_zip: str = "",
    dinov3_extract_dir: str = "",
) -> nn.Module:
    repo = configure_dinov3_local_hub(
        local_repo=dinov3_local_repo,
        local_zip=dinov3_local_zip,
        extract_dir=dinov3_extract_dir,
    )
    if repo is None:
        raise FileNotFoundError(
            "DINOv3 training needs a local DINOv3 repo or zip. "
            "Pass --dinov3_local_repo or --dinov3_local_zip."
        )
    hub_model = DINO_V3_HUB_MODEL[model_name]
    try:
        model = torch.hub.load(repo, hub_model, source="local", pretrained=pretrained)
    except TypeError:
        model = torch.hub.load(repo, hub_model, source="local")
    if not hasattr(model, "embed_dim"):
        model.embed_dim = _feature_dim_from_model(model)
    print(f"BridgeView: using local DINOv3 backbone {hub_model} from {repo}")
    return model


def build_2d_model(
    model_name="dinov2_small",
    pretrained=True,
    checkpoint_path=None,
    *,
    checkpoint_state_dict=None,
    checkpoint_label: str = "",
    dinov3_local_repo: str = "",
    dinov3_local_zip: str = "",
    dinov3_extract_dir: str = "",
):
    if checkpoint_path and checkpoint_state_dict is not None:
        raise ValueError(
            "checkpoint_path and checkpoint_state_dict are mutually exclusive"
        )
    if checkpoint_path:
        checkpoint_state_dict = read_checkpoint_state_dict(checkpoint_path)
    has_checkpoint = checkpoint_state_dict is not None
    if has_checkpoint:
        model_name = resolve_model_name(
            model_name,
            checkpoint_path=str(checkpoint_path or ""),
            state_dict=checkpoint_state_dict,
        )

    assert model_name in timm_model_card.keys() or model_name in DINO_V3_HUB_MODEL, "invalid model name"

    def load_supplied_checkpoint(model):
        if checkpoint_path:
            load_pretrained_checkpoint(
                model,
                checkpoint_path,
                state_dict=checkpoint_state_dict,
            )
        else:
            load_pretrained_checkpoint(
                model,
                state_dict=checkpoint_state_dict,
                label=checkpoint_label or "in-memory checkpoint",
            )

    if model_name in DINO_V3_HUB_MODEL:
        model = _build_dinov3_model(
            model_name,
            pretrained=pretrained and not has_checkpoint,
            dinov3_local_repo=dinov3_local_repo,
            dinov3_local_zip=dinov3_local_zip,
            dinov3_extract_dir=dinov3_extract_dir,
        )
        if has_checkpoint:
            load_supplied_checkpoint(model)
    elif model_name in LOCAL_DINOV2_CONFIGS:
        config = LOCAL_DINOV2_CONFIGS[model_name]
        print(
            "BridgeView: using local DINOv2 backbone "
            f"{model_name} (embed_dim={config['embed_dim']}, "
            f"depth={config['depth']})"
        )
        model = build_local_dinov2_model(model_name)
        if has_checkpoint:
            load_supplied_checkpoint(model)
        elif pretrained:
            try:
                _load_timm_pretrained_into_model(model, model_name)
            except RuntimeError as exc:
                print(
                    "Warning: could not load timm pretrained weights into local DINOv2; "
                    f"provide --pretrained_checkpoint. ({exc})"
                )
    else:
        try:
            model = timm.create_model(
                timm_model_card[model_name],
                pretrained=pretrained and not has_checkpoint,
                num_classes=0,
                dynamic_img_size=True,
                dynamic_img_pad=False,
            )
        except RuntimeError as exc:
            if "Unknown model" not in str(exc):
                raise
            raise RuntimeError(
                f"timm does not provide {timm_model_card[model_name]} for {model_name}. "
                "Install a newer timm or use dinov2_small with a local vits14 checkpoint."
            ) from exc
        if has_checkpoint:
            expected_embed_dim = embed_dim_from_state_dict(checkpoint_state_dict)
            if _feature_dim_from_model(model) != expected_embed_dim:
                raise RuntimeError(
                    f"Backbone embed_dim={_feature_dim_from_model(model)} does not match "
                    f"checkpoint embed_dim={expected_embed_dim} for model_name={model_name} "
                    f"source={checkpoint_label or checkpoint_path or 'in-memory checkpoint'}"
                )
            load_supplied_checkpoint(model)

    if model_name not in DINO_V3_HUB_MODEL:
        _patch_get_intermediate_layers_if_needed(model)

    return model


def forward_2d_model(image, feature_extractor):

    _, height, width = image.shape
    
    patch_size = feature_extractor.patch_embed.patch_size
    stride = patch_size[0] if isinstance(patch_size, tuple) else int(patch_size)
    width_int = (width // stride)*stride
    height_int = (height // stride)*stride

    transform = make_transform((height_int, width_int))

    transformed_image = transform(image=np.transpose(image, (1,2,0)))['image']
    transformed_image = torch.Tensor(transformed_image).cuda()
    transformed_image = transformed_image.permute((2,0,1))
    batch = transformed_image.unsqueeze(0).cuda() # Make a batch of one image

    featmap = _last_intermediate_feature(feature_extractor, batch)
    adapter = getattr(feature_extractor, "feature_adapter", None)
    if adapter is not None:
        featmap = adapter(featmap)
    refine_conv = getattr(feature_extractor, "refine_conv", None)
    if refine_conv is not None:
        featmap = refine_conv(featmap)

    # result = feature_model.forward_features(batch)
    # features = result['x_norm_patchtokens']

    # features = features.squeeze(0)

    # fmap_width = int(width_int / 14)
    # fmap_height = int(height_int / 14)

    # featmap = features.reshape(fmap_height, fmap_width, features.shape[-1]).permute((2,0,1)).unsqueeze(0)

    return featmap


def forward_2d_model_batch(images, feature_extractor):

    B, _, height, width = images.shape

    backbone = _unwrap_runtime_model(feature_extractor)
    patch_size = backbone.patch_embed.patch_size
    stride = patch_size[0] if isinstance(patch_size, tuple) else int(patch_size)
    width_int = (width // stride)*stride
    height_int = (height // stride)*stride

    batch = torch.nn.functional.interpolate(images, size=(height_int, width_int), mode='bilinear')

    if feature_extractor is not backbone and getattr(
        backbone,
        "_bridgeview_dense_forward_enabled",
        False,
    ):
        featmap = feature_extractor(batch)
    else:
        featmap = _dense_feature_forward(backbone, batch)

    return featmap
