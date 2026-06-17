import torch
import torch.nn.functional as F


def as_float32(x):
	if isinstance(x, torch.Tensor) and x.dtype == torch.uint8:
		return x.float() / 255.0
	return x.float() if isinstance(x, torch.Tensor) else x


def resize_to_fit(x, size, interpolation=None, antialias=True):
	# Minimal fit helper used by the ViViT preprocessing path.
	if x.ndim == 3:
		x = x.unsqueeze(0)
		resized = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
		return resized.squeeze(0)
	return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def pad_to_size(x, size, pad_tensor=None):
	if pad_tensor is None:
		pad_tensor = torch.zeros((1,) * x.ndim, dtype=x.dtype, device=x.device)
	for dim in list(range(-1, -len(size) - 1, -1)):
		expand_shape = list(x.shape)
		expand_shape[dim] = size[dim] - x.shape[dim]
		if expand_shape[dim] == 0:
			continue
		x = torch.cat([x, pad_tensor.expand(expand_shape)], dim)
	return x
