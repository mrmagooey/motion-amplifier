"""Torch/CUDA implementation of the array-ops seam.

Mirrors evm.backend but on torch tensors. Public tensor layout is HxWxC to
match the numpy backend so the shared inline ops in pyramid/filters/pipeline
behave identically; NCHW is used only inside reduce/expand for conv/interp.

to_float is the upload point (numpy uint8 -> device tensor); to_uint8 is the
download point (device tensor -> numpy uint8). torch is imported lazily so
importing evm on a non-Jetson machine never requires it.
"""
import numpy as np

_RGB2YIQ = [
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
]


class TorchBackend:
    def __init__(self, device: str = "cuda", half: bool = False):
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        self.dtype = torch.float16 if half else torch.float32

        m = torch.tensor(_RGB2YIQ, dtype=torch.float32)
        self._rgb2yiq = m.to(self.device, self.dtype)
        self._yiq2rgb = torch.linalg.inv(m).to(self.device, self.dtype)

        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
        k2 = torch.outer(k, k)
        k2 = k2 / k2.sum()
        self._gk = k2.to(self.device, self.dtype)  # 5x5 Gaussian

    # --- upload / download edges ---
    def to_float(self, img_uint8):
        t = self.torch.from_numpy(np.ascontiguousarray(img_uint8))
        return t.to(device=self.device, dtype=self.dtype).div(255.0)

    def to_uint8(self, img_float):
        t = (img_float.clamp(0.0, 1.0) * 255.0).round().to(self.torch.uint8)
        return t.detach().cpu().numpy()

    def zeros_like(self, img):
        return self.torch.zeros_like(img)

    def copy(self, img):
        return img.clone()

    # --- blur / resize (NCHW internally) ---
    def _blur(self, x_nchw):
        c = x_nchw.shape[1]
        h, w = x_nchw.shape[2], x_nchw.shape[3]
        if min(h, w) < 5:
            return x_nchw  # reflect-pad of 2 is invalid for tiny levels; negligible
        weight = self._gk.expand(c, 1, 5, 5).contiguous()
        x = self.F.pad(x_nchw, (2, 2, 2, 2), mode="reflect")
        return self.F.conv2d(x, weight, groups=c)

    def reduce(self, img):
        h, w = int(img.shape[0]), int(img.shape[1])
        x = img.permute(2, 0, 1).unsqueeze(0)
        x = self._blur(x)
        x = self.F.interpolate(x, size=((h + 1) // 2, (w + 1) // 2),
                               mode="bilinear", align_corners=False)
        return x.squeeze(0).permute(1, 2, 0).contiguous()

    def expand(self, img, size):
        h, w = size
        x = img.permute(2, 0, 1).unsqueeze(0)
        x = self.F.interpolate(x, size=(int(h), int(w)),
                               mode="bilinear", align_corners=False)
        x = self._blur(x)
        return x.squeeze(0).permute(1, 2, 0).contiguous()

    # --- color ---
    def bgr_to_yiq(self, bgr):
        rgb = bgr[..., [2, 1, 0]]
        return rgb @ self._rgb2yiq.T

    def yiq_to_bgr(self, yiq):
        rgb = yiq @ self._yiq2rgb.T
        return rgb[..., [2, 1, 0]].contiguous()
