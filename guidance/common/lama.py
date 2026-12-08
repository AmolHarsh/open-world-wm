"""LaMa fill, shared by the guide and erase steps of all models.

LaMa is the big-lama model as a TorchScript file (`big-lama.pt`): model(image (1, 3, H, W) in 0-1, mask (1, 1, H, W))
-> image (1, 3, H, W). Only the masked pixels are replaced. LaMa needs sides that are multiples of 8, so other frames
(the 960 x 540 input images) are padded at the bottom and right by reflection first and cropped back after.
"""
import numpy as np


class Lama:
    def __init__(self, path, device="cuda", threads=None):
        import torch
        self.torch, self.device = torch, device
        self.model = torch.jit.load(path, map_location=device).eval()
        if threads:
            torch.set_num_threads(threads)

    def fill(self, frame, mask):
        """frame (H, W, 3) uint8 RGB, mask (H, W) bool -> the frame with the masked pixels filled by LaMa."""
        torch = self.torch
        H, W = mask.shape
        ph, pw = (-H) % 8, (-W) % 8
        fr, mk = frame, mask
        if ph or pw:
            fr = np.pad(frame, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            mk = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        x = torch.from_numpy(fr).to(self.device).permute(2, 0, 1)[None].float() / 255
        mm = torch.from_numpy(mk).to(self.device)[None, None].float()
        with torch.no_grad():
            out = self.model(x, mm)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:H, :W] * 255
        return np.where(mask[..., None], out, frame).round().clip(0, 255).astype(np.uint8)
