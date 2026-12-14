"""SAM3 text-prompted instance segmentation as a local service (DESIGN §10.11, perception stage 2).

LIBERO runs in a Python 3.9 venv (mujoco 2.3.7, numpy 2); SAM3 needs Python 3.12 + torch on the PPU cards. The two
talk over a Unix socket (multiprocessing.connection). Messages hold only builtins — bytes, str, numbers, lists,
dicts — so the pickles cross both interpreters and both numpy versions.

  server (PPU, venv-sam3, one per card):
      CUDA_VISIBLE_DEVICES=0 /path/to/workspace/venv-sam3/bin/python -m swm.sam3_server serve sock=/tmp/swm-sam3-0.sock
  client (any venv):
      Sam3Client("/tmp/swm-sam3-0.sock").segment([rgb], ["black bowl", "plate"])
          -> [{prompt: [(score, (x0, y0, x1, y1), bool mask HxW), ...]}]   (one dict per image, best first)

Weights and source are the shared copies on the PPU (read-only). torchvision's compiled ops have no PPU kernels;
the teammate's shim (pudu_annotation.backends.torchvision_ppu_shim) registers CPU round-trips for the few SAM3
needs (roi_align, nms, ...).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

SAM3_SRC = "/mnt/data/aiInfra/models/SAM3/sam3_src"
SAM3_CKPT = "/mnt/data/aiInfra/models/SAM3/sam3/sam3.pt"
SHIM_SRC = "/mnt/cpfs/commonWorkspace/xiaozheng/pudu-data-annotation/src"
AUTH = b"swm-sam3"
PPU_SDK = "/usr/local/PPU_SDK"


# ------------------------------------------------------------------------------ server (venv-sam3)

class _Segmenter:
    def __init__(self, thresh: float):
        sys.path[:0] = [SAM3_SRC, SHIM_SRC]
        # The PPU runtime finds its GEMM / convolution kernels through PPU_SDK (or PPU_HOME), which only login shells
        # set; started over a plain `ssh ppu '...'`, the first addmm with a bias or bf16 convolution aborts the process.
        if os.path.isdir(PPU_SDK) and not (os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME")):
            os.environ["PPU_SDK"] = PPU_SDK
        import torch
        from pudu_annotation.backends.torchvision_ppu_shim import install
        install()
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch = torch
        self.model = build_sam3_image_model(checkpoint_path=SAM3_CKPT, load_from_HF=False, device="cuda")
        self.proc = Sam3Processor(self.model, confidence_threshold=thresh)
        self.text: Dict[str, dict] = {}          # prompt -> text-encoder outputs (image-independent)

    def _text(self, p: str) -> dict:
        if p not in self.text:
            self.text[p] = self.model.backbone.forward_text([p], device="cuda")
        return self.text[p]

    def run(self, req: dict) -> dict:
        from PIL import Image
        torch = self.torch
        t0 = time.time()
        self.proc.confidence_threshold = float(req.get("thresh", self.proc.confidence_threshold))
        results = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for im in req["images"]:
                h, w = im["h"], im["w"]
                rgb = np.frombuffer(im["rgb"], dtype=np.uint8).reshape(h, w, 3)
                st = self.proc.set_image(Image.fromarray(rgb))
                st["geometric_prompt"] = self.model._get_dummy_prompt()
                per = {}
                for p in req["prompts"]:
                    st["backbone_out"].update(self._text(p))
                    out = self.proc._forward_grounding(st)
                    m = out["masks"].reshape(-1, h, w).bool().cpu().numpy()
                    s = out["scores"].float().reshape(-1).cpu().numpy()
                    b = out["boxes"].float().reshape(-1, 4).cpu().numpy()
                    order = np.argsort(-s)
                    per[p] = [{"score": float(s[i]), "box": [float(v) for v in b[i]],
                               "mask": np.packbits(m[i]).tobytes()} for i in order]
                results.append(per)
        return {"results": results, "ms": 1000 * (time.time() - t0)}


def serve(sock: str = "/tmp/swm-sam3-0.sock", thresh: float = 0.25) -> None:
    import threading
    from multiprocessing.connection import Listener
    seg = _Segmenter(thresh)
    lock = threading.Lock()                      # one model per process: requests take turns on the card

    def handle(conn):
        try:
            while True:
                req = conn.recv()
                try:
                    with lock:
                        out = seg.run(req)
                except Exception as e:           # noqa: BLE001 — report to the client, keep serving
                    out = {"error": f"{type(e).__name__}: {e}"}
                conn.send(out)
        except (EOFError, OSError):
            conn.close()

    if os.path.exists(sock):
        os.unlink(sock)
    with Listener(sock, family="AF_UNIX", authkey=AUTH) as lis:
        print(f"sam3 ready on {sock} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
        while True:
            threading.Thread(target=handle, args=(lis.accept(),), daemon=True).start()


# ------------------------------------------------------------------------------ client (any venv)

Det = Tuple[float, Tuple[float, float, float, float], np.ndarray]


class Sam3Client:
    def __init__(self, sock: str = "/tmp/swm-sam3-0.sock", retries: int = 60, timeout: float = 180.0):
        self.sock, self.timeout = sock, timeout
        self._connect(retries)
        self.ms = 0.0

    def _connect(self, retries: int = 30) -> None:
        from multiprocessing.connection import Client
        for k in range(retries):
            try:
                self.conn = Client(self.sock, family="AF_UNIX", authkey=AUTH)
                return
            except (FileNotFoundError, ConnectionRefusedError):
                if k == retries - 1:
                    raise
                time.sleep(1.0)

    def segment(self, rgbs: Sequence[np.ndarray], prompts: Sequence[str], thresh: float = 0.25) -> List[Dict[str, List[Det]]]:
        imgs = [{"rgb": np.ascontiguousarray(r, dtype=np.uint8).tobytes(), "h": int(r.shape[0]), "w": int(r.shape[1])}
                for r in rgbs]
        for attempt in (0, 1, 2):
            try:
                self.conn.send({"images": imgs, "prompts": list(prompts), "thresh": float(thresh)})
                if not self.conn.poll(self.timeout):
                    raise TimeoutError(f"sam3 {self.sock} no response in {self.timeout}s")
                out = self.conn.recv()
                break
            except (TimeoutError, EOFError, BrokenPipeError, OSError):
                try:
                    self.conn.close()
                except Exception:
                    pass
                if attempt == 2:
                    raise
                self._connect(retries=30)
        if "error" in out:
            raise RuntimeError("sam3 server: " + out["error"])
        self.ms += out["ms"]
        res = []
        for r, per in zip(rgbs, out["results"]):
            h, w = r.shape[:2]
            res.append({p: [(d["score"], tuple(d["box"]), np.unpackbits(np.frombuffer(d["mask"], dtype=np.uint8))[:h * w]
                             .reshape(h, w).astype(bool)) for d in dets] for p, dets in per.items()})
        return res


if __name__ == "__main__":  # pragma: no cover
    cmd, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    if "thresh" in kw:
        kw["thresh"] = float(kw["thresh"])
    {"serve": serve}[cmd](**kw)
