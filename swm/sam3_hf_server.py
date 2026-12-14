"""Drop-in SAM3 segmentation server for CUDA GPUs using HuggingFace transformers (no PPU shim).

Speaks the exact Unix-socket protocol of swm/sam3_server.py (Sam3Client), so libero_seg.SegPerceiver and
pc_geom.sam3_clouds work unchanged on a standard CUDA machine:

  /path/to/models -m swm.sam3_hf_server serve sock=/tmp/swm-sam3-0.sock model=/path/to/models
"""
from __future__ import annotations

import os
import threading
import time
from multiprocessing.connection import Listener

import numpy as np

AUTH = b"swm-sam3"


class HFSegmenter:
    def __init__(self, model_path: str, thresh: float = 0.25):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        import torch
        from transformers import Sam3Model, Sam3Processor
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.proc = Sam3Processor.from_pretrained(model_path)
        self.model = Sam3Model.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda").eval()
        self.thresh = thresh

    def run(self, req: dict) -> dict:
        torch = self.torch
        from PIL import Image
        t0 = time.time()
        thr = float(req.get("thresh", self.thresh))
        results = []
        with torch.inference_mode():
            for im in req["images"]:
                h, w = im["h"], im["w"]
                rgb = np.frombuffer(im["rgb"], dtype=np.uint8).reshape(h, w, 3)
                pil = Image.fromarray(rgb)
                per = {}
                for p in req["prompts"]:
                    inputs = self.proc(images=pil, text=p, return_tensors="pt").to("cuda")
                    out = self.model(**inputs)
                    post = self.proc.post_process_instance_segmentation(
                        out, threshold=thr, mask_threshold=0.5, target_sizes=[(h, w)])[0]
                    masks = post["masks"].bool().cpu().numpy()
                    scores = post["scores"].float().cpu().numpy()
                    boxes = post["boxes"].float().cpu().numpy()
                    order = np.argsort(-scores)
                    per[p] = [{"score": float(scores[i]), "box": [float(v) for v in boxes[i]],
                               "mask": np.packbits(masks[i]).tobytes()} for i in order]
                results.append(per)
        return {"results": results, "ms": 1000 * (time.time() - t0)}


def serve(sock: str = "/tmp/swm-sam3-0.sock", model: str = "/path/to/models", thresh: float = 0.25) -> None:
    seg = HFSegmenter(model, thresh)
    lock = threading.Lock()

    def handle(conn):
        try:
            while True:
                req = conn.recv()
                try:
                    with lock:
                        out = seg.run(req)
                    if out.get("ms", 0) > 2000:
                        print(f"sam3 slow request: {out['ms']:.0f} ms sock={sock}", flush=True)
                except Exception as e:                       # noqa: BLE001
                    print(f"sam3 error: {type(e).__name__}: {e} sock={sock}", flush=True)
                    out = {"error": f"{type(e).__name__}: {e}"}
                conn.send(out)
        except (EOFError, OSError):
            conn.close()

    if os.path.exists(sock):
        os.unlink(sock)
    with Listener(sock, family="AF_UNIX", authkey=AUTH) as lis:
        print(f"sam3-hf ready on {sock}", flush=True)
        while True:
            threading.Thread(target=handle, args=(lis.accept(),), daemon=True).start()


if __name__ == "__main__":  # pragma: no cover
    import sys
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    if "thresh" in kw:
        kw["thresh"] = float(kw["thresh"])
    serve(**kw)
