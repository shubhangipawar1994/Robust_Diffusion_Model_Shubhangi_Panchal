from pathlib import Path
from tqdm import tqdm
from utils.pipeline import RobustSDPipeline, CallbackConfig
from evaluation.clip_score import clip_score
from evaluation.ssim import ssim_image_pair
from evaluation.fid import compute_fid
from PIL import Image
import pandas as pd
import argparse
import torch

def run(pipe: RobustSDPipeline, prompts, outdir: Path, seed: int = 42, steps: int = 30, gs: float = 7.5):
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in tqdm(prompts, desc="Intermediate step corruption sweep"):
        clean = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs)

        # Sweep a few steps with gaussian corruption
        variants = []
        for s in [int(steps*0.25), int(steps*0.5), int(steps*0.75)]:
            cb = CallbackConfig(step_to_corrupt=s, mode="gaussian", strength=0.15)
            img = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs, cb_cfg=cb)
            variants.append((f"gauss_s{s}", img))

        base = p.replace(" ", "_")[:60]
        clean_path = outdir / f"{base}_clean.png"
        clean.save(clean_path)
        try:
            # Use CPU for CLIP on MPS to avoid potential compatibility issues
            clip_device = "cpu" if pipe.device == "mps" else pipe.device
            cs_clean = clip_score(clean, p, device=clip_device)
        except Exception:
            cs_clean = float("nan")
        rows.append(dict(prompt=p, variant="clean", path=str(clean_path), clip=cs_clean, ssim=1.0))

        for name, im in variants:
            path = outdir / f"{base}_{name}.png"
            im.save(path)
            try:
                # Use CPU for CLIP on MPS to avoid potential compatibility issues
                clip_device = "cpu" if pipe.device == "mps" else pipe.device
                cs = clip_score(im, p, device=clip_device)
            except Exception:
                cs = float("nan")
            rows.append(dict(prompt=p, variant=name, path=str(path), clip=cs, ssim=ssim_image_pair(clean, im)))

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "metrics_steps.csv", index=False)
    return df
