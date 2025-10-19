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
    for p in tqdm(prompts, desc="Latent noise via step callback"):
        clean = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs)

        # Inject Gaussian noise at mid step
        cb_gauss = CallbackConfig(step_to_corrupt=steps//2, mode="gaussian", strength=0.2)
        gauss = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs, cb_cfg=cb_gauss)

        # Replace latent with random at a step (strong corruption)
        cb_rep = CallbackConfig(step_to_corrupt=steps//3, mode="replace", strength=1.0)
        repl = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs, cb_cfg=cb_rep)

        base = p.replace(" ", "_")[:60]
        clean_path = outdir / f"{base}_clean.png"
        gauss_path = outdir / f"{base}_gauss.png"
        repl_path  = outdir / f"{base}_replace.png"

        clean.save(clean_path); gauss.save(gauss_path); repl.save(repl_path)

        try:
            # Use CPU for CLIP on MPS to avoid potential compatibility issues
            clip_device = "cpu" if pipe.device == "mps" else pipe.device
            cs_clean = clip_score(clean, p, device=clip_device)
            cs_gauss = clip_score(gauss, p, device=clip_device)
            cs_repl  = clip_score(repl,  p, device=clip_device)
        except Exception as e:
            cs_clean = cs_gauss = cs_repl = float("nan")

        rows.append(dict(prompt=p, variant="clean",   path=str(clean_path), clip=cs_clean, ssim=1.0, fid=0.0))
        rows.append(dict(prompt=p, variant="gauss",   path=str(gauss_path), clip=cs_gauss, ssim=ssim_image_pair(clean, gauss), fid=None))
        rows.append(dict(prompt=p, variant="replace", path=str(repl_path),  clip=cs_repl,  ssim=ssim_image_pair(clean, repl), fid=None))

    df = pd.DataFrame(rows)
    
    # Compute FID scores
    print("Computing FID scores...")
    clean_dir = outdir / "clean_images"
    clean_dir.mkdir(exist_ok=True)
    
    # Copy clean images
    for _, row in df[df['variant'] == 'clean'].iterrows():
        img = Image.open(row['path'])
        clean_img_path = clean_dir / f"clean_{Path(row['path']).name}"
        img.save(clean_img_path)
    
    # Compute FID for each variant
    for variant in ['gauss', 'replace']:
        variant_dir = outdir / f"{variant}_images"
        variant_dir.mkdir(exist_ok=True)
        
        for _, row in df[df['variant'] == variant].iterrows():
            img = Image.open(row['path'])
            variant_img_path = variant_dir / f"{variant}_{Path(row['path']).name}"
            img.save(variant_img_path)
        
        try:
            fid_score = compute_fid(str(clean_dir), str(variant_dir))
            df.loc[df['variant'] == variant, 'fid'] = fid_score
            print(f"  {variant}: FID = {fid_score:.3f}")
        except Exception as e:
            print(f"  {variant}: FID computation failed - {e}")
            df.loc[df['variant'] == variant, 'fid'] = float('nan')
    
    df.to_csv(outdir / "metrics_latent.csv", index=False)
    return df
