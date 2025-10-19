from pathlib import Path
from tqdm import tqdm
from utils.pipeline import RobustSDPipeline, CallbackConfig
from utils.perturb import typo_attack, synonym_swap, adversarial_trigger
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
    for p in tqdm(prompts, desc="Prompt perturbations"):
        clean = pipe.generate_image(p, seed=seed, steps=steps, guidance_scale=gs)
        typo = pipe.generate_image(typo_attack(p), seed=seed, steps=steps, guidance_scale=gs)
        syn  = pipe.generate_image(synonym_swap(p), seed=seed, steps=steps, guidance_scale=gs)
        adv  = pipe.generate_image(adversarial_trigger(p), seed=seed, steps=steps, guidance_scale=gs)

        base = p.replace(" ", "_")[:60]
        clean_path = outdir / f"{base}_clean.png"
        typo_path  = outdir / f"{base}_typo.png"
        syn_path   = outdir / f"{base}_syn.png"
        adv_path   = outdir / f"{base}_adv.png"

        clean.save(clean_path); typo.save(typo_path); syn.save(syn_path); adv.save(adv_path)

        # Metrics (CLIP to the *original* prompt; SSIM vs. clean)
        try:
            # Use CPU for CLIP on MPS to avoid potential compatibility issues
            clip_device = "cpu" if pipe.device == "mps" else pipe.device
            cs_clean = clip_score(clean, p, device=clip_device)
            cs_typo  = clip_score(typo, p, device=clip_device)
            cs_syn   = clip_score(syn,  p, device=clip_device)
            cs_adv   = clip_score(adv,  p, device=clip_device)
        except Exception as e:
            cs_clean = cs_typo = cs_syn = cs_adv = float("nan")

        ssim_t = ssim_image_pair(clean, typo)
        ssim_s = ssim_image_pair(clean, syn)
        ssim_a = ssim_image_pair(clean, adv)

        rows.append(dict(prompt=p, variant="clean", path=str(clean_path), clip=cs_clean, ssim=1.0, fid=0.0))
        rows.append(dict(prompt=p, variant="typo",  path=str(typo_path),  clip=cs_typo,  ssim=ssim_t, fid=None))
        rows.append(dict(prompt=p, variant="syn",   path=str(syn_path),   clip=cs_syn,   ssim=ssim_s, fid=None))
        rows.append(dict(prompt=p, variant="adv",   path=str(adv_path),   clip=cs_adv,   ssim=ssim_a, fid=None))

    df = pd.DataFrame(rows)
    
    # Compute FID scores after all images are generated
    print("Computing FID scores...")
    clean_dir = outdir / "clean_images"
    clean_dir.mkdir(exist_ok=True)
    
    # Copy clean images to separate directory for FID computation
    for _, row in df[df['variant'] == 'clean'].iterrows():
        img = Image.open(row['path'])
        clean_img_path = clean_dir / f"clean_{Path(row['path']).name}"
        img.save(clean_img_path)
    
    # Compute FID for each variant
    for variant in ['typo', 'syn', 'adv']:
        variant_dir = outdir / f"{variant}_images"
        variant_dir.mkdir(exist_ok=True)
        
        # Copy variant images
        for _, row in df[df['variant'] == variant].iterrows():
            img = Image.open(row['path'])
            variant_img_path = variant_dir / f"{variant}_{Path(row['path']).name}"
            img.save(variant_img_path)
        
        # Compute FID
        try:
            fid_score = compute_fid(str(clean_dir), str(variant_dir))
            df.loc[df['variant'] == variant, 'fid'] = fid_score
            print(f"  {variant}: FID = {fid_score:.3f}")
        except Exception as e:
            print(f"  {variant}: FID computation failed - {e}")
            df.loc[df['variant'] == variant, 'fid'] = float('nan')
    
    df.to_csv(outdir / "metrics_prompt.csv", index=False)
    return df
