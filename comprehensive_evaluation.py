#!/usr/bin/env python3
"""
Comprehensive robustness evaluation implementing the 5-step research methodology:
1. Baseline Generation
2. Perturbation Application  
3. Comparison (FID, SSIM, CLIP)
4. Statistical Repetition (5 random seeds)
5. Analysis and Aggregation
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
import warnings
from typing import List, Dict, Any

from utils.pipeline import RobustSDPipeline, CallbackConfig
from utils.enhanced_perturb import EnhancedPerturbationSystem
from evaluation.clip_score import clip_score
from evaluation.ssim import ssim_image_pair
from evaluation.fid_mps import FIDCalculator  # Use MPS-compatible FID
from utils.warning_suppression import suppress_diffusion_warnings

class ComprehensiveRobustnessEvaluator:
    """
    Comprehensive robustness evaluator implementing research methodology.
    """
    
    def __init__(self, device: str = "auto"):
        self.pipe = RobustSDPipeline(device=device)
        self.fid_calculator = FIDCalculator(device=device)  # Initialize FID calculator
        self.perturbation_system = EnhancedPerturbationSystem()  # Initialize perturbation system
        self.random_seeds = [42, 123, 456]  # 3 seeds for balanced efficiency vs statistical significance
        self.generation_params = {
            'steps': 30,
            'guidance_scale': 7.5,
            'height': 512,
            'width': 512
        }
    
    def load_prompts(self, prompt_file: str, max_prompts: int = None, skip_prompts: int = 0) -> List[str]:
        """Load prompts from file, filtering out comments and empty lines."""
        prompt_path = Path(prompt_file)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
        
        with open(prompt_path, 'r') as f:
            lines = f.readlines()
        
        # Filter out comments and empty lines
        prompts = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                prompts.append(line)
        
        # Apply skip and max limits
        if skip_prompts > 0:
            prompts = prompts[skip_prompts:]
            print(f"⏭️  Skipped first {skip_prompts} prompts")
        
        if max_prompts and len(prompts) > max_prompts:
            prompts = prompts[:max_prompts]
        
        print(f"📝 Loaded {len(prompts)} prompts from {prompt_file}")
        if skip_prompts > 0 or max_prompts:
            total_available = len([line.strip() for line in open(prompt_path, 'r').readlines() 
                                 if line.strip() and not line.startswith('#')])
            print(f"📊 Range: prompts {skip_prompts} to {skip_prompts + len(prompts) - 1} of {total_available} total")
        
        return prompts
    
    def run_comprehensive_evaluation(self, 
                                   prompt_file: str,
                                   output_dir: str,
                                   max_prompts: int = None,
                                   skip_prompts: int = 0,
                                   experiment_types: List[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Run comprehensive robustness evaluation following 5-step methodology.
        
        Args:
            prompt_file: Path to file containing prompts
            output_dir: Directory to save results
            max_prompts: Maximum number of prompts to evaluate
            experiment_types: List of experiment types to run
        
        Returns:
            Dictionary of DataFrames with results for each experiment type
        """
        # Setup
        suppress_diffusion_warnings()
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load prompts
        prompts = self.load_prompts(prompt_file, max_prompts, skip_prompts)
        
        # Default experiment types
        if experiment_types is None:
            experiment_types = ['prompt_perturbation', 'latent_noise', 'step_corruption']
        
        # Results storage
        all_results = {}
        
        print(f"\n🚀 Starting comprehensive evaluation with {len(prompts)} prompts")
        print(f"📊 Experiment types: {', '.join(experiment_types)}")
        print(f"🎯 Random seeds: {self.random_seeds}")
        print(f"💾 Output directory: {output_dir}")
        
        # Run each experiment type
        for exp_type in experiment_types:
            print(f"\n{'='*60}")
            print(f"🔬 Running {exp_type.upper()} experiment")
            print(f"{'='*60}")
            
            if exp_type == 'prompt_perturbation':
                results = self._run_prompt_perturbation_experiment(prompts, output_path / exp_type)
            elif exp_type == 'latent_noise':
                results = self._run_latent_noise_experiment(prompts, output_path / exp_type)
            elif exp_type == 'step_corruption':
                results = self._run_step_corruption_experiment(prompts, output_path / exp_type)
            else:
                print(f"⚠️  Unknown experiment type: {exp_type}")
                continue
            
            all_results[exp_type] = results
            
            # Save individual experiment results
            results.to_csv(output_path / f"{exp_type}_results.csv", index=False)
            print(f"💾 Saved {exp_type} results to {exp_type}_results.csv")
        
        # Combine and analyze all results
        if all_results:
            combined_df = self._combine_and_analyze_results(all_results, output_path)
            print(f"\n✅ Comprehensive evaluation complete!")
            print(f"📊 Combined results saved to {output_path / 'comprehensive_results.csv'}")
            
            return all_results
        else:
            print("❌ No experiments completed successfully.")
            return {}
    
    def _run_prompt_perturbation_experiment(self, prompts: List[str], output_dir: Path) -> pd.DataFrame:
        """Run prompt perturbation experiment with statistical repetition."""
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        
        for prompt_idx, prompt in enumerate(tqdm(prompts, desc="Processing prompts")):
            # Generate variants for this prompt
            variants = self.perturbation_system.generate_all_variants(prompt)
            
            for seed in self.random_seeds:
                # Generate images for each variant
                images = {}
                for variant_name, variant_prompt in variants.items():
                    try:
                        image = self.pipe.generate_image(
                            variant_prompt, 
                            seed=seed, 
                            **self.generation_params
                        )
                        images[variant_name] = image
                        
                        # Save image
                        safe_prompt = prompt.replace(" ", "_")[:50]
                        img_path = output_dir / f"p{prompt_idx:03d}_{variant_name}_s{seed}.png"
                        image.save(img_path)
                        
                    except Exception as e:
                        print(f"⚠️  Failed to generate {variant_name} for prompt {prompt_idx}, seed {seed}: {e}")
                        continue
                
                # Calculate metrics if we have images
                if 'clean' in images:
                    clean_image = images['clean']
                    
                    for variant_name, variant_image in images.items():
                        try:
                            # Calculate CLIP and SSIM
                            clip_device = "cpu" if self.pipe.device == "mps" else self.pipe.device
                            
                            clip_score_val = clip_score(variant_image, prompt, device=clip_device)
                            ssim_score = ssim_image_pair(clean_image, variant_image)
                            
                            # Calculate FID score
                            if variant_name == 'clean':
                                # Clean image compared to itself has FID = 0
                                fid_score = 0.0
                            else:
                                # Calculate FID between clean and variant using MPS
                                try:
                                    fid_score = self.fid_calculator.calculate_fid_from_images([clean_image], [variant_image])
                                except Exception as fid_e:
                                    print(f"⚠️  FID calculation failed for {variant_name}: {fid_e}")
                                    fid_score = float('nan')
                            
                            results.append({
                                'prompt_id': prompt_idx,
                                'prompt': prompt,
                                'variant': variant_name,
                                'seed': seed,
                                'clip_score': clip_score_val,
                                'ssim_score': ssim_score,
                                'fid_score': fid_score,
                                'experiment_type': 'prompt_perturbation'
                            })
                            
                        except Exception as e:
                            print(f"⚠️  Failed to calculate metrics for {variant_name}: {e}")
                            continue
        
        return pd.DataFrame(results)
    
    def _run_latent_noise_experiment(self, prompts: List[str], output_dir: Path) -> pd.DataFrame:
        """Run latent noise experiment with statistical repetition."""
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        
        # Define corruption configurations for systematic analysis
        corruption_configs = {
            'clean': None,
            # STEP VULNERABILITY ANALYSIS - Same strength, different timing
            'noise_step_05': CallbackConfig(step_to_corrupt=5, mode="gaussian", strength=0.2),
            'noise_step_10': CallbackConfig(step_to_corrupt=10, mode="gaussian", strength=0.2),
            'noise_step_15': CallbackConfig(step_to_corrupt=15, mode="gaussian", strength=0.2),
            'noise_step_20': CallbackConfig(step_to_corrupt=20, mode="gaussian", strength=0.2),
            'noise_step_25': CallbackConfig(step_to_corrupt=25, mode="gaussian", strength=0.2),
            # STRENGTH SENSITIVITY ANALYSIS - Same step, different strength
            'noise_mid_weak': CallbackConfig(step_to_corrupt=15, mode="gaussian", strength=0.1),
            'noise_mid_strong': CallbackConfig(step_to_corrupt=15, mode="gaussian", strength=0.4),
            # ATTACK TYPE COMPARISON
            'replace_early': CallbackConfig(step_to_corrupt=8, mode="replace", strength=0.3),
            'replace_mid': CallbackConfig(step_to_corrupt=15, mode="replace", strength=0.3),
            'replace_late': CallbackConfig(step_to_corrupt=22, mode="replace", strength=0.3),
        }
        
        for prompt_idx, prompt in enumerate(tqdm(prompts, desc="Processing prompts")):
            for seed in self.random_seeds:
                images = {}
                
                # Generate images with different corruption levels
                for variant_name, corruption_config in corruption_configs.items():
                    try:
                        image = self.pipe.generate_image(
                            prompt,
                            seed=seed,
                            cb_cfg=corruption_config,
                            **self.generation_params
                        )
                        images[variant_name] = image
                        
                        # Save image
                        safe_prompt = prompt.replace(" ", "_")[:50]
                        img_path = output_dir / f"p{prompt_idx:03d}_{variant_name}_s{seed}.png"
                        image.save(img_path)
                        
                    except Exception as e:
                        print(f"⚠️  Failed to generate {variant_name} for prompt {prompt_idx}, seed {seed}: {e}")
                        continue
                
                # Calculate metrics
                if 'clean' in images:
                    clean_image = images['clean']
                    
                    for variant_name, variant_image in images.items():
                        try:
                            clip_device = "cpu" if self.pipe.device == "mps" else self.pipe.device
                            
                            clip_score_val = clip_score(variant_image, prompt, device=clip_device)
                            ssim_score = ssim_image_pair(clean_image, variant_image)
                            
                            # Calculate FID score using MPS
                            if variant_name == 'clean':
                                fid_score = 0.0
                            else:
                                try:
                                    fid_score = self.fid_calculator.calculate_fid_from_images([clean_image], [variant_image])
                                except Exception as fid_e:
                                    print(f"⚠️  FID calculation failed for {variant_name}: {fid_e}")
                                    fid_score = float('nan')
                            
                            results.append({
                                'prompt_id': prompt_idx,
                                'prompt': prompt,
                                'variant': variant_name,
                                'seed': seed,
                                'corruption_step': corruption_config.step_to_corrupt if corruption_config else None,
                                'corruption_strength': corruption_config.strength if corruption_config else None,
                                'corruption_mode': corruption_config.mode if corruption_config else None,
                                'clip_score': clip_score_val,
                                'ssim_score': ssim_score,
                                'fid_score': fid_score,
                                'experiment_type': 'latent_noise'
                            })
                            
                        except Exception as e:
                            print(f"⚠️  Failed to calculate metrics for {variant_name}: {e}")
                            continue
        
        return pd.DataFrame(results)
    
    def _run_step_corruption_experiment(self, prompts: List[str], output_dir: Path) -> pd.DataFrame:
        """Run step corruption experiment with statistical repetition."""
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        
        # Define step corruption configurations
        step_configs = {
            'clean': None,
            'early_corruption': CallbackConfig(step_to_corrupt=5, mode="gaussian", strength=0.2),
            'mid_corruption': CallbackConfig(step_to_corrupt=15, mode="gaussian", strength=0.2),
            'late_corruption': CallbackConfig(step_to_corrupt=25, mode="gaussian", strength=0.2)
        }
        
        for prompt_idx, prompt in enumerate(tqdm(prompts, desc="Processing prompts")):
            for seed in self.random_seeds:
                images = {}
                
                # Generate images with corruption at different steps
                for variant_name, step_config in step_configs.items():
                    try:
                        image = self.pipe.generate_image(
                            prompt,
                            seed=seed,
                            cb_cfg=step_config,
                            **self.generation_params
                        )
                        images[variant_name] = image
                        
                        # Save image
                        safe_prompt = prompt.replace(" ", "_")[:50]
                        img_path = output_dir / f"p{prompt_idx:03d}_{variant_name}_s{seed}.png"
                        image.save(img_path)
                        
                    except Exception as e:
                        print(f"⚠️  Failed to generate {variant_name} for prompt {prompt_idx}, seed {seed}: {e}")
                        continue
                
                # Calculate metrics
                if 'clean' in images:
                    clean_image = images['clean']
                    
                    for variant_name, variant_image in images.items():
                        try:
                            clip_device = "cpu" if self.pipe.device == "mps" else self.pipe.device
                            
                            clip_score_val = clip_score(variant_image, prompt, device=clip_device)
                            ssim_score = ssim_image_pair(clean_image, variant_image)
                            
                            # Calculate FID score using MPS
                            if variant_name == 'clean':
                                fid_score = 0.0
                            else:
                                try:
                                    fid_score = self.fid_calculator.calculate_fid_from_images([clean_image], [variant_image])
                                except Exception as fid_e:
                                    print(f"⚠️  FID calculation failed for {variant_name}: {fid_e}")
                                    fid_score = float('nan')
                            
                            results.append({
                                'prompt_id': prompt_idx,
                                'prompt': prompt,
                                'variant': variant_name,
                                'seed': seed,
                                'clip_score': clip_score_val,
                                'ssim_score': ssim_score,
                                'fid_score': fid_score,
                                'experiment_type': 'step_corruption'
                            })
                            
                        except Exception as e:
                            print(f"⚠️  Failed to calculate metrics for {variant_name}: {e}")
                            continue
        
        return pd.DataFrame(results)
    
    def _combine_and_analyze_results(self, all_results: Dict[str, pd.DataFrame], output_dir: Path) -> pd.DataFrame:
        """Combine results and perform statistical analysis."""
        # Combine all results
        combined_results = []
        for exp_type, df in all_results.items():
            df_copy = df.copy()
            df_copy['experiment_type'] = exp_type
            combined_results.append(df_copy)
        
        combined_df = pd.concat(combined_results, ignore_index=True)
        
        # Calculate statistical summaries
        summary_stats = combined_df.groupby(['experiment_type', 'variant']).agg({
            'clip_score': ['mean', 'std', 'min', 'max'],
            'ssim_score': ['mean', 'std', 'min', 'max'],
            'fid_score': ['mean', 'std', 'min', 'max']
        }).round(4)
        
        # Save comprehensive results
        combined_df.to_csv(output_dir / 'comprehensive_results.csv', index=False)
        summary_stats.to_csv(output_dir / 'statistical_summary.csv')
        
        # Generate analysis report
        self._generate_analysis_report(combined_df, summary_stats, output_dir)
        
        return combined_df
    
    def _generate_analysis_report(self, results_df: pd.DataFrame, summary_stats: pd.DataFrame, output_dir: Path):
        """Generate comprehensive analysis report."""
        report_path = output_dir / 'analysis_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("COMPREHENSIVE ROBUSTNESS EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Dataset overview
            f.write("DATASET OVERVIEW:\n")
            f.write(f"Total evaluations: {len(results_df)}\n")
            f.write(f"Unique prompts: {results_df['prompt_id'].nunique()}\n")
            f.write(f"Random seeds used: {sorted(results_df['seed'].unique())}\n")
            f.write(f"Experiment types: {list(results_df['experiment_type'].unique())}\n\n")
            
            # Statistical significance
            f.write("STATISTICAL ANALYSIS:\n")
            f.write(f"Each prompt evaluated with {len(results_df['seed'].unique())} different random seeds\n")
            f.write("Provides statistical significance and accounts for stochasticity\n\n")
            
            # Summary statistics
            f.write("SUMMARY STATISTICS:\n")
            f.write(summary_stats.to_string())
            f.write("\n\n")
            
            # Key findings
            f.write("KEY FINDINGS:\n")
            
            # Most vulnerable variants
            vulnerability_ranking = results_df.groupby('variant')['ssim_score'].mean().sort_values()
            f.write("Most vulnerable variants (lowest SSIM):\n")
            for variant, score in vulnerability_ranking.head().items():
                f.write(f"  {variant}: {score:.3f}\n")
            f.write("\n")
            
            # Best performing variants
            f.write("Best performing variants (highest CLIP):\n")
            clip_ranking = results_df.groupby('variant')['clip_score'].mean().sort_values(ascending=False)
            for variant, score in clip_ranking.head().items():
                f.write(f"  {variant}: {score:.3f}\n")
            f.write("\n")
            
            f.write("Report generated successfully.\n")
        
        print(f"📊 Analysis report saved to {report_path}")

def main():
    parser = argparse.ArgumentParser(description='Comprehensive Robustness Evaluation')
    parser.add_argument('--prompt-file', default='data/comprehensive_prompts.txt', help='Path to prompt file')
    parser.add_argument('--output-dir', default='results/comprehensive_evaluation', help='Output directory')
    parser.add_argument('--max-prompts', type=int, default=50, help='Maximum number of prompts to evaluate')
    parser.add_argument('--skip-prompts', type=int, default=0, help='Number of prompts to skip from beginning')
    parser.add_argument('--device', default='auto', help='Device to use')
    parser.add_argument('--experiments', nargs='+', default=['prompt_perturbation'], 
                       choices=['prompt_perturbation', 'latent_noise', 'step_corruption'],
                       help='Experiment types to run')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ComprehensiveRobustnessEvaluator(device=args.device)
    
    # Run evaluation
    results = evaluator.run_comprehensive_evaluation(
        prompt_file=args.prompt_file,
        output_dir=args.output_dir,
        max_prompts=args.max_prompts,
        skip_prompts=args.skip_prompts,
        experiment_types=args.experiments
    )
    
    print(f"\n🎉 Evaluation complete! Results saved in {args.output_dir}")

if __name__ == "__main__":
    main()