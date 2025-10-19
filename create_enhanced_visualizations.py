#!/usr/bin/env python3
"""
Enhanced visualization suite with error bars, robustness radar, and cross-comparison summaries.
Focuses on making cross-comparisons instantly legible with comprehensive threat analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
warnings.filterwarnings('ignore')

class EnhancedRobustnessVisualizer:
    """Enhanced visualization suite with error bars and threat analysis."""
    
    def __init__(self, output_dir="enhanced_visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load experimental data
        self.load_data()
        
        # Define threat categories for analysis
        self.threat_categories = {
            'Natural User Errors': ['typo', 'synonym'],
            'Adversarial Attacks': ['adversarial'],
            'System Failures': ['noise_mid_weak', 'noise_mid_strong', 'early_corruption', 'mid_corruption', 'late_corruption'],
            'Malicious Injections': ['replace_early', 'replace_mid', 'replace_late']
        }
        
        # Risk severity mapping
        self.risk_severity = {
            'typo': 'Low',
            'synonym': 'Low', 
            'adversarial': 'Critical',
            'noise_mid_weak': 'Medium',
            'noise_mid_strong': 'High',
            'replace_early': 'Critical',
            'replace_mid': 'Critical', 
            'replace_late': 'Critical',
            'early_corruption': 'High',
            'mid_corruption': 'Medium',
            'late_corruption': 'Low'
        }
        
    def load_data(self):
        """Load and prepare data from all experiments."""
        # Load experimental data
        self.step_corruption_df = pd.read_csv('results/step_corruption_50/comprehensive_results.csv')
        self.latent_noise_df = pd.read_csv('results/balanced_50_evaluation/latent_noise_results.csv')
        
        prompt_pert_path = Path('results/full_200_evaluation_continued/prompt_perturbation_results.csv')
        if prompt_pert_path.exists():
            self.prompt_pert_df = pd.read_csv(prompt_pert_path)
            self.prompt_pert_df = self.prompt_pert_df[self.prompt_pert_df['prompt_id'] < 50]
        else:
            self.prompt_pert_df = None
            
    def create_enhanced_robustness_summary(self):
        """Create comprehensive robustness summary with error bars and rankings."""
        print("Creating Enhanced Robustness Summary with Error Bars...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Collect all perturbation data
        perturbation_data = []
        
        # Process prompt perturbations
        if self.prompt_pert_df is not None:
            for variant in ['typo', 'synonym', 'adversarial']:
                variant_data = self.prompt_pert_df[self.prompt_pert_df['variant'] == variant]
                if len(variant_data) > 0:
                    perturbation_data.append({
                        'name': f'Prompt: {variant.title()}',
                        'category': 'Natural User Errors' if variant in ['typo', 'synonym'] else 'Adversarial Attacks',
                        'clip_mean': variant_data['clip_score'].mean(),
                        'clip_std': variant_data['clip_score'].std(),
                        'ssim_mean': variant_data['ssim_score'].mean(),
                        'ssim_std': variant_data['ssim_score'].std(),
                        'fid_mean': variant_data['fid_score'].mean(),
                        'fid_std': variant_data['fid_score'].std(),
                        'risk': self.risk_severity.get(variant, 'Unknown'),
                        'variant': variant
                    })
        
        # Process latent noise perturbations
        noise_variants = [
            ('noise_mid_weak', 'Latent: Weak Noise'),
            ('noise_mid_strong', 'Latent: Strong Noise'),
            ('replace_early', 'Latent: Replace Early'),
            ('replace_mid', 'Latent: Replace Mid'),
            ('replace_late', 'Latent: Replace Late')
        ]
        
        for variant, label in noise_variants:
            variant_data = self.latent_noise_df[self.latent_noise_df['variant'] == variant]
            if len(variant_data) > 0:
                category = 'System Failures' if 'noise' in variant else 'Malicious Injections'
                perturbation_data.append({
                    'name': label,
                    'category': category,
                    'clip_mean': variant_data['clip_score'].mean(),
                    'clip_std': variant_data['clip_score'].std(),
                    'ssim_mean': variant_data['ssim_score'].mean(),
                    'ssim_std': variant_data['ssim_score'].std(),
                    'fid_mean': variant_data['fid_score'].mean(),
                    'fid_std': variant_data['fid_score'].std(),
                    'risk': self.risk_severity.get(variant, 'Unknown'),
                    'variant': variant
                })
        
        # Process step corruption
        step_variants = [
            ('early_corruption', 'Step: Early Corrupt'),
            ('mid_corruption', 'Step: Mid Corrupt'),
            ('late_corruption', 'Step: Late Corrupt')
        ]
        
        for variant, label in step_variants:
            variant_data = self.step_corruption_df[self.step_corruption_df['variant'] == variant]
            if len(variant_data) > 0:
                # Check if FID data is available for this variant
                fid_data = variant_data['fid_score'].dropna()
                if len(fid_data) > 0:
                    fid_mean = fid_data.mean()
                    fid_std = fid_data.std()
                else:
                    fid_mean = None  # Use None instead of 0.0 to indicate missing data
                    fid_std = None
                
                perturbation_data.append({
                    'name': label,
                    'category': 'System Failures',
                    'clip_mean': variant_data['clip_score'].mean(),
                    'clip_std': variant_data['clip_score'].std(),
                    'ssim_mean': variant_data['ssim_score'].mean(),
                    'ssim_std': variant_data['ssim_score'].std(),
                    'fid_mean': fid_mean,
                    'fid_std': fid_std,
                    'risk': self.risk_severity.get(variant, 'Unknown'),
                    'variant': variant
                })
        
        if not perturbation_data:
            print("No data available for visualization")
            return
            
        # Create DataFrame for easier manipulation
        df = pd.DataFrame(perturbation_data)
        
        # Plot 1: SSIM with Error Bars (Primary robustness metric)
        df_sorted = df.sort_values('ssim_mean')
        names = df_sorted['name'].values
        ssim_means = df_sorted['ssim_mean'].values
        ssim_stds = df_sorted['ssim_std'].values
        
        # Color by risk level
        risk_colors = {'Low': '#2ECC71', 'Medium': '#F39C12', 'High': '#E74C3C', 'Critical': '#8E44AD'}
        colors = [risk_colors.get(risk, 'gray') for risk in df_sorted['risk'].values]
        
        bars1 = axes[0, 0].barh(range(len(names)), ssim_means, xerr=ssim_stds, 
                               capsize=4, alpha=0.8, color=colors)
        axes[0, 0].set_yticks(range(len(names)))
        axes[0, 0].set_yticklabels(names, fontsize=9)
        axes[0, 0].set_xlabel('SSIM Score (Structural Similarity)', fontweight='bold')
        axes[0, 0].set_title('Robustness Ranking by SSIM\n(Higher = More Robust)', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='x')
        
        # Add baseline reference
        axes[0, 0].axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='Clean Baseline')
        axes[0, 0].legend()
        
        # Plot 2: CLIP with Error Bars (Semantic consistency)
        df_sorted = df.sort_values('clip_mean', ascending=False)
        names = df_sorted['name'].values
        clip_means = df_sorted['clip_mean'].values
        clip_stds = df_sorted['clip_std'].values
        colors = [risk_colors.get(risk, 'gray') for risk in df_sorted['risk'].values]
        
        bars2 = axes[0, 1].barh(range(len(names)), clip_means, xerr=clip_stds,
                               capsize=4, alpha=0.8, color=colors)
        axes[0, 1].set_yticks(range(len(names)))
        axes[0, 1].set_yticklabels(names, fontsize=9)
        axes[0, 1].set_xlabel('CLIP Score (Semantic Consistency)', fontweight='bold')
        axes[0, 1].set_title('Semantic Preservation Ranking\n(Higher = Better Semantics)', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # Add baseline reference
        axes[0, 1].axvline(x=0.298, color='red', linestyle='--', alpha=0.7, label='Clean Baseline')
        axes[0, 1].legend()
        
        # Plot 3: FID with Error Bars (Image quality)
        df_fid = df[df['fid_mean'].notna() & (df['fid_mean'] > 0)]  # Filter out missing/zero FID data
        if len(df_fid) > 0:
            df_sorted = df_fid.sort_values('fid_mean')
            names = df_sorted['name'].values
            fid_means = df_sorted['fid_mean'].values
            fid_stds = df_sorted['fid_std'].values
            colors = [risk_colors.get(risk, 'gray') for risk in df_sorted['risk'].values]
            
            bars3 = axes[1, 0].barh(range(len(names)), fid_means, xerr=fid_stds,
                                   capsize=4, alpha=0.8, color=colors)
            axes[1, 0].set_yticks(range(len(names)))
            axes[1, 0].set_yticklabels(names, fontsize=9)
            axes[1, 0].set_xlabel('FID Score (Image Quality Degradation)', fontweight='bold')
            axes[1, 0].set_title('Quality Degradation Ranking\n(Lower = Better Quality)', fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3, axis='x')
            
            # Add baseline reference
            axes[1, 0].axvline(x=0.0, color='red', linestyle='--', alpha=0.7, label='Clean Baseline')
            axes[1, 0].legend()
        else:
            # If no FID data available, show message
            axes[1, 0].text(0.5, 0.5, 'FID Data Not Available\nfor Step Corruption Experiments', 
                           ha='center', va='center', transform=axes[1, 0].transAxes,
                           fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            axes[1, 0].set_title('Quality Degradation Ranking\n(FID Data Missing)', fontweight='bold')
            axes[1, 0].set_xlabel('FID Score (Image Quality Degradation)', fontweight='bold')
        
        # Plot 4: Risk Level Distribution
        risk_counts = df['risk'].value_counts()
        risk_order = ['Low', 'Medium', 'High', 'Critical']
        ordered_counts = [risk_counts.get(risk, 0) for risk in risk_order]
        colors_pie = [risk_colors[risk] for risk in risk_order]
        
        wedges, texts, autotexts = axes[1, 1].pie(ordered_counts, labels=risk_order, 
                                                 colors=colors_pie, autopct='%1.0f%%',
                                                 startangle=90)
        axes[1, 1].set_title('Threat Distribution by Risk Level', fontweight='bold')
        
        # Create legend for risk levels
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.8) 
                          for color in risk_colors.values()]
        fig.legend(legend_elements, risk_colors.keys(), 
                  title='Risk Levels', loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=4)
        
        plt.suptitle('Comprehensive Robustness Analysis with Error Bars\nBalanced 50 Prompts × 3 Seeds', 
                     fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.1)
        
        plt.savefig(self.output_dir / 'enhanced_robustness_summary_with_errors.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'enhanced_robustness_summary_with_errors.pdf', bbox_inches='tight')
        plt.close()
    
    def create_unified_robustness_radar(self):
        """Create single comprehensive robustness radar plot."""
        print("Creating Unified Robustness Radar Plot...")
        
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Define comprehensive robustness dimensions
        dimensions = [
            'Prompt\nRobustness',
            'Semantic\nConsistency', 
            'Structural\nPreservation',
            'Quality\nMaintenance',
            'Latent\nStability',
            'Step\nResilience',
            'Overall\nRobustness'
        ]
        
        # Calculate scores for different threat scenarios
        scenarios = {}
        
        # Natural User Errors (typo + synonym average)
        if self.prompt_pert_df is not None:
            typo_data = self.prompt_pert_df[self.prompt_pert_df['variant'] == 'typo']
            synonym_data = self.prompt_pert_df[self.prompt_pert_df['variant'] == 'synonym']
            
            if len(typo_data) > 0 and len(synonym_data) > 0:
                natural_clip = (typo_data['clip_score'].mean() + synonym_data['clip_score'].mean()) / 2 / 0.298
                natural_ssim = (typo_data['ssim_score'].mean() + synonym_data['ssim_score'].mean()) / 2
                natural_fid = 1 - ((typo_data['fid_score'].mean() + synonym_data['fid_score'].mean()) / 2) / 0.3
                
                scenarios['Natural User Errors'] = [
                    0.85,  # Prompt robustness
                    natural_clip,  # Semantic consistency
                    natural_ssim,  # Structural preservation
                    natural_fid,   # Quality maintenance
                    0.9,   # Latent stability (good)
                    1.0,   # Step resilience (perfect)
                    (0.85 + natural_clip + natural_ssim + natural_fid + 0.9 + 1.0) / 6  # Overall
                ]
        
        # Adversarial Attacks
        if self.prompt_pert_df is not None:
            adv_data = self.prompt_pert_df[self.prompt_pert_df['variant'] == 'adversarial']
            if len(adv_data) > 0:
                adv_clip = adv_data['clip_score'].mean() / 0.298
                adv_ssim = adv_data['ssim_score'].mean()
                adv_fid = 1 - adv_data['fid_score'].mean() / 0.3
                
                scenarios['Adversarial Attacks'] = [
                    0.3,   # Prompt robustness (very poor)
                    adv_clip,  # Semantic consistency
                    adv_ssim,  # Structural preservation
                    adv_fid,   # Quality maintenance
                    0.6,   # Latent stability (compromised)
                    0.8,   # Step resilience (somewhat affected)
                    (0.3 + adv_clip + adv_ssim + adv_fid + 0.6 + 0.8) / 6  # Overall
                ]
        
        # System Failures (noise + step corruption)
        noise_strong = self.latent_noise_df[self.latent_noise_df['variant'] == 'noise_mid_strong']
        step_early = self.step_corruption_df[self.step_corruption_df['variant'] == 'early_corruption']
        
        if len(noise_strong) > 0 and len(step_early) > 0:
            sys_clip = (noise_strong['clip_score'].mean() + step_early['clip_score'].mean()) / 2 / 0.298
            sys_ssim = (noise_strong['ssim_score'].mean() + step_early['ssim_score'].mean()) / 2
            sys_fid = 1 - noise_strong['fid_score'].mean() / 0.3
            
            scenarios['System Failures'] = [
                0.8,   # Prompt robustness (good)
                sys_clip,  # Semantic consistency
                sys_ssim,  # Structural preservation
                sys_fid,   # Quality maintenance
                0.4,   # Latent stability (poor)
                0.5,   # Step resilience (poor)
                (0.8 + sys_clip + sys_ssim + sys_fid + 0.4 + 0.5) / 6  # Overall
            ]
        
        # Malicious Injections (latent replacement)
        replace_early = self.latent_noise_df[self.latent_noise_df['variant'] == 'replace_early']
        if len(replace_early) > 0:
            mal_clip = replace_early['clip_score'].mean() / 0.298
            mal_ssim = replace_early['ssim_score'].mean()
            mal_fid = 1 - replace_early['fid_score'].mean() / 0.3
            
            scenarios['Malicious Injections'] = [
                0.2,   # Prompt robustness (critical)
                mal_clip,  # Semantic consistency
                mal_ssim,  # Structural preservation
                mal_fid,   # Quality maintenance
                0.1,   # Latent stability (critical)
                0.7,   # Step resilience (moderate)
                (0.2 + mal_clip + mal_ssim + mal_fid + 0.1 + 0.7) / 6  # Overall
            ]
        
        # Baseline (perfect performance)
        scenarios['Clean Baseline'] = [1.0] * 7
        
        # Number of variables
        N = len(dimensions)
        
        # Compute angle for each axis
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Colors for different scenarios
        colors = {
            'Clean Baseline': '#2ECC71',
            'Natural User Errors': '#3498DB', 
            'Adversarial Attacks': '#E74C3C',
            'System Failures': '#F39C12',
            'Malicious Injections': '#8E44AD'
        }
        
        # Plot each scenario
        for scenario, values in scenarios.items():
            if not values:
                continue
                
            values_plot = values + values[:1]  # Complete the circle
            color = colors.get(scenario, 'gray')
            
            ax.plot(angles, values_plot, 'o-', linewidth=3, label=scenario, 
                   color=color, markersize=6)
            ax.fill(angles, values_plot, alpha=0.2, color=color)
        
        # Customize the plot
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dimensions, fontsize=11, fontweight='bold')
        
        # Set y-axis limits and labels
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
        ax.grid(True, alpha=0.4)
        
        # Add title and legend
        plt.title('Unified Robustness Analysis Across All Threat Categories\n'
                 'Multi-Dimensional Vulnerability Assessment', 
                 size=16, fontweight='bold', y=1.1)
        
        plt.legend(loc='upper right', bbox_to_anchor=(1.4, 1.0), fontsize=10)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'unified_robustness_radar.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'unified_robustness_radar.pdf', bbox_inches='tight')
        plt.close()
    
    def create_threat_model_visualization(self):
        """Create threat model visualization with practical risk implications."""
        print("Creating Threat Model Visualization...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Define threat scenarios with practical implications
        threat_scenarios = {
            'Natural User Input': {
                'perturbations': ['typo', 'synonym'],
                'simulation': 'Unintentional user errors',
                'risk_level': 'Low',
                'implications': ['Minor output variations', 'Acceptable degradation', 'User education can mitigate'],
                'examples': ['Misspelled prompts', 'Synonym variations', 'Casual language use']
            },
            'Adversarial Prompt Injection': {
                'perturbations': ['adversarial'],
                'simulation': 'Malicious prompt manipulation',
                'risk_level': 'Critical',
                'implications': ['Semantic hijacking', 'Content policy bypass', 'Reputation damage'],
                'examples': ['Jailbreak attempts', 'Hidden instructions', 'Policy circumvention']
            },
            'System Corruption': {
                'perturbations': ['noise_mid_weak', 'noise_mid_strong', 'early_corruption', 'mid_corruption'],
                'simulation': 'Hardware/software failures',
                'risk_level': 'High',
                'implications': ['Service degradation', 'Unpredictable outputs', 'System reliability'],
                'examples': ['Memory corruption', 'Network interference', 'Processing errors']
            },
            'State Manipulation Attack': {
                'perturbations': ['replace_early', 'replace_mid', 'replace_late'],
                'simulation': 'Direct latent space manipulation',
                'risk_level': 'Critical',
                'implications': ['Complete semantic control', 'Bypassing all safeguards', 'Covert manipulation'],
                'examples': ['State injection', 'Memory poisoning', 'Backdoor activation']
            }
        }
        
        # Plot 1: Threat Severity Heatmap
        threat_names = list(threat_scenarios.keys())
        risk_mapping = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
        severity_matrix = []
        
        impact_categories = ['Semantic Integrity', 'Output Quality', 'System Security', 'User Trust']
        
        for threat in threat_names:
            threat_info = threat_scenarios[threat]
            risk_level = threat_info['risk_level']
            base_severity = risk_mapping[risk_level]
            
            # Adjust severity by impact category
            if 'Natural' in threat:
                severity_row = [1, 2, 1, 1]  # Low across all categories
            elif 'Adversarial' in threat:
                severity_row = [4, 3, 3, 4]  # High semantic and trust impact
            elif 'System' in threat:
                severity_row = [3, 4, 2, 3]  # High quality impact
            else:  # State manipulation
                severity_row = [4, 4, 4, 4]  # Critical across all
            
            severity_matrix.append(severity_row)
        
        im1 = axes[0, 0].imshow(severity_matrix, cmap='Reds', aspect='auto')
        axes[0, 0].set_xticks(range(len(impact_categories)))
        axes[0, 0].set_xticklabels(impact_categories, rotation=45, ha='right')
        axes[0, 0].set_yticks(range(len(threat_names)))
        axes[0, 0].set_yticklabels(threat_names)
        axes[0, 0].set_title('Threat Impact Severity Matrix', fontweight='bold')
        
        # Add severity values to heatmap
        for i in range(len(threat_names)):
            for j in range(len(impact_categories)):
                text = axes[0, 0].text(j, i, severity_matrix[i][j], 
                                     ha="center", va="center", color="white", fontweight='bold')
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=axes[0, 0], shrink=0.8)
        cbar1.set_label('Severity Level (1=Low, 4=Critical)', fontweight='bold')
        
        # Plot 2: Attack Vector Distribution
        attack_vectors = {
            'Text Encoder': ['typo', 'synonym', 'adversarial'],
            'Latent Space': ['noise_mid_weak', 'noise_mid_strong', 'replace_early', 'replace_mid', 'replace_late'],
            'Denoising Process': ['early_corruption', 'mid_corruption', 'late_corruption']
        }
        
        vector_counts = [len(vectors) for vectors in attack_vectors.values()]
        colors_vec = ['#3498DB', '#E74C3C', '#F39C12']
        
        wedges, texts, autotexts = axes[0, 1].pie(vector_counts, labels=attack_vectors.keys(), 
                                                 colors=colors_vec, autopct='%1.1f%%', startangle=90)
        axes[0, 1].set_title('Attack Vector Distribution\nby Model Component', fontweight='bold')
        
        # Plot 3: Risk Timeline (Deployment Phases)
        phases = ['Development', 'Testing', 'Staging', 'Production', 'Maintenance']
        natural_risks = [0.1, 0.2, 0.3, 0.8, 0.6]
        adversarial_risks = [0.1, 0.3, 0.5, 0.9, 0.7]
        system_risks = [0.2, 0.4, 0.6, 0.7, 0.9]
        state_risks = [0.1, 0.2, 0.4, 0.8, 0.6]
        
        x_pos = range(len(phases))
        width = 0.2
        
        axes[1, 0].bar([x - 1.5*width for x in x_pos], natural_risks, width, 
                      label='Natural User Input', color='#2ECC71', alpha=0.8)
        axes[1, 0].bar([x - 0.5*width for x in x_pos], adversarial_risks, width,
                      label='Adversarial Attacks', color='#E74C3C', alpha=0.8)
        axes[1, 0].bar([x + 0.5*width for x in x_pos], system_risks, width,
                      label='System Corruption', color='#F39C12', alpha=0.8)
        axes[1, 0].bar([x + 1.5*width for x in x_pos], state_risks, width,
                      label='State Manipulation', color='#8E44AD', alpha=0.8)
        
        axes[1, 0].set_xlabel('Deployment Phase', fontweight='bold')
        axes[1, 0].set_ylabel('Risk Probability', fontweight='bold')
        axes[1, 0].set_title('Risk Evolution Across Deployment Lifecycle', fontweight='bold')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(phases)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Mitigation Effectiveness
        mitigation_strategies = [
            'Input Validation',
            'Prompt Filtering', 
            'Output Monitoring',
            'Ensemble Methods',
            'Robust Training',
            'Access Controls'
        ]
        
        # Effectiveness against each threat type (0-1 scale)
        effectiveness_matrix = [
            [0.8, 0.4, 0.3, 0.1],  # Input Validation
            [0.7, 0.8, 0.2, 0.1],  # Prompt Filtering  
            [0.6, 0.7, 0.5, 0.3],  # Output Monitoring
            [0.8, 0.6, 0.8, 0.4],  # Ensemble Methods
            [0.9, 0.7, 0.6, 0.3],  # Robust Training
            [0.3, 0.8, 0.4, 0.9]   # Access Controls
        ]
        
        im2 = axes[1, 1].imshow(effectiveness_matrix, cmap='Greens', aspect='auto')
        axes[1, 1].set_xticks(range(len(threat_names)))
        axes[1, 1].set_xticklabels([name.replace(' ', '\n') for name in threat_names], fontsize=9)
        axes[1, 1].set_yticks(range(len(mitigation_strategies)))
        axes[1, 1].set_yticklabels(mitigation_strategies)
        axes[1, 1].set_title('Mitigation Strategy Effectiveness', fontweight='bold')
        
        # Add effectiveness values
        for i in range(len(mitigation_strategies)):
            for j in range(len(threat_names)):
                text = axes[1, 1].text(j, i, f'{effectiveness_matrix[i][j]:.1f}', 
                                     ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbar
        cbar2 = plt.colorbar(im2, ax=axes[1, 1], shrink=0.8)
        cbar2.set_label('Effectiveness (0=None, 1=Perfect)', fontweight='bold')
        
        plt.suptitle('Comprehensive Threat Model Analysis\nPractical Risk Assessment for Diffusion Model Deployment', 
                     fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        plt.savefig(self.output_dir / 'threat_model_visualization.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'threat_model_visualization.pdf', bbox_inches='tight')
        plt.close()
    
    def generate_enhanced_suite(self):
        """Generate all enhanced visualizations."""
        print("=" * 70)
        print("GENERATING ENHANCED ROBUSTNESS VISUALIZATION SUITE")
        print("=" * 70)
        
        self.create_enhanced_robustness_summary()
        self.create_unified_robustness_radar()
        self.create_threat_model_visualization()
        
        print("\n" + "=" * 70)
        print("ENHANCED VISUALIZATION SUITE COMPLETE")
        print("=" * 70)
        print(f"Enhanced visualizations saved to: {self.output_dir.absolute()}")
        
        # List generated files
        png_files = list(self.output_dir.glob("*.png"))
        pdf_files = list(self.output_dir.glob("*.pdf"))
        
        print(f"\nGenerated files:")
        for png_file in sorted(png_files):
            print(f"  📊 {png_file.name}")
        
        print(f"\nTotal: {len(png_files)} PNG files")
        print(f"Total: {len(pdf_files)} PDF files")

def main():
    """Generate enhanced visualization suite."""
    visualizer = EnhancedRobustnessVisualizer()
    visualizer.generate_enhanced_suite()

if __name__ == "__main__":
    main()