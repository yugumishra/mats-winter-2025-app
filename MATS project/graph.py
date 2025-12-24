import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob

# Setup directories
DATA_DIR = "./experiment_data"
OUTPUT_DIR = "./visualizations"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

def generate_graphs_from_csv():
    # Find all CSV files in the data directory
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {DATA_DIR}. Please run the experiment script first.")
        return

    for file_path in csv_files:
        word_pair = os.path.basename(file_path).replace(".csv", "")
        print(f"Processing {word_pair}...")
        
        # Load data
        df = pd.read_csv(file_path)
        
        if df.empty:
            continue

        # --- 1. Scatter Plot (Induction Strength over Time) ---
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(
            df['typo_percentage'], 
            df['logit_diff'], 
            c=df['instance_index'], 
            cmap='viridis', 
            alpha=0.6,
            edgecolors='w',
            linewidth=0.5
        )
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        plt.colorbar(scatter, label='Instance Index (Time in Prompt)')
        plt.xlabel('Typo Percentage in Context (%)')
        plt.ylabel('Logit Difference (Typo - Correct)')
        plt.title(f'Induction Competition: {word_pair}\n(Purple = Early in Text, Yellow = Late in Text)')
        plt.grid(True, alpha=0.3)
        
        scatter_path = os.path.join(OUTPUT_DIR, f"{word_pair}_scatter.png")
        plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
        plt.close()

        # --- 2. Heatmap (The Threshold Landscape) ---
        # We bin the data to create a smooth heatmap
        plt.figure(figsize=(12, 8))
        
        # Create bins for percentage and instance index
        # This handles cases where we have multiple trials per point
        df['pct_bin'] = pd.cut(df['typo_percentage'], bins=10, labels=False) * 10
        df['idx_bin'] = pd.cut(df['instance_index'], bins=10, labels=False)
        
        # Pivot for heatmap: Mean logit diff per bin
        pivot_table = df.pivot_table(
            values='logit_diff', 
            index='instance_index', # Using raw index for vertical detail
            columns='pct_bin', 
            aggfunc='mean'
        )

        sns.heatmap(
            pivot_table, 
            cmap='coolwarm', 
            center=0, 
            cbar_kws={'label': 'Logit Difference (Red=Typo Wins)'}
        )
        
        plt.title(f'Threshold Heatmap: {word_pair}')
        plt.xlabel('Binned Typo Percentage (%)')
        plt.ylabel('Instance Index (Progress through Subsequences)')
        
        heatmap_path = os.path.join(OUTPUT_DIR, f"{word_pair}_heatmap.png")
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved: {scatter_path}")
        print(f"  Saved: {heatmap_path}")

if __name__ == "__main__":
    generate_graphs_from_csv()