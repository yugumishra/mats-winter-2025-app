import pandas as pd
import numpy as np

# Load your results
file_path = "head_patching_results_master.csv"
df = pd.read_csv(file_path)

# 1. Define the Thresholds
# We use a lower threshold (1.5) to catch 'loose' but consistent signals
Z_THRESHOLD = 1.5 

def analyze_universal_heads(df):
    # Group by Layer and Head
    stats = df.groupby(['layer', 'head']).agg(
        avg_z=('z_score', 'mean'),
        std_z=('z_score', 'std'),
        # Count how many words this head was 'active' for
        freq_active=('z_score', lambda x: (x.abs() > Z_THRESHOLD).sum()),
        # Check directionality: what % of words have the same sign as the average?
        consistency=('z_score', lambda x: (np.sign(x) == np.sign(x.mean())).mean())
    ).reset_index()

    # 2. Calculate "Matchingness"
    # A high score means the head is frequently active AND always pushes in the same direction
    # We multiply frequency by consistency to penalize heads that flip-flop
    num_words = df['word'].nunique()
    stats['freq_pct'] = stats['freq_active'] / num_words
    stats['matchingness'] = stats['freq_pct'] * stats['consistency']

    # 3. Sort by matchingness
    stats = stats.sort_values(by='matchingness', ascending=False)
    
    return stats

# Run the analysis
rankings = analyze_universal_heads(df)

# Filter for the top performers to make it readable
top_heads = rankings.head(20)

print("Top 20 'Universal' Heads identified:")
print(top_heads[['layer', 'head', 'avg_z', 'freq_pct', 'matchingness']])

# Save to CSV for later
rankings.to_csv("universal_head_rankings.csv", index=False)