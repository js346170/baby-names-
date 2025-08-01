import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu
import os

# Create output directory if it doesn't exist
output_dir = r"D:\baby_name_charts"
os.makedirs(output_dir, exist_ok=True)

# Load the dataset
baby = pd.read_csv(r"D:\Excel Files\NationalNames.csv")

# 1. Basic Data Exploration
baby.head().to_csv(os.path.join(output_dir, "baby_names_head.csv"))

# 2. Popular Names in 2014
baby_2014 = baby[baby['Year'] == 2014]
top_7_2014 = baby_2014.sort_values('Count', ascending=False).head(7)
top_7_2014.to_csv(os.path.join(output_dir, "top_7_names_2014.csv"))

plt.figure(figsize=(10, 6))
top_7_2014.plot(x='Name', y='Count', kind='bar', title='Top 7 Baby Names in 2014')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "top_7_names_2014.png"))
plt.close()

# 3. Popularity Trend for "Luna"
luna_data = baby[(baby['Name'] == 'Luna') & (baby['Gender'] == 'F')][['Year', 'Count']]
luna_trend = luna_data.sort_values('Year')
luna_trend.to_csv(os.path.join(output_dir, "luna_trend.csv"))

plt.figure(figsize=(10, 6))
luna_trend.plot(x='Year', y='Count', title='Popularity of the Name "Luna"')
plt.xlabel('Year')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "luna_trend.png"))
plt.close()

# 4. Popularity Trend for "Joseph"
joseph_data = baby[(baby['Name'] == 'Joseph') & (baby['Gender'] == 'M')]
joseph_trend = joseph_data.groupby('Year')['Count'].sum().reset_index()
joseph_trend.to_csv(os.path.join(output_dir, "joseph_trend.csv"))

plt.figure(figsize=(12, 6))
plt.plot(joseph_trend['Year'], joseph_trend['Count'], color='blue', linewidth=2.5, marker='o')
plt.title('Popularity of the Name "Joseph" Over Time', fontsize=16)
plt.xlabel('Year', fontsize=14)
plt.ylabel('Number of Births', fontsize=14)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "joseph_trend.png"))
plt.close()

# 5. Total Births by Year
total_births = baby.groupby('Year')['Count'].sum()
total_births.to_csv(os.path.join(output_dir, "total_births_by_year.csv"))

# 6. Interactive Total Births Chart
counts_by_year = baby.groupby('Year')['Count'].sum().reset_index()
fig = px.line(counts_by_year, x='Year', y='Count', width=350, height=250)
fig.write_html(os.path.join(output_dir, "total_births_interactive.html"))

# 7. Name Diversity Metrics
def calculate_diversity(df):
    yearly_metrics = []
    for year, group in df.groupby('Year'):
        total_births = group['Count'].sum()
        proportions = group['Count'] / total_births
        
        # Shannon Entropy
        entropy = -np.sum(proportions * np.log(proportions))
        
        # Herfindahl Index
        hhi = np.sum(proportions**2) * 10000
        
        # Top 10 share
        top10_share = group.nlargest(10, 'Count')['Count'].sum() / total_births * 100
        
        yearly_metrics.append({
            'Year': year,
            'Entropy': entropy,
            'HHI': hhi,
            'Top10_Share': top10_share,
            'Unique_Names': len(group)
        })
    
    return pd.DataFrame(yearly_metrics)

diversity_df = calculate_diversity(baby)
diversity_df.to_csv(os.path.join(output_dir, "name_diversity_metrics.csv"))

# 8. Diversity Metrics Plots
plt.figure(figsize=(12, 8))
plt.subplot(3, 1, 1)
plt.plot(diversity_df['Year'], diversity_df['Entropy'])
plt.title('Name Diversity (Entropy) Over Time')

plt.subplot(3, 1, 2)
plt.plot(diversity_df['Year'], diversity_df['HHI'])
plt.title('Name Concentration (HHI) Over Time')

plt.subplot(3, 1, 3)
plt.plot(diversity_df['Year'], diversity_df['Top10_Share'])
plt.title('Top 10 Names Market Share (%)')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "diversity_metrics.png"))
plt.close()

# 9. Statistical Test for Diversity Change
mid_year = diversity_df['Year'].median()
early = diversity_df[diversity_df['Year'] <= mid_year]['Entropy']
late = diversity_df[diversity_df['Year'] > mid_year]['Entropy']

u_stat, p_value = stats.mannwhitneyu(early, late)
with open(os.path.join(output_dir, "statistical_test_results.txt"), 'w') as f:
    f.write(f"U-statistic: {u_stat}, p-value: {p_value}\n")

# 10. Effect Size Calculation
u_stat, p = mannwhitneyu(early, late)
n1, n2 = len(early), len(late)
effect_size = 1 - (2 * u_stat) / (n1 * n2)
with open(os.path.join(output_dir, "statistical_test_results.txt"), 'a') as f:
    f.write(f"Effect size (r): {effect_size:.3f}\n")

# 11. Boxplot of Entropy by Period
plt.figure(figsize=(10, 6))
sns.boxplot(x='Period', y='Entropy', data=pd.DataFrame({
    'Period': ['Early']*len(early) + ['Late']*len(late),
    'Entropy': list(early) + list(late)
}))
plt.title(f"Name Diversity Shift (r = {effect_size:.3f})")
plt.savefig(os.path.join(output_dir, "entropy_boxplot.png"))
plt.close()

# 12. Unique Names Over Time
unique_names_by_year = baby.groupby('Year')['Name'].nunique()
unique_names_by_year.to_csv(os.path.join(output_dir, "unique_names_by_year.csv"))

plt.figure(figsize=(12, 6))
unique_names_by_year.plot(kind='line', color='steelblue', linewidth=2)
plt.title('Number of Unique Baby Names Over Time', pad=20)
plt.xlabel('Year', labelpad=10)
plt.ylabel('Count of Unique Names', labelpad=10)
plt.grid(alpha=0.3)
plt.savefig(os.path.join(output_dir, "unique_names_trend.png"))
plt.close()

# 13. Births by Year and Gender
counts_wide = baby.groupby(['Year', 'Gender'])['Count'].sum().unstack()
counts_wide.to_csv(os.path.join(output_dir, "births_by_year_gender.csv"))

plt.figure(figsize=(12, 6))
counts_wide.plot(kind='line')
plt.title('Births by Year and Gender')
plt.ylabel('Number of Births')
plt.grid(True)
plt.savefig(os.path.join(output_dir, "births_by_gender.png"))
plt.close()

# 14. Name Popularity by Starting Letter
baby['first_letter'] = baby['Name'].str[0].str.upper()
letter_popularity = baby.groupby(['Year', 'first_letter'])['Count'].sum().reset_index()
total_births = baby.groupby('Year')['Count'].sum().reset_index()
total_births.columns = ['Year', 'total']
letter_popularity = pd.merge(letter_popularity, total_births, on='Year')
letter_popularity['percentage'] = (letter_popularity['Count'] / letter_popularity['total']) * 100
letter_popularity.to_csv(os.path.join(output_dir, "letter_popularity.csv"))

letters_to_plot = ['A', 'M', 'Z']
plt.figure(figsize=(12, 6))
for letter in letters_to_plot:
    subset = letter_popularity[letter_popularity['first_letter'] == letter]
    plt.plot(subset['Year'], subset['percentage'], label=letter, linewidth=2)

plt.title('Popularity of Names by Starting Letter Over Time')
plt.xlabel('Year')
plt.ylabel('Percentage of All Names')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, "letter_popularity.png"))
plt.close()

print(f"All analyses completed and exported to {output_dir}")