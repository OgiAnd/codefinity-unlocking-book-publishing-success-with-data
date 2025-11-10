import pandas as pd
import matplotlib.pyplot as plt
import calendar
from scipy.stats import pearsonr, shapiro, spearmanr, chi2_contingency
import seaborn as sns
import scipy.stats as stats

df = pd.read_csv("books.csv")

# Convert publication_date to datetime and extract month name
df['publication_date'] = pd.to_datetime(df['publication_date'], format='%m/%d/%Y')
df['publication_month_name'] = df['publication_date'].dt.month_name()

# … [existing tasks 1–5 here] …

# Example 1: Spearman’s Rank Correlation
# Compare 'ratings_count' and 'text_reviews_count' which may be non-normal or skewed
subset = df[(df['ratings_count'] > 0) & (df['text_reviews_count'] > 0)].copy()
rho, pval_s = spearmanr(subset['ratings_count'], subset['text_reviews_count'])
print(f"Spearman’s rho between ratings_count and text_reviews_count: {rho:.3f}, p-value: {pval_s:.3e}")

# Scatter plot of ranks
subset['rank_ratings'] = subset['ratings_count'].rank()
subset['rank_reviews'] = subset['text_reviews_count'].rank()
plt.figure(figsize=(6, 6))
sns.scatterplot(x='rank_ratings', y='rank_reviews', data=subset, alpha=0.5)
plt.title("Ranks: Ratings Count vs. Text Reviews Count")
plt.xlabel("Ratings Count Rank")
plt.ylabel("Text Reviews Count Rank")
plt.tight_layout()
plt.show()

# Example 2: Chi-Square Test of Independence
# Test association between book language and publication month
contingency = pd.crosstab(df['language_code'], df['publication_month_name'])
print("\nContingency Table (language_code × publication_month_name):")
print(contingency)

chi2, pval_c, dof, expected = chi2_contingency(contingency)
print(f"\nChi-Square test: χ²={chi2:.2f}, p-value={pval_c:.3e}, dof={dof}")

# Heatmap of observed frequencies
plt.figure(figsize=(12, 6))
sns.heatmap(contingency, cmap='Blues', annot=False)
plt.title("Heatmap: Language Code vs. Publication Month")
plt.xlabel("Publication Month")
plt.ylabel("Language Code")
plt.tight_layout()
plt.show()