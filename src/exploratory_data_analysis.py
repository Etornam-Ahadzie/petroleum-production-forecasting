import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Load and preprocess data
df = pd.read_excel(r'C:\Users\Edward Fynn\Desktop\oil_data.xlsx', sheet_name='Sheet1')
df.columns = ['Time (days)', 'Gas Volume (scf/d)', 'Oil Volume (stb/d)', 'Water Volume (stb/d)', 'GOR (scf/stb)',
              'WC (%)',
              'Gas Lift Inj Volume (MMscf/d)', 'Casing Pressure (psia)', 'Tubing Pressure (psia)',
              'Active Pressure (psia)',
              'Line Pressure (psia)', 'Sandface Pressure (psia)']

# Basic cleaning
df = df.dropna()
df = df.sort_values('Time (days)').reset_index(drop=True)

# Set Times New Roman font for all plots
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

print("Dataset Shape:", df.shape)
print("\nDataset Info:")
print(df.info())
print("\nFirst few rows:")
print(df.head())

# Select only numerical features for correlation analysis
numerical_features = ['Time (days)', 'Gas Volume (scf/d)', 'Oil Volume (stb/d)', 'Water Volume (stb/d)',
                      'GOR (scf/stb)', 'WC (%)', 'Gas Lift Inj Volume (MMscf/d)', 'Casing Pressure (psia)',
                      'Tubing Pressure (psia)', 'Active Pressure (psia)', 'Line Pressure (psia)',
                      'Sandface Pressure (psia)']

df_numerical = df[numerical_features]

print(f"\nAnalyzing {len(numerical_features)} numerical features:")
for feature in numerical_features:
    print(f"- {feature}")

# Calculate Pearson correlation matrix
print("\nCalculating Pearson correlation matrix...")
correlation_matrix = df_numerical.corr(method='pearson')

print("\nCorrelation Matrix:")
print(correlation_matrix.round(3))

# Method 1: Heatmap with Seaborn (Recommended)
print("\nGenerating correlation heatmap...")
plt.figure()

# Create mask for upper triangle (optional)
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))

# Create heatmap
heatmap = sns.heatmap(correlation_matrix,
                      mask=mask,
                      annot=True,
                      fmt=".2f",
                      cmap='RdBu_r',
                      center=0,
                      square=True,
                      cbar_kws={"shrink": 0.8},
                      annot_kws={'size': 8, 'family': 'Times New Roman'})

# Customize the plot
plt.title('Pearson Correlation Matrix - Oilfield Production Parameters',
          fontweight='bold', fontfamily='Times New Roman', pad=20)
plt.xticks(rotation=90, ha='right', fontfamily='Times New Roman')
plt.yticks(fontfamily='Times New Roman')

# Adjust layout to prevent label cutoff
plt.tight_layout()
plt.show()

# Method 2: Enhanced Heatmap with Feature Grouping
print("\nGenerating enhanced correlation heatmap...")
plt.figure()

# Create a more detailed heatmap
heatmap = sns.heatmap(correlation_matrix,
                      annot=True,
                      fmt=".2f",
                      cmap='coolwarm',
                      center=0,
                      square=True,
                      cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
                      annot_kws={'size': 9, 'family': 'Times New Roman', 'weight': 'bold'},
                      linewidths=0.5,
                      linecolor='white')

plt.title('Comprehensive Pearson Correlation Analysis - Reservoir Production Parameters',
          fontweight='bold', fontfamily='Times New Roman', pad=25)
plt.xticks(rotation=90, ha='right', fontfamily='Times New Roman')
plt.yticks(rotation=0, fontfamily='Times New Roman')

plt.tight_layout()
plt.show()

# Method 3: Correlation with Target Variables (Oil and Gas)
print("\nGenerating target-focused correlation analysis...")

# Calculate correlation with target variables
target_correlations_oil = df_numerical.corrwith(df_numerical['Oil Volume (stb/d)']).sort_values(ascending=False)
target_correlations_gas = df_numerical.corrwith(df_numerical['Gas Volume (scf/d)']).sort_values(ascending=False)

print("\nTop correlations with OIL VOLUME:")
for feature, corr in target_correlations_oil.items():
    if feature != 'Oil Volume (stb/d)':
        print(f"{feature:30} : {corr:.3f}")

print("\nTop correlations with GAS VOLUME:")
for feature, corr in target_correlations_gas.items():
    if feature != 'Gas Volume (scf/d)':
        print(f"{feature:30} : {corr:.3f}")

# Create bar plots for target correlations
fig, (ax1, ax2) = plt.subplots(2, 1)

# Oil volume correlations
oil_corr_sorted = target_correlations_oil.drop('Oil Volume (stb/d)').sort_values(ascending=True)
colors1 = ['red' if x < 0 else 'blue' for x in oil_corr_sorted.values]
ax1.barh(range(len(oil_corr_sorted)), oil_corr_sorted.values, color=colors1, alpha=0.7)
ax1.set_yticks(range(len(oil_corr_sorted)))
ax1.set_yticklabels(oil_corr_sorted.index, fontfamily='Times New Roman')
ax1.set_xlabel('Pearson Correlation Coefficient', fontfamily='Times New Roman')
ax1.set_title('Correlation with Oil Production Rate', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
ax1.grid(True, alpha=0.3, axis='x')
ax1.axvline(x=0, color='black', linewidth=0.8)

# Gas volume correlations
gas_corr_sorted = target_correlations_gas.drop('Gas Volume (scf/d)').sort_values(ascending=True)
colors2 = ['red' if x < 0 else 'blue' for x in gas_corr_sorted.values]
ax2.barh(range(len(gas_corr_sorted)), gas_corr_sorted.values, color=colors2, alpha=0.7)
ax2.set_yticks(range(len(gas_corr_sorted)))
ax2.set_yticklabels(gas_corr_sorted.index, fontfamily='Times New Roman')
ax2.set_xlabel('Pearson Correlation Coefficient', fontfamily='Times New Roman')
ax2.set_title('Correlation with Gas Production Rate', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
ax2.grid(True, alpha=0.3, axis='x')
ax2.axvline(x=0, color='black', linewidth=0.8)

plt.tight_layout()
plt.show()

# Method 4: Statistical Summary of Correlations
print("\nGenerating statistical summary of correlations...")

# Flatten correlation matrix and remove diagonal (self-correlations)
corr_values = correlation_matrix.values.flatten()
corr_values = corr_values[corr_values != 1.0]  # Remove perfect self-correlations

plt.figure()

# Histogram of correlation coefficients
plt.subplot(1, 2, 1)
plt.hist(corr_values, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.xlabel('Pearson Correlation Coefficient', fontfamily='Times New Roman')
plt.ylabel('Frequency', fontfamily='Times New Roman')
plt.title('Distribution of Correlation Coefficients', fontweight='bold', fontfamily='Times New Roman')
plt.grid(True, alpha=0.3)
plt.axvline(x=np.mean(corr_values), color='red', linestyle='--', label=f'Mean: {np.mean(corr_values):.3f}')
plt.axvline(x=np.median(corr_values), color='green', linestyle='--', label=f'Median: {np.median(corr_values):.3f}')
plt.legend(prop={'family': 'Times New Roman'})

# Box plot of correlation coefficients by feature
plt.subplot(1, 2, 2)
correlation_by_feature = [correlation_matrix[col].drop(col) for col in correlation_matrix.columns]
plt.boxplot(correlation_by_feature, labels=correlation_matrix.columns, vert=False)
plt.xlabel('Pearson Correlation Coefficient', fontfamily='Times New Roman')
plt.title('Correlation Distribution by Feature', fontweight='bold', fontfamily='Times New Roman')
plt.xticks(rotation=45, ha='right', fontfamily='Times New Roman')
plt.tight_layout()

plt.tight_layout()
plt.show()

# Method 5: Strong Correlations Focus
print("\nIdentifying strong correlations...")

# Find strong correlations (absolute value > 0.5)
strong_correlations = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        corr_value = correlation_matrix.iloc[i, j]
        if abs(corr_value) > 0.5:  # Threshold for strong correlation
            strong_correlations.append({
                'Feature 1': correlation_matrix.columns[i],
                'Feature 2': correlation_matrix.columns[j],
                'Correlation': corr_value,
                'Strength': 'Strong Positive' if corr_value > 0.5 else 'Strong Negative'
            })

print(f"\nFound {len(strong_correlations)} strong correlations (|r| > 0.5):")
for corr in sorted(strong_correlations, key=lambda x: abs(x['Correlation']), reverse=True):
    print(f"{corr['Feature 1']:25} ↔ {corr['Feature 2']:25} : {corr['Correlation']:.3f} ({corr['Strength']})")

# Create a focused heatmap of only strong correlations
if strong_correlations:
    print("\nGenerating focused heatmap for strong correlations...")

    # Extract features with strong correlations
    strong_features = set()
    for corr in strong_correlations:
        strong_features.add(corr['Feature 1'])
        strong_features.add(corr['Feature 2'])

    strong_corr_matrix = correlation_matrix.loc[list(strong_features), list(strong_features)]

    plt.figure(figsize=(10, 8))
    sns.heatmap(strong_corr_matrix,
                annot=True,
                fmt=".2f",
                cmap='RdBu_r',
                center=0,
                square=True,
                cbar_kws={"shrink": 0.8},
                annot_kws={'size': 10, 'weight': 'bold'})

    plt.title('Pearson Correlation Chart',
              fontweight='bold', pad=20)
    plt.xticks(rotation=90, ha='right')
    plt.yticks()
    plt.tight_layout()
    plt.show()

# Final correlation summary
print("\n" + "=" * 60)
print("CORRELATION ANALYSIS SUMMARY")
print("=" * 60)

print(f"\nDataset Overview:")
print(f"- Total features: {len(numerical_features)}")
print(f"- Total observations: {len(df_numerical)}")
print(f"- Correlation matrix shape: {correlation_matrix.shape}")

print(f"\nCorrelation Strength Distribution:")
corr_strength = {
    'Very Strong (|r| > 0.8)': len([x for x in corr_values if abs(x) > 0.8]),
    'Strong (0.6 < |r| ≤ 0.8)': len([x for x in corr_values if 0.6 < abs(x) <= 0.8]),
    'Moderate (0.4 < |r| ≤ 0.6)': len([x for x in corr_values if 0.4 < abs(x) <= 0.6]),
    'Weak (0.2 < |r| ≤ 0.4)': len([x for x in corr_values if 0.2 < abs(x) <= 0.4]),
    'Very Weak (|r| ≤ 0.2)': len([x for x in corr_values if abs(x) <= 0.2])
}

for strength, count in corr_strength.items():
    percentage = (count / len(corr_values)) * 100
    print(f"- {strength:25}: {count:3d} pairs ({percentage:5.1f}%)")

print(f"\nKey Insights:")
print("1. Features most correlated with Oil Production:", target_correlations_oil.index[1:4].tolist())
print("2. Features most correlated with Gas Production:", target_correlations_gas.index[1:4].tolist())
print("3. Average correlation strength: {:.3f}".format(np.mean(np.abs(corr_values))))
print("4. Strongest positive correlation: {:.3f}".format(np.max(corr_values)))
print("5. Strongest negative correlation: {:.3f}".format(np.min(corr_values)))

print("\nCorrelation analysis completed successfully!")
