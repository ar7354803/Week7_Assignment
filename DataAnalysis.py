# Assignment: Data Analysis with Pandas and Visualization with Matplotlib
# 📋 Assignment Details
# Assignment Tasks
# Task 1: Load and Explore the Dataset (30 points)

# Step 1: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
import seaborn as sns

# Step 2: Load the dataset
try:
    # Using Iris dataset as suggested
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    print("Dataset loaded successfully!")
except Exception as e:
    print(f"Error loading dataset: {e}")

# Alternative: If you want to use a CSV file instead, use:
# try:
#     df = pd.read_csv('your_dataset.csv')
# except FileNotFoundError:
#     print("File not found! Please check the file path.")



# Task 2: Basic Data Analysis (30 points)

# 2.1 Basic statistics
print("Basic Statistics:")
print(df.describe())

# 2.2 Group by species and compute means
print("\nMean measurements by species:")
species_means = df.groupby('species').mean()
print(species_means)

# 2.3 Additional analysis
# - Find the species with the largest sepal length
# - Calculate correlation between different measurements
# - Any other interesting patterns you observe





# Task 3: Data Visualization (40 points)
# Set up the plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Create a 2x2 grid of subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis - Comprehensive Visualization', fontsize=16, fontweight='bold')

# Plot 1: Line chart (showing trends by species)
species_means.T.plot(ax=axes[0,0], marker='o')
axes[0,0].set_title('Average Measurements by Species')
axes[0,0].set_xlabel('Measurement Type')
axes[0,0].set_ylabel('Centimeters')
axes[0,0].legend(title='Species')
axes[0,0].tick_params(axis='x', rotation=45)

# Plot 2: Bar chart (average petal length by species)
df.groupby('species')['petal length (cm)'].mean().plot(kind='bar', ax=axes[0,1], color=['skyblue', 'lightcoral', 'lightgreen'])
axes[0,1].set_title('Average Petal Length by Species')
axes[0,1].set_xlabel('Species')
axes[0,1].set_ylabel('Petal Length (cm)')

# Plot 3: Histogram (distribution of sepal length)
axes[1,0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, edgecolor='black')
axes[1,0].set_title('Distribution of Sepal Length')
axes[1,0].set_xlabel('Sepal Length (cm)')
axes[1,0].set_ylabel('Frequency')

# Plot 4: Scatter plot (sepal length vs petal length)
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in df['species'].unique():
    species_data = df[df['species'] == species]
    axes[1,1].scatter(species_data['sepal length (cm)'], 
                     species_data['petal length (cm)'], 
                     label=species, 
                     alpha=0.7)
axes[1,1].set_title('Sepal Length vs Petal Length')
axes[1,1].set_xlabel('Sepal Length (cm)')
axes[1,1].set_ylabel('Petal Length (cm)')
axes[1,1].legend()

plt.tight_layout()
plt.show()

# Additional individual plots with more customization
plt.figure(figsize=(10, 6))
df.boxplot(column=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'], by='species')
plt.suptitle('')  # Remove automatic title
plt.title('Measurement Distribution by Species')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Task 4: Findings and Observations (Bonus - 10 points)

# Example observations:
print("\n" + "="*50)
print("KEY FINDINGS AND OBSERVATIONS")
print("="*50)

print("1. Dataset Overview:")
print(f"   - Total samples: {df.shape[0]}")
print(f"   - Total features: {df.shape[1]}")
print(f"   - Species distribution: {df['species'].value_counts().to_dict()}")

print("\n2. Statistical Insights:")
print(f"   - Highest average sepal length: {species_means['sepal length (cm)'].idxmax()} ({species_means['sepal length (cm)'].max():.2f} cm)")
print(f"   - Highest average petal length: {species_means['petal length (cm)'].idxmax()} ({species_means['petal length (cm)'].max():.2f} cm)")

print("\n3. Data Quality:")
print(f"   - Missing values: {df.isnull().sum().sum()}")
print(f"   - Data types appropriate: {all(df.dtypes != 'object' except for species column)}")

# Add your own observations here
print("\n4. Personal Observations:")
print("   - [Add your observations about patterns, correlations, or interesting findings]")
print("   - [Example: Setosa species appears to have distinctly smaller petals]")
print("   - [Example: Strong positive correlation between petal length and width]")