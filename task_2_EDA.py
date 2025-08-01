# IRIS DATASET
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

file_path = "iriscleaned_data.xlsx"
df = pd.read_excel(file_path)

eda_dir = "eda_plots"
os.makedirs(eda_dir, exist_ok=True)

print("\nSummary Statistics:\n")
print("Mean:\n", df.mean(numeric_only=True))
print("\nMedian:\n", df.median(numeric_only=True))
print("\nMode:\n", df.mode(numeric_only=True).iloc[0])
print("\nStandard Deviation:\n", df.std(numeric_only=True))

for col in df.select_dtypes(include='number').columns:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True, color='skyblue')
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.savefig(f"{eda_dir}/hist_{col}.png")
    plt.close()

for col in df.select_dtypes(include='number').columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[col], color='lightgreen')
    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.savefig(f"{eda_dir}/boxplot_{col}.png")
    plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.savefig(f"{eda_dir}/scatter_sepal_petal.png")
plt.close()

plt.figure(figsize=(8, 6))
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix")
plt.savefig(f"{eda_dir}/correlation_heatmap.png")
plt.close()

print(" EDA complete. Summary printed and plots saved in the 'eda_plots/' folder.")
