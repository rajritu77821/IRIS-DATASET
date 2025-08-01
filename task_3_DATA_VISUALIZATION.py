import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

file_path = "iriscleaned_data.xlsx"
df = pd.read_excel(file_path)

output_dir = "plots"
os.makedirs(output_dir, exist_ok=True)

sns.set(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.countplot(x="species", data=df)
plt.title("Count of Each Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.savefig(f"{output_dir}/bar_species_count.png")
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(df.index, df["sepal_length"], marker='o')
plt.title("Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.savefig(f"{output_dir}/line_sepal_length.png")
plt.close()

plt.figure(figsize=(8, 6))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.savefig(f"{output_dir}/scatter_sepal_petal.png")
plt.close()

print(" All plots created and saved in the 'plots/' folder.")
