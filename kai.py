import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import seaborn as sns

file_path = r"C:\myapp\ootsuka.csv"
df = pd.read_csv(file_path)

x_data = df.iloc[:,1:16]
x_data_clean = x_data.dropna()

n_components = 6
pca = PCA(n_components=n_components)
principal_components = pca.fit_transform(x_data_clean)

pc_columns = [f'PC{i+1}' for i in range(n_components)]
df_pc = pd.DataFrame(principal_components,columns=pc_columns)

loadings = pd.DataFrame(pca.components_.T,index=x_data_clean.columns,columns=pc_columns)
explained_variance = pd.DataFrame({'Explained Variance Ratio': pca.explained_variance_ratio_})

print("主成分負荷量（loadings）：")
print(loadings.round(2))
print("\n主成分寄与率：")
print(explained_variance.round(2))

for pc in pc_columns:
    sorted_loadings = loadings[pc].sort_values(ascending=False)
    print(f"\n{pc}負荷量の大きい項目：")
    print(sorted_loadings.head(5))
    print("負荷量が小さい項目：")
    print(sorted_loadings.tail(5))

#主成分スコア
df_pc.to_csv(r"C:\myapp\ootsuka_pc_scores.csv", index=False)

#主成分負荷量
loadings.round(2).to_csv(r"C:\myapp\ootsuka_loadings.csv")

#主成分寄与率
explained_variance.round(2).to_csv(r"C:\myapp\ootsuka_explained_variance.csv")
