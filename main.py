import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ========== 1.读取数据 ==========
df = pd.read_csv("./data/Epileptic Seizure Recognition.csv")
# 删除无用的第一列Unnamed
df = df.drop(["Unnamed"], axis=1)

# 二分类转换：y=1→1（癫痫发作）；2,3,4,5→0（非发作）
df["y"] = df["y"].apply(lambda x:1 if x==1 else 0)
X = df.drop("y",axis=1).values
y = df["y"].values

# ========== 2.划分训练集、测试集7:3分层划分 ==========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
# 标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ========== 3.训练两个模型：SVM、随机森林 ==========
models = {
    "SVM": SVC(probability=True, random_state=42),
    "RandomForest": RandomForestClassifier(random_state=42)
}

result_dict = {}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:,1]
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    result_dict[name] = [acc, pre, rec, f1, auc]
    print(f"\n==== {name} 结果 ====")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {pre:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"AUC: {auc:.4f}")

# ========== 4.画模型指标对比图，保存到figures ==========
metrics = ["Accuracy","Precision","Recall","F1","AUC"]
res_df = pd.DataFrame(result_dict, index=metrics)
plt.figure(figsize=(8,5))
res_df.plot(kind="bar")
plt.ylim(0.7,1.0)
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("./figures/model_compare.png", dpi=300)
plt.close()

# 画随机森林混淆矩阵
cm = confusion_matrix(y_test, models["RandomForest"].predict(X_test))
plt.figure()
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (Random Forest)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
for i in range(2):
    for j in range(2):
        plt.text(j,i,cm[i,j],ha="center",va="center",fontsize=14)
plt.savefig("./figures/confusion_matrix.png", dpi=300)
plt.close()
print("\n✅ 全部运行完成！图片已经保存到figures文件夹！")