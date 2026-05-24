import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os

def generate_dataset(n=200):
    np.random.seed(42)
    base_smiles = [
        'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O', 'CC(=O)OC1=CC=CC=C1C(=O)O',
        'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'CC(C)NCC(O)COC1=CC=C(C=C1)C2=NC=CC=C2',
        'CN1C(=O)CC(C1=O)(CC=C)C=C', 'CCOC(=O)C1=CC=CC=C1C(=O)O',
        'CN(C)C(=O)NC1=CC=C(C=C1)C2=NC=CC=C2', 'CC1=CC=C(C=C1)C(O)CN2CCN(CC2)CC3=CC=CC=C3Cl',
        'OC(=O)CC(O)=O', 'C1=CC=C2C(=C1)C=CC=C2C(O)=O', 'CCCCCCCCCCCC(=O)O',
        'C1=CC=C(C=C1)CC(=O)O', 'COC1=C(C=C(C=C1)CCN)OC', 'CCCC(=O)OC1=CC=CC=C1C(=O)O',
        'O=C(O)CCC=O', 'C1CCCCC1C(=O)O', 'CN(C)CC(=O)NCC1=CC=CC=C1',
        'CC(=O)N(C)C1=CC=C(C=C1)C(=O)O', 'C1=CC(=CC=C1C=C(C#N)C(=O)O)Cl'
    ]
    smiles_list = [base_smiles[i % len(base_smiles)] for i in range(n)]
    labels, mws, logps, hbds, hbas, rotbs = [], [], [], [], [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            labels.append(np.random.choice([0,1]))
            mws.append(np.random.uniform(200,600))
            logps.append(np.random.uniform(-2,7))
            hbds.append(np.random.randint(0,8))
            hbas.append(np.random.randint(0,15))
            rotbs.append(np.random.randint(0,15))
            continue
        mw = Descriptors.ExactMolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rotb = Descriptors.NumRotatableBonds(mol)
        mws.append(mw); logps.append(logp); hbds.append(hbd); hbas.append(hba); rotbs.append(rotb)
        lipinski_pass = (mw < 500 and hbd <= 5 and hba <= 10 and logp <= 5)
        prob_high = 0.8 if lipinski_pass else 0.3
        labels.append(1 if np.random.rand() < prob_high else 0)
    df = pd.DataFrame({'SMILES': smiles_list, 'label': labels, 'MW': mws, 'LogP': logps, 'HBD': hbds, 'HBA': hbas, 'RotBonds': rotbs})
    return df

os.makedirs('dataset', exist_ok=True)
df = generate_dataset(200)
df.to_csv('dataset/bioavailability_dataset.csv', index=False)

feature_cols = ['MW', 'LogP', 'HBD', 'HBA', 'RotBonds']
X = df[feature_cols]
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'scaler.pkl')

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
joblib.dump(rf, 'rf_model.pkl')
y_pred_rf = rf.predict(X_test_scaled)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)
joblib.dump(dt, 'dt_model.pkl')
y_pred_dt = dt.predict(X_test_scaled)

lr = LogisticRegression(random_state=42)
lr.fit(X_train_scaled, y_train)
joblib.dump(lr, 'lr_model.pkl')
y_pred_lr = lr.predict(X_test_scaled)

def evaluate(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"{name}: Acc={acc:.3f}, Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}")
    return acc, prec, rec, f1

print("\n模型性能对比：")
evaluate(y_test, y_pred_rf, "随机森林")
evaluate(y_test, y_pred_dt, "决策树")
evaluate(y_test, y_pred_lr, "逻辑回归")

cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('随机森林 混淆矩阵')
plt.colorbar()
tick_marks = [0,1]
plt.xticks(tick_marks, ['低生物利用度', '高生物利用度'])
plt.yticks(tick_marks, ['低生物利用度', '高生物利用度'])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>cm.max()/2 else 'black')
plt.ylabel('真实值')
plt.xlabel('预测值')
plt.savefig('confusion_matrix.png')
plt.close()
print("混淆矩阵图片已保存为 confusion_matrix.png")

print("\n✅ 所有模型训练完成并已保存！")
print("现在可以执行：streamlit run app.py")