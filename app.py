import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED
from rdkit.Chem import Draw
import joblib

st.set_page_config(page_title="药物分子类药性检查器", layout="wide")

# 加载三个模型和标准化器
@st.cache_resource
def load_models():
    scaler = joblib.load('scaler.pkl')
    rf = joblib.load('rf_model.pkl')      # 随机森林
    dt = joblib.load('dt_model.pkl')      # 决策树
    lr = joblib.load('lr_model.pkl')      # 逻辑回归
    return scaler, rf, dt, lr

def lipinski_check(mol):
    """计算Lipinski五规则并返回结果"""
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rotb = Descriptors.NumRotatableBonds(mol)
    qed = QED.qed(mol)
    violations = []
    if mw > 500:
        violations.append(f"分子量 ({mw:.1f}) > 500")
    if logp > 5:
        violations.append(f"LogP ({logp:.2f}) > 5")
    if hbd > 5:
        violations.append(f"氢键供体 ({hbd}) > 5")
    if hba > 10:
        violations.append(f"氢键受体 ({hba}) > 10")
    if len(violations) == 0:
        result = "通过"
    elif len(violations) <= 2:
        result = "临界"
    else:
        result = "未通过"
    return {
        'MW': mw, 'LogP': logp, 'HBD': hbd, 'HBA': hba,
        'RotBonds': rotb, 'QED': qed,
        'violations': violations, 'result': result
    }

# 页面标题
st.title("药物分子'像药性'五规则检查器")
st.markdown("基于Lipinski五规则 + 三个机器学习模型的口服生物利用度预测")

# 侧边栏示例
with st.sidebar:
    st.header("Lipinski五规则")
    st.info("""
    - 分子量 ≤ 500 Da
    - LogP ≤ 5
    - 氢键供体 (HBD) ≤ 5
    - 氢键受体 (HBA) ≤ 10
    - 可旋转键 ≤ 10 (仅供参考)
    """)
    st.header("示例分子")
    examples = {
        "布洛芬 (Ibuprofen)": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "阿司匹林 (Aspirin)": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "咖啡因 (Caffeine)": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    }
    for name, smi in examples.items():
        if st.button(f"使用 {name}"):
            st.session_state.input_smiles = smi
            st.rerun()

# 主输入区域
smiles_input = st.text_input(
    "输入SMILES表达式", 
    value=st.session_state.get("input_smiles", ""),
    placeholder="例如: CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
)
analyze = st.button("分析分子", type="primary")

if analyze and smiles_input:
    mol = Chem.MolFromSmiles(smiles_input)
    if mol is None:
        st.error("无效的SMILES表达式，请检查输入格式")
    else:
        # 加载模型
        scaler, rf, dt, lr = load_models()
        
        # 计算分子描述符
        feats = np.array([[
            Descriptors.ExactMolWt(mol),
            Descriptors.MolLogP(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol)
        ]])
        feats_scaled = scaler.transform(feats)
        
        # 三个模型的预测概率
        prob_rf = rf.predict_proba(feats_scaled)[0][1]
        prob_dt = dt.predict_proba(feats_scaled)[0][1]
        prob_lr = lr.predict_proba(feats_scaled)[0][1]
        
        # Lipinski规则检查
        lip = lipinski_check(mol)
        
        # 三个标签页展示结果
        tab1, tab2, tab3 = st.tabs(["分子属性", "Lipinski规则", "AI预测对比"])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                img = Draw.MolToImage(mol, size=(250, 250))
                st.image(img, caption="分子结构")
            with col2:
                st.metric("分子量", f"{lip['MW']:.1f} Da")
                st.metric("LogP", f"{lip['LogP']:.2f}")
                st.metric("氢键供体 (HBD)", lip['HBD'])
                st.metric("氢键受体 (HBA)", lip['HBA'])
                st.metric("可旋转键", lip['RotBonds'])
                st.metric("QED (类药性评分)", f"{lip['QED']:.3f}")
        
        with tab2:
            if lip['result'] == "通过":
                st.success(f"结果: {lip['result']}")
            elif lip['result'] == "临界":
                st.warning(f"结果: {lip['result']}")
            else:
                st.error(f"结果: {lip['result']}")
            if lip['violations']:
                st.write(f"违规项: {', '.join(lip['violations'])}")
            else:
                st.write("该分子完全符合Lipinski五规则，具有良好的口服药物潜力。")
            # 可视化规则符合情况
            rules = ['分子量 ≤ 500', 'LogP ≤ 5', 'HBD ≤ 5', 'HBA ≤ 10']
            values = [lip['MW']<=500, lip['LogP']<=5, lip['HBD']<=5, lip['HBA']<=10]
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.barh(rules, [1,1,1,1], color='lightgray')
            for i, v in enumerate(values):
                ax.text(0.5, i, '✓' if v else '✗', ha='center', va='center', 
                        fontsize=16, color='green' if v else 'red')
            ax.set_xlim(0, 1)
            ax.set_xticks([])
            ax.set_title('Lipinski规则检查结果 (绿色=通过)')
            st.pyplot(fig)
        
        with tab3:
            st.subheader("口服生物利用度预测 (高 vs 低)")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**随机森林**")
                st.progress(prob_rf)
                st.metric("高生物利用度概率", f"{prob_rf:.1%}")
                st.write("预测: 高" if prob_rf > 0.5 else "预测: 低")
            with col2:
                st.markdown("**决策树**")
                st.progress(prob_dt)
                st.metric("高生物利用度概率", f"{prob_dt:.1%}")
                st.write("预测: 高" if prob_dt > 0.5 else "预测: 低")
            with col3:
                st.markdown("**逻辑回归**")
                st.progress(prob_lr)
                st.metric("高生物利用度概率", f"{prob_lr:.1%}")
                st.write("预测: 高" if prob_lr > 0.5 else "预测: 低")
            st.info("三个模型基于相同的5个分子描述符进行预测，结果可互相验证。本项目采用随机森林作为最终推荐模型。")

st.markdown("---")
st.caption("本工具仅供教学演示，不用于真实药物决策。")

# 可选：显示最近分析记录
if 'history' not in st.session_state:
    st.session_state.history = []

if analyze and smiles_input and mol is not None:
    st.session_state.history.append({
        "SMILES": smiles_input[:50] + "...", 
        "Lipinski": lip['result'],
        "RF_Prob": f"{prob_rf:.1%}"
    })
    with st.sidebar:
        st.markdown("---")
        st.subheader("最近分析记录")
        for item in st.session_state.history[-5:]:
            st.write(f"- {item['SMILES']} | {item['Lipinski']} | 随机森林: {item['RF_Prob']}")