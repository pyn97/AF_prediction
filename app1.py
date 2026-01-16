import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 页面配置
st.set_page_config(page_title="房颤复发预测系统", page_icon="💓", layout="centered")

# 加载模型包
@st.cache_resource
def get_assets():
    return joblib.load('rf_model_7vars.pkl')

pack = get_assets()
model = pack['model']
features = pack['features']

# =========================================================
# 界面设计：侧边栏输入
# =========================================================
st.sidebar.header("📋 患者临床指标输入")

def get_user_inputs():
    inputs = {}
    
    # 1. 术后3月是否复发 (3recur)
    recur_3m = st.sidebar.selectbox("术后3月是否复发", options=["否 (0)", "是 (1)"], index=0)
    inputs['3recur'] = 1 if "是" in recur_3m else 0

    # 2. 是否合并房扑 (AFlu)
    aflu = st.sidebar.selectbox("是否合并房扑", options=["否 (0)", "是 (1)"], index=0)
    inputs['AFlu'] = 1 if "是" in aflu else 0

    # 3. 房颤类型 (AF_type)
    af_type_map = {"阵发 (1)": 1, "持续 (2)": 2, "长程持续 (3)": 3}
    af_type = st.sidebar.selectbox("房颤类型", options=list(af_type_map.keys()), index=0)
    inputs['AF_type'] = af_type_map[af_type]

    # 4. 出院时节律 (rhythm_discharge)
    rhythm = st.sidebar.selectbox("出院时节律", options=["窦律或其他 (0)", "房颤 (1)"], index=0)
    inputs['rhythm_discharge'] = 1 if "房颤" in rhythm else 0

    # 5. 消融能量 (处理 energy_2.0)
    # 这里的逻辑：如果用户选冷冻，energy_2.0=1；否则为0
    energy_choice = st.sidebar.selectbox("消融方式", options=["射频 (1)", "冷冻 (2)", "脉冲 (3)"], index=0)
    inputs['energy_2.0'] = 1 if "冷冻" in energy_choice else 0

    # 6. PR间期 (post_ecg_sr_pr_interval)
    inputs['post_ecg_sr_pr_interval'] = st.sidebar.number_input(
        "PR间期 (ms)", 
        min_value=50.0, max_value=400.0, 
        value=float(pack['medians'].get('post_ecg_sr_pr_interval', 160.0))
    )

    # 7. T波电轴 (post_ecg_sr_t_axis)
    inputs['post_ecg_sr_t_axis'] = st.sidebar.number_input(
        "T波电轴 (°)", 
        min_value=-180.0, max_value=180.0, 
        value=float(pack['medians'].get('post_ecg_sr_t_axis', 45.0))
    )

    return inputs

user_data = get_user_inputs()

# =========================================================
# 主页面展示
# =========================================================
st.title("💓 房颤消融术后 12 个月复发预测")
st.markdown("""
本系统基于**随机森林机器学习模型**构建，通过分析消融术后的关键电生理与临床指标，评估患者在术后一年内的复发风险。
""")

st.info("💡 请在左侧侧边栏输入患者指标，点击下方按钮获取预测结果。")

if st.button("🚀 开始预测复发概率", type="primary"):
    # 转换为 DataFrame
    df_input = pd.DataFrame([user_data])
    
    # 预处理：Log 变换 (如果这7个变量里包含 log_cols 里的变量)
    for c in pack['log_cols']:
        if c in df_input.columns:
            df_input[c] = np.log1p(df_input[c])
    
    # 确保特征顺序与训练时模型要求的顺序完全一致
    df_input = df_input[features]
    
    # 预测概率
    prob = model.predict_proba(df_input)[0][1]
    
    # 结果展示区
    st.divider()
    
    # 仪表盘展示
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("### 风险评分")
        st.metric("复发风险概率", f"{prob:.1%}")
        st.progress(prob)

    with col2:
        st.write("### 临床建议")
        if prob < 0.3:
            st.success("✅ **低风险**")
            st.write("建议定期常规随访，维持现有治疗方案。")
        elif prob < 0.6:
            st.warning("⚠️ **中风险**")
            st.write("建议增加心电图随访频次，密切监测心律变化。")
        else:
            st.error("🚨 **高风险**")
            st.write("建议加强抗心律失常药物干预，缩短随访周期，必要时考虑早期干预。")

    # 底部补充说明
    st.divider()
    st.caption("注：本预测结果仅供临床科研参考，不作为唯一的临床医疗决策依据。")