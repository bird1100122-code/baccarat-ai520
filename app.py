
import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="五花色助手 · AI 預測（Top‑N）", layout="wide")

# 初始化
if "history" not in st.session_state:
    st.session_state.history = []
if "model" not in st.session_state:
    st.session_state.model = RandomForestClassifier(n_estimators=300, random_state=42)

# Sidebar
with st.sidebar:
    st.header("⚙️ 設定")
    default_labels = ["紅","藍","綠","黃","紫"]
    labels = [st.text_input(f"標籤 {i+1}", default_labels[i], key=f"label_{i}") for i in range(5)]
    topn = st.slider("Top‑N 建議數量", 1, 5, 3, 1)
    look_back = st.slider("訓練視窗（用幾步預測下一步）", 3, 20, 6, 1)
    if st.button("清除紀錄 / 重置"):
        st.session_state.history = []

label_to_id = {lbl:i for i, lbl in enumerate(labels)}
id_to_label = {i:lbl for lbl,i in label_to_id.items()}

st.title("🎯 五花色助手 · AI 預測（Top‑N）")

btns = st.columns(6)
for i,lbl in enumerate(labels):
    if btns[i%6].button(lbl, use_container_width=True):
        st.session_state.history.append(lbl)
if btns[5].button("清除紀錄 ❌", use_container_width=True):
    st.session_state.history = []

st.markdown("### 📜 已開紀錄")
if st.session_state.history:
    st.write(" → ".join(st.session_state.history[-200:]))
else:
    st.info("尚無紀錄，請先點上方按鈕輸入。")

# 簡易大路
st.markdown("### 🔵 簡易大路（示意）")
grid_cols, grid_rows = 15, 8
grid = [["" for _ in range(grid_cols)] for _ in range(grid_rows)]
x=y=0; last=None
for h in st.session_state.history[-(grid_cols*grid_rows):]:
    if last is None or h != last:
        if last is not None:
            x += 1; y = 0
        last = h
    else:
        y += 1
        if y >= grid_rows:
            x += 1; y = 0
    if x >= grid_cols: break
    grid[y][x] = h

emojis = ["🟥","🟦","🟩","🟨","🟪"]
emoji_map = {labels[i]: emojis[i] for i in range(5)}
emoji_map[""] = "⬜️"

cols = st.columns(grid_cols)
for r in range(grid_rows):
    for c in range(grid_cols):
        with cols[c]:
            st.write(emoji_map.get(grid[r][c], "⬜️"))

def predict_topn(history_labels, k, topn):
    if len(history_labels) <= k:
        return None, None, None
    seq = [label_to_id[x] for x in history_labels if x in label_to_id]
    if len(seq) <= k:
        return None, None, None

    X, y = [], []
    for i in range(len(seq)-k):
        X.append(seq[i:i+k])
        y.append(seq[i+k])

    model = st.session_state.model
    model.fit(np.array(X), np.array(y))

    test = np.array(seq[-k:]).reshape(1,-1)
    probs = model.predict_proba(test)[0]
    classes = model.classes_

    full = {id_to_label[i]:0.0 for i in range(5)}
    for i,cls in enumerate(classes):
        full[id_to_label[int(cls)]] = float(probs[i])

    sorted_items = sorted(full.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:topn], sorted_items, sorted_items[0][0]

st.markdown("### 🔮 AI 機率與 Top‑N 建議")
need = max(6, look_back)
if len(st.session_state.history) >= need:
    top_list, all_probs, best = predict_topn(st.session_state.history, look_back, topn)
    if all_probs is not None:
        for lbl, p in all_probs:
            st.progress(p, text=f"{lbl}  {p:.2f}")
        st.success(f"Top‑1 建議：{best}")
        st.markdown("#### ⭐ Top‑N")
        for i,(lbl,p) in enumerate(top_list, start=1):
            st.write(f"**Top {i} — {lbl}**　機率：`{p:.2f}`")
else:
    st.warning(f"請至少輸入 {need} 筆紀錄後再顯示 AI 機率與 Top‑N。")

st.caption("注意：僅供統計參考，不保證準確或獲利。")
