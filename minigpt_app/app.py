"""MiniGPT: interface web (Streamlit). Rode com: streamlit run app.py"""
import json
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import minigpt_model as mg

st.set_page_config(page_title="MiniGPT", page_icon="🧠", layout="wide")


@st.cache_resource
def get_tok():
    return mg.load_tokenizer()


@st.cache_resource
def get_model(L):
    return mg.load_model(L, get_tok())


@st.cache_data
def get_log(L):
    return mg.load_log(L)


tok = get_tok()

st.title("MiniGPT")
st.caption("Mini modelo de linguagem Transformer que prevê o próximo caractere. "
           "Projeto de Redes Neurais e Deep Learning · PIT · Samuel Costa")

with st.sidebar:
    st.header("Configuração")
    L = st.select_slider("Profundidade (blocos Transformer)", options=[1, 2, 3, 4, 5], value=5)
    log = get_log(L)
    st.write(f"**{log['params']:,}** parâmetros · perda de validação **{log['final_val']:.3f}**".replace(",", "."))
    temperature = st.slider("Temperatura (0 = sempre o mais provável)", 0.0, 1.5, 0.8, 0.1)
    top_k = st.slider("Top-k (0 = desligado)", 0, tok.V, 0)
    n_new = st.slider("Caracteres a gerar", 20, 500, 200, 20)
    seed_on = st.checkbox("Fixar semente (resultado repetível)", value=False)
    seed = st.number_input("Semente", 0, 10**6, 42) if seed_on else None
    st.divider()
    st.caption("Vocabulário (40 caracteres): " + "".join(c if c != "\n" else "⏎" for c in tok.chars))

model = get_model(L)

tab1, tab2, tab3, tab4 = st.tabs(["Gerar texto", "Próximo caractere", "Atenção", "Treinamento"])


def read_prompt(label, default, key):
    p = st.text_input(label, default, key=key)
    bad = tok.unknown(p)
    if bad:
        st.warning("Caracteres fora do vocabulário do modelo: " + " ".join(repr(c) for c in bad))
        return None
    if not p:
        st.info("Digite um trecho inicial.")
        return None
    return p


with tab1:
    st.write("O modelo continua o texto sorteando um caractere por vez, segundo as probabilidades que prevê.")
    prompt = read_prompt("Texto inicial", "O gato", "p1")
    if st.button("Gerar", type="primary") and prompt:
        out = mg.generate(model, tok, prompt, n_new, temperature, top_k, seed)
        st.text_area("Resultado", out, height=220)
        st.caption("O modelo aprende a forma das frases do corpus, não fatos: texto gramatical pode não fazer sentido.")

with tab2:
    st.write("Probabilidades que o modelo dá ao próximo caractere (saída do softmax sobre os logits).")
    p2 = read_prompt("Texto até aqui", "O gato d", "p2")
    if p2:
        top = mg.next_char_probs(model, tok, p2, k=8)
        df = pd.DataFrame({"caractere": [repr(c) for c, _ in top], "probabilidade": [p for _, p in top]})
        st.bar_chart(df, x="caractere", y="probabilidade", horizontal=True)
        st.dataframe(df.style.format({"probabilidade": "{:.1%}"}), hide_index=True)

with tab3:
    st.write("Cada linha é um caractere que consulta; cada coluna, um caractere consultado. "
             "A máscara causal deixa cada posição ver só o passado (parte superior vazia).")
    p3 = read_prompt("Texto para analisar (até 64 caracteres)", "O gato dorme", "p3")
    if p3:
        p3 = p3[-mg.T:]
        maps = mg.attention_maps(model, tok, p3)
        blk = st.select_slider("Bloco", options=list(range(1, L + 1)), value=1) if L > 1 else 1
        labels = [c if c != " " else "·" for c in p3]
        cols = st.columns(mg.H)
        for h, col in enumerate(cols):
            fig, ax = plt.subplots(figsize=(3.2, 3.2))
            ax.imshow(maps[blk - 1][h], cmap="Oranges", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6)
            ax.set_title(f"Cabeça {h + 1}", fontsize=9)
            fig.tight_layout()
            col.pyplot(fig); plt.close(fig)
        st.caption("Cores mais escuras = peso de atenção maior. Cada linha soma 1 (softmax).")

with tab4:
    st.write("Perda de validação (entropia cruzada) ao longo de 5.000 passos, para cada profundidade.")
    curves = {}
    for l in range(1, 6):
        c = get_log(l)["curve"]
        curves[f"L={l}"] = pd.Series([x[2] for x in c], index=[x[0] for x in c])
    st.line_chart(pd.DataFrame(curves), x_label="passo de treino", y_label="perda de validação")
    rows = [{"L": l, "parâmetros": get_log(l)["params"], "perda treino": round(get_log(l)["final_train"], 3),
             "perda validação": round(get_log(l)["final_val"], 3), "tempo (s)": round(get_log(l)["train_time_s"])}
            for l in range(1, 6)]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.write("**Exemplos gerados durante o treino** (modelo L selecionado):")
    for step, txt in get_log(L)["samples"].items():
        st.text(f"passo {step}: {txt[:140]!r}")
