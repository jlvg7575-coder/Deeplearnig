# MiniGPT

Mini modelo de linguagem Transformer (caracteres como tokens) com interface web.
Projeto de Redes Neurais e Deep Learning, Piauí Instituto de Tecnologia (PIT). Autor: Samuel Costa.

A interface permite: gerar texto, ver as probabilidades do próximo caractere, ver os mapas de atenção
(por bloco e cabeça) e comparar as curvas de treino de 1 a 5 blocos.

## Rodar no computador

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre em http://localhost:8501.

## Rodar no notebook (VS Code, Jupyter ou Colab)

Abra `MiniGPT_Notebook.ipynb` e execute as células em ordem. No VS Code, instale a extensão
Jupyter e escolha o kernel Python onde instalou o `torch`.

## Publicar (GitHub + Streamlit Community Cloud, gratuito)

1. Crie um repositório no GitHub e envie estes arquivos (`git init`, `git add .`, `git commit`, `git push`).
2. Entre em https://share.streamlit.io com a conta do GitHub, clique em **Create app**,
   escolha o repositório, branch `main` e o arquivo `app.py`, e publique.
3. O link público (`https://seu-app.streamlit.app`) é o que você entrega.

Alternativa: Hugging Face Spaces (SDK Streamlit) com os mesmos arquivos.

## Arquivos

- `app.py`: interface Streamlit.
- `minigpt_model.py`: modelo, tokenizador, geração e atenção.
- `models/`: pesos (`model_L1..5.pt`) e logs de treino (`log_L1..5.json`).
- `corpus.txt` e `corpus.py`: corpus próprio de 34.148 caracteres, em português, e o gerador.

## Limites

O modelo tem entre 17 mil e 68 mil parâmetros e foi treinado em um corpus pequeno e sintético
(frases simples sobre pessoas, animais e lugares). Ele não conversa nem responde perguntas: só
continua um texto. Frases gramaticais podem não fazer sentido. Só aceita os 40 caracteres do vocabulário.
