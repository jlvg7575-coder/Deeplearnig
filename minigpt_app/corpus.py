"""Gerador do corpus proprio em portugues (deterministico, seed fixa)."""
import random

def build_corpus(n_sentences=900, seed=7):
    rng = random.Random(seed)
    sujeitos = ["O gato", "O cachorro", "A menina", "O menino", "A professora", "O médico",
                "A enfermeira", "O pássaro", "A vizinha", "O pescador"]
    verbos_int = ["dorme", "acorda", "corre", "descansa", "sorri", "trabalha", "canta"]
    lugares = ["no jardim", "na cozinha", "perto da janela", "na praia", "na pequena casa",
               "perto do rio", "na praça", "ao lado da porta"]
    tempos = ["Pela manhã,", "À tarde,", "À noite,", "Todos os dias,", "No dia seguinte,",
              "Quando o sol aparece,", "Depois do almoço,"]
    objetos = ["peixe", "carne", "pão", "fruta", "água fresca", "arroz com feijão", "leite"]
    verbos_tr = ["come", "prefere", "procura", "compra", "guarda"]
    conj = ["e", "mas", "porque"]
    comp = ["gosta de brincar", "observa os pássaros", "caminha devagar", "olha o céu",
            "espera a chuva passar", "ouve a música do vizinho"]
    out = []
    for _ in range(n_sentences):
        t = rng.random()
        s = rng.choice(sujeitos)
        if t < 0.30:
            f = f"{s} {rng.choice(verbos_int)} {rng.choice(lugares)}."
        elif t < 0.55:
            f = f"{s} {rng.choice(verbos_tr)} {rng.choice(objetos)} {rng.choice(lugares)}."
        elif t < 0.75:
            f = f"{rng.choice(tempos)} {s.lower() if not s.startswith('O g') else s} {rng.choice(verbos_int)}."
            f = f.replace(" o gato", " o gato")
        elif t < 0.90:
            f = f"{s} {rng.choice(verbos_int)} {rng.choice(conj)} {rng.choice(sujeitos).lower()} {rng.choice(comp)}."
        else:
            f = f"{s} {rng.choice(verbos_tr)} {rng.choice(objetos)} {rng.choice(conj)} {rng.choice(comp)}."
        out.append(f[0].upper() + f[1:])
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    c = build_corpus()
    open("corpus.txt", "w", encoding="utf-8").write(c)
    print(len(c), len(set(c)))
    print(c[:400])
