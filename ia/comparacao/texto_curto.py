"""Compara os dois classificadores do app em descrições curtas, sem histórico da pessoa (n = 0)."""
import json, math, re, sys, unicodedata
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True

import numpy as np
from avaliar_categorias import modelo_app, chave_do_estabelecimento
import treinar_prior
from treinar_prior import vetor_de

treinar_prior._ARQ_VETORES = Path(__file__).with_name("vetores.npz")  # nada é gravado no repositório

ASSETS = REPO / "app/src/main/assets/ia"
CFG = json.loads((ASSETS / "modelo_ia.json").read_text(encoding="utf-8"))
EXT = json.loads((ASSETS / "extrato/modelo_extrato.json").read_text(encoding="utf-8"))

CATS = ["Alimentação", "Transporte", "Lazer", "Contas", "Outros", "Despesas médicas", "Assinaturas", "Vestuário"]

CASOS = """ifood=Alimentação
mercado=Alimentação
supermercado bh=Alimentação
padaria=Alimentação
lanche=Alimentação
almoço=Alimentação
pizza=Alimentação
açaí=Alimentação
restaurante universitario=Alimentação
hortifruti=Alimentação
uber=Transporte
99 corrida=Transporte
gasolina=Transporte
posto shell=Transporte
passagem de ônibus=Transporte
estacionamento=Transporte
pedágio=Transporte
netflix=Assinaturas
spotify=Assinaturas
amazon prime=Assinaturas
disney plus=Assinaturas
academia smart fit=Assinaturas
conta de luz=Contas
conta de água=Contas
internet=Contas
vivo celular=Contas
cemig=Contas
copasa=Contas
cinema=Lazer
ingresso show=Lazer
bar com amigos=Lazer
cerveja=Lazer
steam=Lazer
farmácia=Despesas médicas
drogaria araujo=Despesas médicas
consulta médica=Despesas médicas
dentista=Despesas médicas
camiseta=Vestuário
tênis=Vestuário
renner=Vestuário
shein=Vestuário"""
casos = [l.split("=") for l in CASOS.splitlines()]
descs = [d for d, _ in casos]


def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def probs_extrato(desc):
    texto = re.sub(r"\s+", " ", sem_acento(desc.lower())).strip()
    base, feats = 0, {}
    for v in EXT["vetorizadores"]:
        lo, hi = v["ngram"]
        termos = []
        if v["analyzer"] == "char_wb":
            for palavra in texto.split():
                w = f" {palavra} "
                for n in range(lo, hi + 1):
                    off = 0
                    termos.append(w[off:off + n])
                    while off + n < len(w):
                        off += 1
                        termos.append(w[off:off + n])
                    if off == 0:
                        break
        else:
            toks = re.findall(r"\b\w\w+\b", texto)
            for n in range(lo, hi + 1):
                termos += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        cont = {}
        for t in termos:
            col = v["vocabulario"].get(t)
            if col is not None:
                cont[col] = cont.get(col, 0) + 1
        vals = {c: (1 + math.log(n) if v.get("sublinear_tf") else n) * v["idf"][c] for c, n in cont.items()}
        norma = math.sqrt(sum(x * x for x in vals.values()))
        for c, x in vals.items():
            feats[base + c] = x / norma
        base += len(v["idf"])
    s = np.array([EXT["intercept"][k] + sum(EXT["coef"][k][c] * x for c, x in feats.items())
                  for k in range(len(EXT["classes"]))])
    p = np.exp(s - s.max())
    return p / p.sum()


def extrato(desc):
    p = probs_extrato(desc)
    ordem = np.argsort(-p)
    if p[ordem[0]] < EXT["limiar_confianca"] or p[ordem[0]] - p[ordem[1]] < EXT["limiar_margem"]:
        return None
    classe = EXT["classes"][ordem[0]]
    classe = "Contas" if classe == "Contas e serviços" else classe
    return classe if classe in CATS else "Outros"


def resumo(nome, preds):
    sug = [(p, c) for p, (_, c) in zip(preds, casos) if p is not None]
    ok = sum(p == c for p, c in sug)
    print(f"{nome}: acertou {ok}/{len(casos)}; sugeriu {len(sug)}; errou {len(sug) - ok}; calado {len(casos) - len(sug)}")


V = vetor_de(CATS).astype(np.float64)
X = vetor_de(descs).astype(np.float64)
vazio = np.zeros((0, X.shape[1]))
r = modelo_app(CFG["classificador"], CFG["generico"], CFG["lexico"], V, vazio, np.zeros(0, int), [],
               X, descs, [chave_do_estabelecimento(d) for d in descs])
finia = [CATS[i] if i >= 0 else None for i in r["sugestao"]]
curto = [extrato(d) for d in descs]
banco = [extrato("Compra no débito - " + d.upper()) for d in descs]

resumo("MiniLM (porte do FinIA)", finia)
resumo("Extrato, texto digitado", curto)
resumo("Extrato, texto no formato do banco", banco)
sem_lexico = modelo_app(CFG["classificador"], CFG["generico"], {}, V, vazio, np.zeros(0, int), [],
                        X, descs, [chave_do_estabelecimento(d) for d in descs])["sugestao"]
resumo("MiniLM sem a lista de palavras", [CATS[i] if i >= 0 else None for i in sem_lexico])
print()
for (d, c), a, b, e in zip(casos, finia, curto, banco):
    print(f"{d:28} certo={c:17} finia={a} | extrato={b} | extrato-banco={e}")
