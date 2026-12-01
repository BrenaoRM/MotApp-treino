"""FinIA x (memória exata -> memória por palavras -> classificador do extrato), com 0..100 lançamentos de histórico."""
import json, math, re, shutil, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(sys.argv[1])
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True

import numpy as np
import treinar_prior
cache = sorted(Path(sys.argv[2]).glob("vetores_t2_*.npz"))
for c in cache:
    if not (AQUI / c.name).exists():
        shutil.copy(c, AQUI / c.name)
if cache:
    treinar_prior.CACHE = AQUI
treinar_prior._ARQ_VETORES = AQUI / (cache[-1].name if cache else "vetores.npz")
import avaliar_categorias as av
from usuarios_sinteticos import gerar_usuarios, dividir_validacao_teste

EXT = json.loads((REPO / "app/src/main/assets/ia/extrato/modelo_extrato.json").read_text(encoding="utf-8"))


def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def texto_do_modelo(desc):
    s = sem_acento(desc.lower())
    s = re.sub(r"\s+", " ", s).strip(" -")
    p = s.split(" - ")
    cauda = ("compra no debito", "compra debito", "pagamento de boleto efetuado", "pagamento de boleto", "boleto pago", "debito automatico")
    return p[0] + " - " + p[1] if len(p) > 2 and not p[0].startswith(cauda) else s


_memo = {}


def classe_do_extrato(desc):
    if desc in _memo:
        return _memo[desc]
    texto = texto_do_modelo(desc)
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
        cont = Counter(v["vocabulario"][t] for t in termos if t in v["vocabulario"])
        vals = {c: (1 + math.log(n) if v.get("sublinear_tf") else n) * v["idf"][c] for c, n in cont.items()}
        norma = math.sqrt(sum(x * x for x in vals.values()))
        for c, x in vals.items():
            feats[base + c] = x / norma
        base += len(v["idf"])
    s = [EXT["intercept"][k] + sum(EXT["coef"][k][c] * x for c, x in feats.items()) for k in range(len(EXT["classes"]))]
    m = max(s)
    p = [math.exp(x - m) for x in s]
    t = sum(p)
    p = [x / t for x in p]
    ordem = sorted(range(len(p)), key=lambda k: -p[k])
    ok = p[ordem[0]] >= EXT["limiar_confianca"] and p[ordem[0]] - p[ordem[1]] >= EXT["limiar_margem"]
    _memo[desc] = EXT["classes"][ordem[0]] if ok else None
    return _memo[desc]


def mapear(classe, cats):
    if classe is None:
        return -1
    chave = av.chave_do_estabelecimento("Contas" if classe == "Contas e serviços" else classe)
    for i, c in enumerate(cats):
        if av.chave_do_estabelecimento(c) == chave:
            return i
    return -1


IGNORADAS = {"compra", "cartao", "debito", "credito", "pag", "pgto", "pix", "enviado", "recebido", "boleto", "automatico",
             "transferencia", "pagamento", "pelo", "para", "com", "dos", "das"}


def palavras(desc):
    return {w for w in re.findall(r"[a-z]+", sem_acento(desc.lower())) if len(w) >= 3 and w not in IGNORADAS}


def novo(d, n, resto, k, tau, ordem):
    exata, cont = {}, defaultdict(Counter)
    for i in range(n):
        exata[d.chaves[i]] = d.y[i]
        for w in palavras(d.descs[i]):
            cont[w][d.y[i]] += 1
    saida = []
    for i in resto:
        if d.chaves[i] in exata:
            saida.append(exata[d.chaves[i]])
            continue
        melhor, nota = -1, 0.0
        for w in sorted(palavras(d.descs[i])):
            c = cont.get(w)
            if c:
                cat, q = c.most_common(1)[0]
                s = q / (sum(c.values()) + k)
                if s > nota:
                    melhor, nota = cat, s
        pal = melhor if nota >= tau else -1
        mod = mapear(classe_do_extrato(d.descs[i]), d.cats)
        a, b = (pal, mod) if ordem == "palavras" else (mod, pal)
        saida.append(a if a >= 0 else b)
    return np.array(saida)


def finia(d, n, resto, cc):
    _, prior, pp = av.prever_app(d, n, cc)
    memo = av.prever_memoria(d, n, resto)
    p, hit = av.aplicar_memoria(av.mistura(pp[cc["epocas"]], prior, n, cc["alfaK"]), memo)
    pred = p.argmax(axis=1)
    sugere = hit | ((p.max(axis=1) >= cc["limiarSugestao"]) & av.pode_sugerir(d, n, pred))
    return np.where(sugere, pred, -1)


def medir(preds, y):
    p, y = np.concatenate(preds), np.concatenate(y)
    f = p >= 0
    return (p == y).mean(), (f & (p != y)).mean(), (~f).mean()


cfg = av.carregar_config()
val, teste = dividir_validacao_teste(gerar_usuarios(42), 42)
dv = av._dados(val, cfg)
dt = av._dados(teste, cfg)

print("== ajuste na validação (acerto - erro, média das n) ==")
melhor = None
for ordem in ("palavras", "modelo"):
    for k in (0.5, 1, 2):
        for tau in (0.4, 0.5, 0.6, 0.7, 0.8):
            notas = []
            for n in (5, 20, 50, 100):
                pr, yy = [], []
                for d in dv:
                    resto = np.arange(n, len(d.y))
                    pr.append(novo(d, n, resto, k, tau, ordem)); yy.append(d.y[resto])
                ac, er, _ = medir(pr, yy)
                notas.append(ac - er)
            nota = float(np.mean(notas))
            if melhor is None or nota > melhor[0]:
                melhor = (nota, ordem, k, tau)
            print(f"ordem={ordem} k={k} tau={tau}: {nota:.3f}")
_, ordem, k, tau = melhor
print("escolhido:", ordem, k, tau)

print("\n== teste (15 usuários): acerto / erro / sem sugestão ==")
for n in av.NS:
    r = {"FinIA": ([], []), "Novo": ([], []), "Novo sem palavras": ([], [])}
    por_esq = {}
    for d in dt:
        resto = np.arange(n, len(d.y))
        for nome, p in (("FinIA", finia(d, n, resto, cfg["classificador"])), ("Novo", novo(d, n, resto, k, tau, ordem)),
                        ("Novo sem palavras", novo(d, n, resto, k, 9, ordem))):
            r[nome][0].append(p); r[nome][1].append(d.y[resto])
    linha = f"n={n:3}: "
    for nome, (p, y) in r.items():
        ac, er, sem = medir(p, y)
        linha += f"| {nome}: {ac:.3f} / {er:.3f} / {sem:.3f} "
    print(linha)
