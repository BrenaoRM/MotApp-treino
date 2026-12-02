"""
Avalia o modelo do contrato 5 nas conversas de pessoas que não entraram no treino: em cada ponto em que a IA fala,
o modelo recebe a conversa até ali e a resposta dele é comparada com a esperada.

    python avaliar_conversa.py --modelo modelos/gguf/qwen35-2b-base-q4km.gguf --adaptador modelos/gguf/motapp-c5-adaptador.gguf

Mede: consulta (função certa e plano exato), consulta à toa, números conferidos pelo verificador (o mesmo do app),
se pergunta o que falta e a variedade dos começos de frase. O llama-server sobe na porta 8082 e é encerrado.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import contrato5
import gerar_conversas as gc
import treinar_lora as tl
import verificador

AQUI = Path(__file__).resolve().parent
GERADOS = AQUI / "dados" / "gerados"
EXEMPLOS_GUARDADOS = 25


def _pontos(conversa):
    """(prompt, fala esperada, número da troca) de cada trecho que a IA escreve na conversa."""
    prompt, troca = "", -1
    for texto, treina in conversa["partes"]:
        if treina:
            yield prompt, texto, troca
        elif texto.startswith("<|im_start|>user\n") and "<tool_response>" not in texto:
            troca += 1
        prompt += texto


def _plano(chamadas):
    return [(c["f"], tuple(sorted(c["args"].items()))) for c in chamadas]


def _fatos(cenario, conversa, prompt):
    """Os fatos em que o app se apoiaria até aquele ponto: resumo, resultados das consultas e números da pessoa."""
    fatos = [cenario["resumo"], gc.CONHECIMENTO]
    fatos += [x["resultado"] for x in cenario["chamadas"] if x["resultado"]["frase"] and x["resultado"]["frase"] in prompt]
    for troca in conversa["trocas"]:
        numeros = gc._NUMERO.findall(troca["pergunta"])
        if numeros and troca["pergunta"] in prompt:
            fatos.append({"ferramenta": "CONSULTAR", "periodo": None, "frase": "", "itens": [
                {"rotulo": None, "tipo": t, "valor": n} for n in numeros for t in ("reais", "porcento", "numero")]})
    return fatos


def avaliar(conversas, cenarios, gerar, log=None):
    r = {"conversas": len(conversas), "consultas": {"total": 0, "funcao_certa": 0, "exatas": 0},
         "falas": {"total": 0, "consulta_a_toa": 0}, "numeros": {"frases": 0, "conferidas": 0},
         "falta": {"total": 0, "perguntou": 0}, "comecos": {}, "respostas": 0,
         "exemplos": {"consulta": [], "numero": [], "a_toa": [], "falta": []}}
    comecos = Counter()

    def anotar(tipo, item):
        if len(r["exemplos"][tipo]) < EXEMPLOS_GUARDADOS:
            r["exemplos"][tipo].append(item)

    for n, conversa in enumerate(conversas, 1):
        cenario = cenarios[conversa["cenario"]]
        for prompt, esperado, i in _pontos(conversa):
            troca = conversa["trocas"][i]
            saiu = gerar(prompt).strip()
            quer, deu = contrato5.ler_chamadas(esperado), contrato5.ler_chamadas(saiu)
            pergunta = troca["pergunta"]
            if troca["tipo"] == "falta" and not quer:  # a fala em que a IA tem de perguntar o que falta
                r["falta"]["total"] += 1
                nomes = cenario["nomes"]
                falta_na_chamada = deu and all(str(contrato5.problema(c, nomes["gastos"], nomes["ganhos"], nomes["cartoes"])
                                                   or "").startswith("FALTA") for c in deu)
                if falta_na_chamada or (not deu and saiu.rstrip().endswith("?")):
                    r["falta"]["perguntou"] += 1
                else:
                    anotar("falta", [pergunta, saiu])
                continue
            if quer:
                if troca["tipo"] == "falta":  # a chamada incompleta que o app devolve: conta junto com a pergunta
                    continue
                r["consultas"]["total"] += 1
                r["consultas"]["funcao_certa"] += [c["f"] for c in deu] == [c["f"] for c in quer]
                if _plano(deu) == _plano(quer):
                    r["consultas"]["exatas"] += 1
                else:
                    anotar("consulta", [pergunta, _plano(quer), _plano(deu) or saiu])
                continue
            r["falas"]["total"] += 1
            if deu:
                r["falas"]["consulta_a_toa"] += 1
                anotar("a_toa", [pergunta, _plano(deu)])
                continue
            r["respostas"] += 1
            comecos[" ".join(gc._n(saiu).split()[:4])] += 1
            fatos, periodo = _fatos(cenario, conversa, prompt), None
            mes, ano = cenario["mes_atual"], int(cenario["hoje"][:4])
            for frase in verificador.frases(saiu):
                ok, periodo = verificador.verificar_frase(frase, fatos, periodo, mes, ano)
                if any(c.isdigit() for c in frase):
                    r["numeros"]["frases"] += 1
                    r["numeros"]["conferidas"] += ok
                    if not ok:
                        anotar("numero", [pergunta, frase])
        if log and n % 20 == 0:
            log("[avaliação] %d de %d conversas" % (n, len(conversas)))
    r["comecos"] = dict(comecos.most_common(10))
    return r


def taxas(r):
    def razao(a, b):
        return round(a / b, 4) if b else None

    return {"funcao_certa": razao(r["consultas"]["funcao_certa"], r["consultas"]["total"]),
            "plano_exato": razao(r["consultas"]["exatas"], r["consultas"]["total"]),
            "consulta_a_toa": razao(r["falas"]["consulta_a_toa"], r["falas"]["total"]),
            "fidelidade": razao(r["numeros"]["conferidas"], r["numeros"]["frases"]),
            "perguntou_o_que_falta": razao(r["falta"]["perguntou"], r["falta"]["total"]),
            "comecos_top10": razao(sum(r["comecos"].values()), r["respostas"])}


def relatorio(r):
    t = taxas(r)

    def p(x):
        return "-" if x is None else "%.1f%%" % (100 * x)

    linhas = ["# Avaliação da conversa (contrato 5)", "",
              "%d conversas de pessoas fora do treino." % r["conversas"], "",
              "| Medida | Resultado | Meta do plano |", "|---|---|---|",
              "| Função certa | %s de %d consultas | - |" % (p(t["funcao_certa"]), r["consultas"]["total"]),
              "| Plano exato | %s | 90%% ou mais |" % p(t["plano_exato"]),
              "| Consulta à toa | %s de %d falas | - |" % (p(t["consulta_a_toa"]), r["falas"]["total"]),
              "| Fidelidade (frases com número conferidas) | %s de %d | 97%% ou mais |" % (p(t["fidelidade"]),
                                                                                       r["numeros"]["frases"]),
              "| Pergunta o que falta | %s de %d | 90%% ou mais |" % (p(t["perguntou_o_que_falta"]), r["falta"]["total"]),
              "| Respostas nos 10 começos mais comuns | %s | 25%% ou menos |" % p(t["comecos_top10"]), ""]
    for tipo, itens in r["exemplos"].items():
        if itens:
            linhas += ["## Erros: %s" % tipo, ""] + ["- %s" % json.dumps(i, ensure_ascii=False) for i in itens] + [""]
    return "\n".join(linhas)


def main(argv=None):
    import avaliar_llm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--adaptador")
    ap.add_argument("--dados", default=str(GERADOS))
    ap.add_argument("--max-conversas", type=int, default=200)
    ap.add_argument("--saida", default=str(GERADOS / "avaliacao5"))
    a = ap.parse_args(argv)
    valid = tl.carregar_dados(max_valid=a.max_conversas, dir_dados=a.dados, contrato=5)[1]
    cenarios = {c["id"]: c for c in gc._ler(Path(a.dados) / "cenarios5.jsonl")}
    with avaliar_llm.Servidor(a.modelo, adaptador=a.adaptador, contexto=4096) as servidor:
        r = avaliar(valid, cenarios, lambda prompt: servidor.completar(prompt, n_predict=400)[0],
                    log=lambda m: print(m, flush=True))
    Path(a.saida + ".json").write_text(json.dumps({**r, "taxas": taxas(r)}, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.saida + ".md").write_text(relatorio(r), encoding="utf-8")
    print(relatorio(r).split("## ")[0])


if __name__ == "__main__":
    main()
