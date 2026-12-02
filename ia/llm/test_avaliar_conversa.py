"""A avaliação da conversa do contrato 5 sobre pessoas que não entraram no treino, com um modelo falso."""
import random

import avaliar_conversa as ac
import gerar_conversas as gc
from test_gerar_conversas import CENARIO, Professor


def conversas(*tipos, semente=1):
    c = gc.montar_conversa(CENARIO, list(tipos), Professor(), random.Random(semente))
    assert c
    return [{"id": 0, **c}]


def perfeito(conversa):
    """Um modelo que devolve exatamente o que está na conversa."""
    texto = "".join(p[0] for p in conversa["partes"])

    def gerar(prompt):
        assert texto.startswith(prompt)
        for p, treina in conversa["partes"]:
            if treina and texto[len(prompt):].startswith(p):
                return p.split("<|im_end|>")[0]
        raise AssertionError("o prompt não termina antes de uma fala da IA")

    return gerar


def avaliar(lista, gerar):
    return ac.avaliar(lista, {CENARIO["id"]: CENARIO}, gerar)


def test_modelo_perfeito_acerta_tudo():
    lista = conversas("consulta", "resumo", "falta")
    r = avaliar(lista, perfeito(lista[0]))
    assert r["consultas"]["total"] >= 2 and r["consultas"]["exatas"] == r["consultas"]["total"]
    assert r["consultas"]["funcao_certa"] == r["consultas"]["total"] and r["falas"]["consulta_a_toa"] == 0
    assert r["numeros"]["frases"] >= 1 and r["numeros"]["conferidas"] == r["numeros"]["frases"]
    assert r["falta"] == {"total": 1, "perguntou": 1}
    assert ac.taxas(r)["plano_exato"] == 1.0 and ac.taxas(r)["fidelidade"] == 1.0


def test_numero_inventado_conta_contra_a_fidelidade():
    lista = conversas("consulta")
    certo = perfeito(lista[0])
    r = avaliar(lista, lambda p: certo(p) if "<tool_call>" in certo(p) else "Em outubro foram R$ 999 em Lazer.")
    assert r["numeros"] == {"frases": 1, "conferidas": 0} and r["exemplos"]["numero"]


def test_consulta_errada_ou_que_faltou_conta_contra_o_plano():
    lista = conversas("consulta")
    r = avaliar(lista, lambda p: "Em outubro foram R$ 320 em Lazer.")
    assert r["consultas"] == {"total": 1, "funcao_certa": 0, "exatas": 0} and r["exemplos"]["consulta"]


def test_consulta_a_toa_e_contada():
    lista = conversas("leve")
    chamada = "<tool_call>\n<function=metas>\n</function>\n</tool_call>"
    r = avaliar(lista, lambda p: chamada)
    assert r["falas"]["total"] == 1 and r["falas"]["consulta_a_toa"] == 1


def test_resumo_mede_a_variedade_dos_comecos():
    lista = conversas("leve")
    r = avaliar(lista, lambda p: "Tudo ótimo por aqui com você!")
    assert ac.taxas(r)["comecos_top10"] == 1.0
    texto = ac.relatorio(r)
    assert "Plano exato" in texto and "Fidelidade" in texto and "Pergunta o que falta" in texto


def test_comando_inteiro_usa_a_resposta_do_servidor_de_verdade(tmp_path, monkeypatch):
    import json

    import avaliar_llm

    class Resposta:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": " Tudo certo por aqui. ", "timings": {"predicted_n": 5, "predicted_ms": 10.0}}

    monkeypatch.setattr(avaliar_llm.requests, "post", lambda *a, **k: Resposta())
    monkeypatch.setattr(avaliar_llm.Servidor, "__enter__", lambda self: self)
    monkeypatch.setattr(avaliar_llm.Servidor, "__exit__", lambda self, *a: None)
    lista = [{**conversas("leve")[0], "cenario": 0}]
    (tmp_path / "conversas5.jsonl").write_text(json.dumps(lista[0]) + "\n", encoding="utf-8")
    (tmp_path / "cenarios5.jsonl").write_text(json.dumps(CENARIO) + "\n", encoding="utf-8")
    ac.main(["--modelo", "base.gguf", "--dados", str(tmp_path), "--saida", str(tmp_path / "avaliacao5")])
    r = json.loads((tmp_path / "avaliacao5.json").read_text(encoding="utf-8"))
    assert r["falas"]["total"] == 1 and r["comecos"] == {"tudo certo por aqui": 1}
