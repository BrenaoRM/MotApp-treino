"""Contrato 5: conversa no formato do Qwen, chamadas em XML. App e Python batem byte a byte (goldens)."""
import json
from pathlib import Path

import jinja2

import contrato5

RAIZ = Path(__file__).resolve().parents[2]
GOLDEN = RAIZ / "app/src/test/resources/ia/llm"

MES = "2026-11"
GASTOS = ["Comida", "Lazer"]
GANHOS = ["Salário"]
CARTOES = ["Nubank", "Inter"]
RESUMO = "RESUMO (valores em reais)\nHoje: 20/11/2026. Mês aberto: novembro."
CHAMADAS = [{"f": "fatura", "args": {"cartao": "Nubank"}}, {"f": "metas", "args": {}}]
RESULTADOS = ["Fatura de novembro: Nubank R$ 120.", "Suas metas: Viagem R$ 1.200 de R$ 5.000."]


def confere(nome, texto, request):
    caminho = GOLDEN / nome
    if request.config.getoption("--atualizar-golden"):
        caminho.write_bytes(texto.encode("utf-8"))
    assert caminho.read_bytes().decode("utf-8") == texto


def conversa():
    return (contrato5.prefixo(RESUMO)
            + contrato5.turno_do_usuario("como tá meu mês?")
            + contrato5.turno_do_assistente("", CHAMADAS)
            + contrato5.turno_dos_resultados(RESULTADOS)
            + contrato5.turno_do_assistente("A fatura é de R$ 120.")
            + contrato5.ABRE_RESPOSTA)


def test_igual_ao_template_do_qwen():
    """Com uma pergunta só, o template oficial também mantém o <think> vazio em todas as falas."""
    ambiente = jinja2.Environment()
    ambiente.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    ambiente.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    template = ambiente.from_string((GOLDEN / "chat_template_qwen35.jinja").read_text(encoding="utf-8"))
    mensagens = [
        {"role": "system", "content": contrato5.carregar()["sistema"] + "\n\n" + RESUMO},
        {"role": "user", "content": "como tá meu mês?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": c["f"], "arguments": c["args"]}} for c in CHAMADAS]},
        {"role": "tool", "content": RESULTADOS[0]},
        {"role": "tool", "content": RESULTADOS[1]},
        {"role": "assistant", "content": "A fatura é de R$ 120."},
    ]
    oficial = template.render(messages=mensagens, tools=contrato5.funcoes(), add_generation_prompt=True)
    assert conversa() == oficial


def test_golden_da_conversa(request):
    confere("prompt5.txt", conversa(), request)


def test_texto_antes_da_chamada_fica_na_mesma_fala():
    t = contrato5.turno_do_assistente("Vou olhar.", CHAMADAS[1:])
    assert "Vou olhar.\n\n<tool_call>\n<function=metas>\n</function>\n</tool_call><|im_end|>\n" in t


def test_gramatica_golden(request):
    confere("gramatica5.gbnf", contrato5.gramatica(MES, GASTOS, GANHOS, CARTOES), request)


def test_gramatica_deixa_omitir_obrigatorio_e_sem_nomes_o_campo_some():
    g = contrato5.gramatica(MES, [], [], [])
    assert "categoria ::=" not in g and "cartao ::=" not in g and "parameter=cartao" not in g
    assert 'f-consultar ::= "<function=consultar>\\n" ("<parameter=periodo>\\n"' in g


def casos():
    linhas = (GOLDEN / "chamadas5.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in linhas if l.strip()]


def test_leitor_nos_casos_compartilhados():
    for caso in casos():
        lidas = contrato5.ler_chamadas(caso["texto"])
        saida = [{"f": c["f"], "args": c["args"],
                  "problema": contrato5.problema(c, GASTOS, GANHOS, CARTOES)} for c in lidas]
        esperado = caso["esperado"]
        assert saida == esperado, caso["nome"]


def test_fatura_sem_cartao_vale_quando_so_ha_um():
    assert contrato5.problema({"f": "fatura", "args": {}}, GASTOS, GANHOS, ["Nubank"]) is None
