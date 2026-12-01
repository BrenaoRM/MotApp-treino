"""Contrato 5: conversa contínua no formato do Qwen, com chamadas de função em XML.

Os textos e a gramática daqui batem byte a byte com ContratoCinco.kt (goldens em app/src/test/resources/ia/llm).
Diferença do template oficial, de propósito: o <think> vazio fica em todas as falas do assistente, para o começo já
processado nunca mudar.
"""
import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import APP  # noqa: E402

CONTRATO = APP / "app/src/main/assets/ia/llm/contrato5.json"
MAX_CHAMADAS = 4
MESES_NA_GRAMATICA = 24
ANOS_NA_GRAMATICA = 3
ULTIMOS_MAXIMO = 60
ABRE_RESPOSTA = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
FIM = "<|im_end|>\n"
SO_DE_GASTO = ("simular", "posso_gastar")

_CHAMADA = re.compile(r"<tool_call>\s*<function=([a-z_]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAMETRO = re.compile(r"<parameter=([a-z_]+)>(.*?)</parameter>", re.DOTALL)
_MES = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")
_VALOR = re.compile(r"[0-9]{1,9}(\.[0-9]{1,2})?")
_INTEIRO = re.compile(r"[0-9]{1,3}")
_DATA = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def carregar() -> dict:
    return json.loads(CONTRATO.read_text(encoding="utf-8"))


def funcoes() -> list:
    """Uma descrição curta por função, na ordem do contrato; cada uma vira uma linha JSON do bloco <tools>."""
    contrato = carregar()
    saida = []
    for f in contrato["ferramentas"]:
        funcao = {"name": f["nome"], "description": f["descricao"]}
        if f["parametros"]:
            funcao["parameters"] = {n: contrato["parametros"][n]["descricao"] for n in f["parametros"]}
        if f["obrigatorios"]:
            funcao["required"] = f["obrigatorios"]
        saida.append(funcao)
    return saida


def prefixo(resumo: str) -> str:
    """O turno de sistema: funções, como chamar, instruções e o resumo da pessoa."""
    contrato = carregar()
    linhas = "".join("\n" + json.dumps(f, ensure_ascii=False) for f in funcoes())
    conteudo = (contrato["sistema"] + "\n\n" + resumo).strip()
    return ("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>" + linhas
            + "\n</tools>\n\n" + contrato["como_chamar"] + "\n\n" + conteudo + FIM)


def turno_do_usuario(texto: str) -> str:
    return "<|im_start|>user\n" + texto.strip() + FIM


def turno_do_assistente(conteudo: str, chamadas=()) -> str:
    """chamadas = [{"f": nome, "args": {nome: valor}}]"""
    conteudo = conteudo.strip()
    texto = ABRE_RESPOSTA + conteudo
    for i, c in enumerate(chamadas):
        antes = ("\n\n" if conteudo else "") if i == 0 else "\n"
        parametros = "".join("<parameter=" + k + ">\n" + v + "\n</parameter>\n" for k, v in c["args"].items())
        texto += antes + "<tool_call>\n<function=" + c["f"] + ">\n" + parametros + "</function>\n</tool_call>"
    return texto + FIM


def turno_dos_resultados(resultados) -> str:
    return ("<|im_start|>user"
            + "".join("\n<tool_response>\n" + r.strip() + "\n</tool_response>" for r in resultados) + FIM)


def ler_chamadas(texto: str) -> list:
    """As chamadas completas do texto (até MAX_CHAMADAS); parâmetro que a função não tem é descartado."""
    parametros = {f["nome"]: f["parametros"] for f in carregar()["ferramentas"]}
    saida = []
    for nome, corpo in _CHAMADA.findall(texto)[:MAX_CHAMADAS]:
        conhecidos = parametros.get(nome)
        args = {k: v.strip() for k, v in _PARAMETRO.findall(corpo) if conhecidos is None or k in conhecidos}
        saida.append({"f": nome, "args": args})
    return saida


def _data_valida(v: str) -> bool:
    if not _DATA.fullmatch(v):
        return False
    try:
        datetime.date.fromisoformat(v)
    except ValueError:
        return False
    return True


def _valido(funcao, regra, v, valores, gastos, ganhos, cartoes) -> bool:
    if regra == "periodo":
        if v in valores["periodo"] or _MES.fullmatch(v) or re.fullmatch(r"[0-9]{4}", v):
            return True
        n = re.fullmatch(r"ultimos_([0-9]{1,2})", v)
        return bool(n) and 1 <= int(n.group(1)) <= ULTIMOS_MAXIMO
    if regra == "mes":
        return v in ("atual", "anterior") or (v == "proximo" and funcao == "fatura") or bool(_MES.fullmatch(v))
    if regra == "categoria":
        return v in (gastos if funcao in SO_DE_GASTO else list(gastos) + list(ganhos))
    if regra == "cartao":
        return v in cartoes
    if regra == "dia":
        return bool(_INTEIRO.fullmatch(v)) and 1 <= int(v) <= 31
    if regra == "percentual":
        return bool(_INTEIRO.fullmatch(v)) and 1 <= int(v) <= 100
    if regra == "valor":
        return bool(_VALOR.fullmatch(v)) and float(v) > 0
    if regra == "texto":
        return 1 <= len(v) <= 30
    if regra == "booleano":
        return v in ("true", "false")
    if regra == "data":
        return v in ("hoje", "ontem") or _data_valida(v)
    return v in valores[regra]


def problema(chamada: dict, gastos, ganhos, cartoes):
    """None = pode executar; senão o texto que volta como resultado ("FALTA: periodo", "ERRO: dia inválido")."""
    contrato = carregar()
    f = next((x for x in contrato["ferramentas"] if x["nome"] == chamada["f"]), None)
    if f is None:
        return "ERRO: função desconhecida"
    args = chamada["args"]
    for nome in f["obrigatorios"]:
        if not args.get(nome):
            return "FALTA: " + nome
    if f["nome"] == "fatura" and not args.get("cartao") and len(cartoes) > 1:
        return "FALTA: cartao"
    for nome in f["parametros"]:
        if nome in args and not _valido(f["nome"], contrato["parametros"][nome]["regra"], args[nome],
                                        contrato["valores"], gastos, ganhos, cartoes):
            return "ERRO: " + nome + " inválido"
    return None


def _gbnf(literal: str) -> str:
    return '"' + literal.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'


def _opcoes(lista) -> str:
    return " | ".join(_gbnf(v) for v in lista)


def _meses_ate(mes_atual: str) -> list:
    ano, mes = (int(x) for x in mes_atual.split("-"))
    saida = []
    for _ in range(MESES_NA_GRAMATICA):
        saida.append("%04d-%02d" % (ano, mes))
        mes -= 1
        if mes == 0:
            mes, ano = 12, ano - 1
    return saida


def gramatica(mes_atual, gastos, ganhos, cartoes) -> str:
    """Vale a partir de <tool_call>. Todo parâmetro é opcional: quando falta um obrigatório, o app devolve FALTA."""
    contrato = carregar()
    valores = contrato["valores"]
    categorias = list(dict.fromkeys(list(gastos) + list(ganhos)))
    sem = ([] if categorias else ["categoria"]) + ([] if cartoes else ["cartao"])
    ferramentas = contrato["ferramentas"]
    regras = ["root ::= chamada (" + _gbnf("\n") + " chamada){0," + str(MAX_CHAMADAS - 1) + "}",
              "chamada ::= " + _gbnf("<tool_call>\n") + " funcao " + _gbnf("\n</tool_call>"),
              "funcao ::= " + " | ".join("f-" + f["nome"].replace("_", "-") for f in ferramentas)]
    for f in ferramentas:
        corpo = _gbnf("<function=" + f["nome"] + ">\n")
        for nome in f["parametros"]:
            if nome in sem:
                continue
            regra = contrato["parametros"][nome]["regra"]
            if f["nome"] == "fatura" and nome == "mes":
                regra = "mes-fatura"
            corpo += (" (" + _gbnf("<parameter=" + nome + ">\n") + " " + regra.replace("_", "-") + " "
                      + _gbnf("\n</parameter>\n") + ")?")
        regras.append("f-" + f["nome"].replace("_", "-") + " ::= " + corpo + " " + _gbnf("</function>"))
    meses = _meses_ate(mes_atual)
    anos = [str(int(mes_atual[:4]) - i) for i in range(ANOS_NA_GRAMATICA)]
    regras.append("periodo ::= " + _opcoes(valores["periodo"]) + " | " + _gbnf("ultimos_") + " ultimos | "
                  + _opcoes(anos + meses))
    regras.append('ultimos ::= "60" | [1-5] [0-9] | [1-9]')
    regras.append("mes ::= " + _opcoes(["atual", "anterior"] + meses))
    regras.append("mes-fatura ::= " + _gbnf("proximo") + " | mes")
    for nome in ("tipo", "agrupar", "medida", "pagamento", "dia_semana"):
        regras.append(nome.replace("_", "-") + " ::= " + _opcoes(valores[nome]))
    regras.append('dia ::= "3" [0-1] | [1-2] [0-9] | [1-9]')
    regras.append('percentual ::= "100" | [1-9] [0-9]?')
    regras.append('valor ::= [1-9] [0-9]{0,8} ("." [0-9] [0-9])?')
    regras.append(r'texto ::= [^<\x00-\x1F]{1,30}')
    regras.append('booleano ::= "true" | "false"')
    regras.append('data ::= "hoje" | "ontem" | "20" [0-9] [0-9] "-" [0-1] [0-9] "-" [0-3] [0-9]')
    if categorias:
        regras.append("categoria ::= " + _opcoes(categorias))
    if cartoes:
        regras.append("cartao ::= " + _opcoes(cartoes))
    return "\n".join(regras) + "\n"
