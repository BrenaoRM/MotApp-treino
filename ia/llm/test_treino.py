import json
from pathlib import Path

import pytest

import exportar_gguf as ex
import treinar_lora as tl


class TokFalso:
    """1 token por caractere (ord); <|im_end|> vira um único token 9999."""
    def __call__(self, texto, add_special_tokens=False):
        ids, i = [], 0
        while i < len(texto):
            if texto.startswith(tl.FIM_DE_TURNO, i):
                ids.append(9999)
                i += len(tl.FIM_DE_TURNO)
            else:
                ids.append(ord(texto[i]))
                i += 1
        return {"input_ids": ids}


def test_mascara_so_conta_a_saida_e_o_fim_de_turno():
    ids, labels = tl.tokenizar_exemplo(TokFalso(), "ab\n", "xy")
    assert ids == [97, 98, 10, 120, 121, 9999]
    assert labels == [-100, -100, -100, 120, 121, 9999]


def test_exemplo_longo_demais_e_descartado_sem_cortar():
    assert tl.tokenizar_exemplo(TokFalso(), "a" * 10, "b" * 5, contexto=15) is None
    assert tl.tokenizar_exemplo(TokFalso(), "a" * 10, "b" * 5, contexto=16) is not None
    lista, descartados = tl.tokenizar_conjunto(
        TokFalso(), [{"prompt": "a", "saida": "b"}, {"prompt": "a" * 2000, "saida": "b"}])
    assert len(lista) == 1 and descartados == 1


def test_juntar_lote_padding():
    lote = [{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}]
    r = tl.juntar_lote(lote, pad_id=0)
    assert r["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert r["labels"] == [[-100, 2, 3], [4, -100, -100]]
    assert r["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_mistura_e_leitura(tmp_path):
    def grava(nome, n, tag):
        linhas = "".join(json.dumps({"prompt": "%s%d" % (tag, i), "saida": "s"}) + "\n" for i in range(n))
        (tmp_path / nome).write_text(linhas + "\n", encoding="utf-8")
    grava("plano_treino.jsonl", 6, "p")
    grava("resposta_treino.jsonl", 4, "r")
    grava("plano_valid.jsonl", 3, "pv")
    grava("resposta_valid.jsonl", 2, "rv")
    treino, valid = tl.carregar_dados(dir_dados=tmp_path)
    assert len(treino) == 10 and len(valid) == 5
    assert {x["prompt"][0] for x in treino} == {"p", "r"}
    assert [x["prompt"][0] for x in treino] != ["p"] * 6 + ["r"] * 4  # embaralhou
    assert tl.carregar_dados(dir_dados=tmp_path) == (treino, valid)  # determinístico
    t2, v2 = tl.carregar_dados(max_exemplos=3, max_valid=2, dir_dados=tmp_path)
    assert (len(t2), len(v2)) == (3, 2)


def test_passos_e_config_de_vram():
    assert tl.CONFIG["4B"] == (1, 16, True)
    for lote, acum, _ in tl.CONFIG.values():
        assert lote * acum == 16
    assert tl.passos_por_epoca(12000, 1, 16) == 750
    assert tl.passos_de_avaliacao(12000, 1, 16) == 187
    assert tl.passos_de_avaliacao(10, 8, 2) == 10


def test_ultimo_checkpoint(tmp_path):
    assert tl.ultimo_checkpoint(tmp_path) is None
    for n in (100, 20, 300):
        (tmp_path / ("checkpoint-%d" % n)).mkdir()
        (tmp_path / ("checkpoint-%d" % n) / "trainer_state.json").write_text("{}")
    (tmp_path / "checkpoint-400").mkdir()  # incompleto (sem trainer_state): ignorado
    assert tl.ultimo_checkpoint(tmp_path).endswith("checkpoint-300")


def test_cli_do_treino():
    with pytest.raises(SystemExit):
        tl.main(["--base", "9B", "--saida", "x"])
    with pytest.raises(SystemExit):
        tl.main([])


def test_divisao_por_tamanho():
    assert not ex.precisa_dividir(ex.LIMITE_PARTE)
    assert ex.precisa_dividir(ex.LIMITE_PARTE + 1)


def test_exportar_cli_e_utilitarios(tmp_path):
    with pytest.raises(SystemExit):
        ex.main([])
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "X/y"}))
    assert ex.base_do_adaptador(tmp_path) == "X/y"
    arq = tmp_path / "a.bin"
    arq.write_bytes(b"abc")
    assert ex.sha256(arq) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert "sha256 ba7816" in ex.relatorio([arq])[0]


def test_orquestracao_reconhece_linha_final_do_gerador():
    import rodar_treinos as rt
    assert rt.LINHA_FINAL.match("{'tentativas': 7000, 'aprovadas': 6500, 'rejeicoes': {}, 'fatos_pulados': 3}")
    assert not rt.LINHA_FINAL.match("[respostas] tentativas 288  aprovadas 257 (89%)")
    assert [n for n, _ in rt.MODOS] == ["rapida", "media", "inteligente", "completa"]
    assert dict(rt.MODOS) == {"rapida": "0.6B", "media": "1.7B", "inteligente": "Qwen3.5-2B", "completa": "Qwen3.5-4B"}
    assert tl.CONFIG["Qwen3.5-4B"] == (1, 16, True)
    assert rt.escolher_modos("completa") == [("completa", "Qwen3.5-4B")]


@pytest.mark.parametrize("base", sorted(tl.CONFIG))
def test_training_arguments_validos_para_as_tres_bases(base, tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "_SEM_GPU", True)
    lote, acum, _ = tl.CONFIG[base]
    a = tl.montar_args(tmp_path, lote, acum, 12000)
    assert a.per_device_train_batch_size * a.gradient_accumulation_steps == 16
    assert a.per_device_eval_batch_size == tl.EVAL_LOTE <= 2
    assert a.warmup_steps == 0.03 and a.train_sampling_strategy == "group_by_length"
    assert a.eval_steps == a.save_steps and a.load_best_model_at_end
    assert tl.montar_args(tmp_path, lote, acum, 400, passos=20).max_steps == 20


def test_oom_retry_mantem_o_lote_efetivo():
    import rodar_treinos as rt
    assert rt.CONFIG_LOTE == {k: (v[0], v[1]) for k, v in tl.CONFIG.items()}


def test_so_treino_nao_funde_nem_avalia(monkeypatch, tmp_path):
    import rodar_treinos as rt
    chamadas = []
    for nome in ("LORA", "GGUF", "RESULTADOS"):
        monkeypatch.setattr(rt, nome, tmp_path / nome)
    monkeypatch.setattr(rt, "etapa", lambda nome, cmd, saida_log=None: chamadas.append(nome) or 0)
    rt.modo("completa", "Qwen3.5-4B", so_treino=True)
    assert chamadas == ["completa treino (Qwen3.5-4B)"]


def test_falta_de_memoria_no_lote_minimo_retoma_do_checkpoint(monkeypatch, tmp_path):
    import rodar_treinos as rt
    codigos = iter([3, 0])
    chamadas = []
    for nome in ("LORA", "GGUF", "RESULTADOS"):
        monkeypatch.setattr(rt, nome, tmp_path / nome)
    monkeypatch.setattr(rt, "etapa", lambda nome, cmd, saida_log=None: chamadas.append(nome) or next(codigos))
    monkeypatch.setattr(rt, "ESPERA_OOM", 0)
    rt.modo("completa", "Qwen3.5-4B", so_treino=True)
    assert len(chamadas) == 2 and "retomada 2" in chamadas[1] and "lote/2" not in chamadas[1]


def test_adaptador_de_cada_modo_usa_a_base_dele():
    import rodar_tudo
    quatro = [" ".join(map(str, c)) for c in rodar_tudo.comandos_do_adaptador("completa")]
    assert "completa" in quatro[0] and "motapp-completa-adaptador.gguf" in quatro[0] and "qwen35-4b-base-q4km.gguf" in quatro[0]
    assert "qwen35-4b-base-q4km.gguf" in quatro[1] and "--nome completa-adaptador" in quatro[1]
    dois = " ".join(map(str, rodar_tudo.comandos_do_adaptador("inteligente")[0]))
    assert "qwen35-2b-base-q4km.gguf" in dois and "motapp-inteligente-adaptador.gguf" in dois



    assert ex.LIMITE_PARTE == 1900 * 1024 * 1024


def test_modos_padrao_sem_o_4b():
    import rodar_treinos as rt
    assert rt.escolher_modos(rt.MODOS_PADRAO) == [("rapida", "0.6B"), ("media", "1.7B")]
    assert rt.escolher_modos("inteligente") == [("inteligente", "Qwen3.5-2B")]
    assert "Qwen3.5-2B" in tl.CONFIG
    assert tl.dir_base("0.6B").name == "Qwen3-0.6B" and tl.dir_base("Qwen3.5-2B").name == "Qwen3.5-2B"
    with pytest.raises(SystemExit):
        rt.escolher_modos("xyz")


def test_exportar_adaptador_gera_base_uma_vez_e_o_adaptador(tmp_path, monkeypatch):
    comandos = []

    def falso(cmd):
        cmd = [str(c) for c in cmd]
        comandos.append(cmd)
        saida = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[-2]
        Path(saida).write_bytes(b"x")

    monkeypatch.setattr(ex, "_rodar", falso)
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text('{"base_model_name_or_path": "B"}', encoding="utf-8")
    base, adaptador = tmp_path / "base.gguf", tmp_path / "ajuste.gguf"
    assert ex.exportar_adaptador(lora, adaptador, base) == [base, adaptador]
    assert len(comandos) == 3 and "convert_lora_to_gguf.py" in comandos[2][1] and comandos[1][-1] == "Q4_K_M"
    comandos.clear()
    ex.exportar_adaptador(lora, adaptador, base)  # a base não é refeita; o adaptador sim
    assert len(comandos) == 1 and "convert_lora_to_gguf.py" in comandos[0][1]


# ---------------------------------------------------------------- contrato 5: conversa inteira, perda só nas falas da IA

class TokComPosicoes(TokFalso):
    """TokFalso que também diz de onde saiu cada token; "ab" vira um token só, para atravessar fronteiras."""
    def __call__(self, texto, add_special_tokens=False, return_offsets_mapping=False):
        ids, posicoes, i = [], [], 0
        while i < len(texto):
            for pedaco, numero in ((tl.FIM_DE_TURNO, 9999), ("ab", 8888)):
                if texto.startswith(pedaco, i):
                    ids.append(numero)
                    posicoes.append((i, i + len(pedaco)))
                    i += len(pedaco)
                    break
            else:
                ids.append(ord(texto[i]))
                posicoes.append((i, i + 1))
                i += 1
        saida = {"input_ids": ids}
        if return_offsets_mapping:
            saida["offset_mapping"] = posicoes
        return saida


def test_conversa_so_conta_a_perda_nas_partes_da_ia():
    partes = [["P:", False], ["oi", True], ["u:", False], ["x" + tl.FIM_DE_TURNO, True]]
    ids, labels = tl.tokenizar_conversa(TokComPosicoes(), partes, contexto=100)
    assert ids == [80, 58, 111, 105, 117, 58, 120, 9999]
    assert labels == [-100, -100, 111, 105, -100, -100, 120, 9999]


def test_a_conversa_e_tokenizada_inteira_como_no_app():
    # "a" no fim de uma parte e "b" no começo da outra formam um token: vale o texto inteiro, e ele não é treinado
    ids, labels = tl.tokenizar_conversa(TokComPosicoes(), [["xa", False], ["bc", True]], contexto=100)
    assert ids == [120, 8888, 99] and labels == [-100, -100, 99]


def test_conversa_maior_que_o_contexto_ou_sem_fala_da_ia_fica_de_fora():
    tok = TokComPosicoes()
    assert tl.tokenizar_conversa(tok, [["x" * 10, False], ["y" * 5, True]], contexto=14) is None
    assert tl.tokenizar_conversa(tok, [["x" * 10, False], ["y" * 5, True]], contexto=15) is not None
    assert tl.tokenizar_conversa(tok, [["xx", False]], contexto=15) is None


def test_conjunto_aceita_conversas_e_exemplos_antigos():
    lista, descartados = tl.tokenizar_conjunto(
        TokComPosicoes(), [{"partes": [["p", False], ["r", True]]}, {"prompt": "p", "saida": "s"},
                           {"partes": [["z" * 2000, True]]}], contexto=50)
    assert len(lista) == 2 and descartados == 1


def _grava_conversas(pasta, cenarios):
    linhas = [json.dumps({"id": i, "cenario": c, "partes": [["p%d" % i, False], ["r", True]]})
              for i, c in enumerate(cenarios)]
    (pasta / "conversas5.jsonl").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def test_contrato5_separa_validacao_por_pessoa(tmp_path):
    cenarios = [c for c in range(200) for _ in range(3)]
    _grava_conversas(tmp_path, cenarios)
    treino, valid = tl.carregar_dados(dir_dados=tmp_path, contrato=5)
    pessoas_t, pessoas_v = {x["cenario"] for x in treino}, {x["cenario"] for x in valid}
    assert pessoas_v and not pessoas_t & pessoas_v and len(treino) + len(valid) == 600
    assert 0.02 <= len(valid) / 600 <= 0.08
    assert [x["id"] for x in treino][:20] != sorted(x["id"] for x in treino)[:20]  # embaralhou
    assert tl.carregar_dados(dir_dados=tmp_path, contrato=5) == (treino, valid)
    assert [len(v) for v in tl.carregar_dados(5, 2, tmp_path, contrato=5)] == [5, 2]


def test_contrato5_usa_contexto_maior_e_lote_pequeno():
    assert tl.CONTEXTOS == {4: 1024, 5: 3072}
    assert tl.config_de("Qwen3.5-2B", 4) == (2, 8, True)
    lote, acum, checkpointing = tl.config_de("Qwen3.5-2B", 5)
    assert lote == 1 and lote * acum == 16 and checkpointing


def test_dry_run_do_contrato5(tmp_path, monkeypatch):
    import transformers
    _grava_conversas(tmp_path, [c for c in range(100)])

    class Tok(TokComPosicoes):
        pad_token_id, eos_token_id = 0, 1

    monkeypatch.setattr(tl, "GERADOS", tmp_path)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(tl, "_SEM_GPU", True)
    ditas = []
    tl.treinar("Qwen3.5-2B", tmp_path / "saida", dry_run=True, contrato=5, log=ditas.append)
    assert "[dry-run] ok" in ditas[-1] and "lote 1 x 16" in ditas[-1]


def test_precisao_dos_pesos_escolhida_na_linha_de_comando(monkeypatch, tmp_path):
    vistos = {}
    monkeypatch.setattr(tl, "treinar", lambda *a, **k: vistos.update(k))
    tl.main(["--base", "Qwen3.5-2B", "--saida", str(tmp_path), "--contrato", "5", "--bits", "16"])
    assert vistos["contrato"] == 5 and vistos["bits"] == 16
    tl.main(["--base", "0.6B", "--saida", str(tmp_path)])
    assert vistos["contrato"] == 4 and vistos["bits"] == 4



def test_precisao_da_conta_segue_a_placa(tmp_path, monkeypatch):
    # a RTX 4050 do dono (arquitetura 8) faz bf16; a T4 do Kaggle (arquitetura 7) só fp16
    assert tl.precisao_da_conta(8) == {"bf16": True, "fp16": False}
    assert tl.precisao_da_conta(7) == {"bf16": False, "fp16": True}
    monkeypatch.setattr(tl, "_SEM_GPU", True)
    a = tl.montar_args(tmp_path, 1, 16, 4608, contrato=5)
    assert a.bf16 and not a.fp16
