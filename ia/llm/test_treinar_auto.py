"""O encadeamento depois da geração: esperar, medir a memória, escolher a precisão, treinar, exportar e avaliar."""
import pytest

import treinar_auto as ta
import treinar_lora as tl


def medida(ok=True, segundos=10.0, pico=5.0):
    return {"ok": ok, "segundos_por_passo": segundos, "pico_gb": pico}


def test_passos_totais_do_treino():
    # 4.608 conversas de treino, lote efetivo 16, 2 épocas
    assert ta.passos_totais(4608) == 576


def test_16_bits_quando_cabe_e_o_tempo_e_aceitavel():
    assert ta.escolher({16: medida(segundos=60)}, 576) == 16


@pytest.mark.parametrize("m16", [medida(ok=False), medida(pico=6.4), medida(segundos=200)])
def test_4_bits_quando_16_nao_serve(m16):
    assert ta.escolher({16: m16, 4: medida()}, 576) == 4


def test_so_mede_4_bits_se_16_nao_servir():
    pedidas = []

    def medir(bits):
        pedidas.append(bits)
        return medida()

    assert ta.escolher_medindo(medir, 576) == (16, {16: medida()}) and pedidas == [16]
    pedidas.clear()
    assert ta.escolher_medindo(lambda b: pedidas.append(b) or medida(ok=b == 4), 576)[0] == 4 and pedidas == [16, 4]


def test_16_lento_ainda_vale_se_4_falhar_e_nada_serve_se_os_dois_falharem():
    assert ta.escolher({16: medida(segundos=200), 4: medida(ok=False)}, 576) == 16
    assert ta.escolher({16: medida(ok=False), 4: medida(ok=False)}, 576) is None


def test_le_a_medida_do_log_do_treino():
    log = ("2026-12-02 03:00:00 [treino] base Qwen3.5-2B\n"
           "2026-12-02 03:05:00 " + tl.LINHA_DA_MEDIDA % (12.34, 5.61) + "\n")
    assert ta.ler_medida(log, 0) == {"ok": True, "segundos_por_passo": 12.3, "pico_gb": 5.61}
    assert ta.ler_medida(log, 3)["ok"] is False and ta.ler_medida("sem medida", 0)["ok"] is False


@pytest.mark.parametrize("fim,esperado", [("completa 4800\n", 4800), ("INTERROMPIDA 4500\n", 4500),
                                          ("INTERROMPIDA 900\n", None)])
def test_so_treina_com_conversas_suficientes(tmp_path, fim, esperado):
    arq = tmp_path / "geracao.fim"
    arq.write_text(fim, encoding="utf-8")
    assert ta.esperar_geracao(arq, dormir=lambda s: None) == esperado


def test_espera_a_geracao_terminar(tmp_path):
    arq = tmp_path / "geracao.fim"
    voltas = []

    def dormir(s):
        voltas.append(s)
        if len(voltas) == 3:
            arq.write_text("completa 4800\n", encoding="utf-8")

    assert ta.esperar_geracao(arq, dormir=dormir) == 4800 and len(voltas) == 3


def test_treino_que_cai_e_retomado_e_desiste_depois_de_varias_quedas():
    codigos = iter([1, 3, 0])
    assert ta.insistir(lambda: next(codigos), dormir=lambda s: None) is True
    assert ta.insistir(lambda: 1, tentativas=3, dormir=lambda s: None) is False


def test_contrato5_avalia_com_lote_1_e_registra_a_medida(tmp_path, monkeypatch):
    monkeypatch.setattr(tl, "_SEM_GPU", True)
    assert tl.montar_args(tmp_path, 1, 16, 4608, contrato=5).per_device_eval_batch_size == 1
    assert tl.montar_args(tmp_path, 2, 8, 4608).per_device_eval_batch_size == tl.EVAL_LOTE
    assert tl.mediana_da_segunda_metade([100.0, 90.0, 10.0, 12.0]) == 11.0
    assert tl.LINHA_DA_MEDIDA.count("%") == 2
