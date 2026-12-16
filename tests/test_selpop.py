"""Testes com dados sintéticos (não usam a base real). Correr: python -m pytest tests -q"""
import numpy as np
import pandas as pd
import pytest

from selpop.derive import _kdigo_patient, ckdepi2021
from selpop.match import match
from selpop.stats import smd_prop, table1, comparar_categorica, comparar_continua

T = lambda days: np.array([np.datetime64("2021-01-01") + np.timedelta64(d, "D") for d in days])


def test_ckdepi2021_reference_values():
    # valores de referência calculados à mão com a equação CKD-EPI 2021
    assert ckdepi2021([1.0], [50], [False])[0] == pytest.approx(91.7, abs=0.2)
    assert ckdepi2021([1.0], [50], [True])[0] == pytest.approx(68.8, abs=0.2)


def test_kdigo_rise_by_ratio_and_stage():
    t = T(range(5))
    hi = np.array([1.0, 1.0, 1.2, 2.1, 3.2]); lo = hi.copy()
    crit, stage, adm = _kdigo_patient(t, hi, lo, 2)
    assert crit.tolist() == [False, False, False, True, True]
    assert stage[3] == 2 and stage[4] == 3 and not adm


def test_kdigo_rise_by_03_in_48h():
    t = T(range(3)); hi = np.array([0.8, 0.9, 1.1]); lo = hi.copy()
    crit, _, _ = _kdigo_patient(t, hi, lo, 2)
    assert crit[2] and not crit[1]


def test_kdigo_present_at_admission():
    t = T(range(5)); hi = np.array([3.0, 2.5, 1.8, 1.2, 1.0]); lo = hi.copy()
    crit, _, adm = _kdigo_patient(t, hi, lo, 2)
    assert adm and not crit.any()


def test_kdigo_7day_window_excludes_old_nadir():
    t = T([0, 10]); hi = np.array([0.8, 1.3]); lo = hi.copy()   # subida de 0,5 mas 10 dias depois e <1,5×
    crit, _, _ = _kdigo_patient(t, hi, lo, 2)
    assert not crit.any()


def test_tests_choose_expected_methods():
    rng = np.random.default_rng(0)
    p, name = comparar_continua(rng.normal(0, 1, 40), rng.normal(0, 1, 40))
    assert name == "t de Student" and p > 0.01
    p, name = comparar_continua(rng.exponential(1, 40), rng.exponential(3, 40))
    assert name == "Mann–Whitney U" and p < 0.05
    p, name = comparar_categorica(np.array([[2, 8], [9, 1]]), rng)
    assert name == "Fisher exato"
    p, name = comparar_categorica(np.array([[30, 30], [32, 28]]), rng)
    assert name == "Qui-quadrado"


def test_smd_prop_sign():
    assert smd_prop(0.5, 0.2) > 0 and smd_prop(0.2, 0.5) < 0 and smd_prop(0.3, 0.3) == 0


def _toy():
    cases = pd.DataFrame({"id": [1, 2], "SEXO": [0, 1], "IDADE": [60, 70], "dia": [3, 5]})
    ctrl = pd.DataFrame({"id": [10, 10, 11, 12, 13, 14], "SEXO": [0, 0, 0, 1, 1, 1],
                         "IDADE": [61, 61, 75, 69, 90, 71], "dia": [3, 8, 3, 5, 5, 6]})
    return cases, ctrl


def test_match_respects_exact_caliper_and_uniqueness():
    cases, ctrl = _toy()
    spec = {"razao": 2, "etapas": [{"exato": ["SEXO"], "calibre": {"IDADE": 5, "dia": 2}}]}
    m = match(cases, ctrl, spec, "id", np.random.default_rng(1))
    assert m.controlo_id.is_unique                       # cada doente-controlo usado uma vez
    c1 = m[m.caso_id == 1]
    assert set(c1.controlo_id) == {10}                   # 11 falha o calibre de idade
    assert ctrl.loc[c1._row.iloc[0], "dia"] == 3         # escolhe o dia do controlo mais próximo
    assert set(m[m.caso_id == 2].controlo_id) == {12, 14}  # 13 falha o calibre de idade


def test_match_relaxed_stage_only_for_pending():
    cases, ctrl = _toy()
    spec = {"razao": 1, "etapas": [{"exato": ["SEXO"], "calibre": {"IDADE": 0.5}},
                                   {"exato": ["SEXO"], "calibre": {"IDADE": 2}}]}
    m = match(cases, ctrl, spec, "id", np.random.default_rng(1))
    assert m.set_index("caso_id").etapa.to_dict() == {1: 2, 2: 2}


def test_table1_flags_difference():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"x": rng.normal(10, 1, 50), "s": [1] * 40 + [0] * 10})
    b = pd.DataFrame({"x": rng.normal(13, 1, 50), "s": [1] * 25 + [0] * 25})
    t = table1(a, b, [{"col": "x", "tipo": "continua"}, {"col": "s", "tipo": "categorica"}], 0.05, rng)
    assert (t["Diferença significativa"] == "Sim").sum() == 2


def test_fisher_rxc_is_reproducible():
    t = np.array([[10, 1, 0, 4, 1, 1], [22, 6, 1, 0, 0, 4]])
    ps = {comparar_categorica(t, np.random.default_rng(i))[0] for i in range(3)}
    assert len(ps) == 1


def test_papel_and_log_smd():
    from selpop.stats import papel
    assert papel({"col": "x"}).startswith("Confundidor")
    assert papel({"col": "x", "papel": "preditor"}).startswith("Preditor")
    assert papel({"col": "x", "testar": False}) == "Descritiva"
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"t": np.exp(rng.normal(2, 1, 60))})
    b = pd.DataFrame({"t": np.exp(rng.normal(1, 1, 60))})
    raw = table1(a, b, [{"col": "t", "tipo": "continua"}], 0.05, rng)
    lg = table1(a, b, [{"col": "t", "tipo": "continua", "log": True}], 0.05, rng)
    assert lg.SMD.iloc[0] == pytest.approx(1.0, abs=0.35)   # diferença de 1 DP na escala log
    assert raw.SMD.iloc[0] != lg.SMD.iloc[0]


def test_predictors_do_not_drive_rebalance():
    """Um preditor com p < α não deve ser acrescentado ao emparelhamento."""
    from selpop.pipeline import select
    rng = np.random.default_rng(3)
    n = 60
    rows = []
    for pid in range(n):
        case = pid < 20
        rows.append({"id": pid, "SEXO": pid % 2, "IDADE": 60 + (pid % 7), "dia": 2, "pred": (5 if case else 1) + rng.normal(0, .5),
                     "is_case": case})
    df = pd.DataFrame(rows)
    cfg = {"estudo": {"semente": 1}, "dados": {"id": "id"},
           "grupos": {"casos": {"nome": "C", "doente": "is_case"}, "controlos": {"nome": "K", "doente": "not is_case"}},
           "emparelhamento": {"razao": 1, "etapas": [{"exato": ["SEXO"], "calibre": {"IDADE": 10}}],
                              "reequilibrar": {"ativo": True, "max_iter": 2, "candidatas": ["pred"]}},
           "equilibrio": {"alfa": 0.05, "variaveis": [{"col": "IDADE", "tipo": "continua"},
                                                       {"col": "pred", "tipo": "continua", "papel": "preditor"}]}}
    R = select(cfg, df, pd.DataFrame(), [])
    assert len(R["iters"]) == 1                                   # não houve reequilíbrio
    assert "pred" not in R["spec_used"]["etapas"][0]["calibre"]
    row = R["t_after"][R["t_after"]["Variável"] == "pred"].iloc[0]
    assert row.p < 0.05 and row.Papel.startswith("Preditor")


def _toy_result():
    from selpop.pipeline import select
    rng = np.random.default_rng(5)
    rows = [{"id": i, "amostra_n": f"A{i}", "data": pd.Timestamp("2021-01-01"), "SEXO": i % 2, "IDADE": 50 + i % 9,
             "DIABETES": int(i % 3 == 0), "x": rng.normal(1, .3), "is_case": i < 15} for i in range(45)]
    df = pd.DataFrame(rows)
    cfg = {"estudo": {"semente": 1, "nome": "toy"}, "dados": {"id": "id"},
           "colunas": {"n_amostra": "amostra_n", "data_colheita": "data"},
           "grupos": {"casos": {"nome": "Casos", "nome_en": "cases", "doente": "is_case"},
                      "controlos": {"nome": "Controlos", "nome_en": "controls", "doente": "not is_case"}},
           "emparelhamento": {"razao": 2, "etapas": [{"exato": ["SEXO"], "calibre": {"IDADE": 10}}]},
           "equilibrio": {"alfa": 0.05, "variaveis": [
               {"col": "IDADE", "tipo": "continua"},
               {"col": "SEXO", "tipo": "categorica", "rotulos": {0: "Masculino", 1: "Feminino"}},
               {"col": "DIABETES", "tipo": "categorica", "rotulos": {0: "Não", 1: "Sim"}},
               {"col": "x", "nome": "Marcador X", "nome_en": "Marker X", "tipo": "continua", "papel": "preditor"}]}}
    return select(cfg, df, pd.DataFrame(), [{"ficheiro": "toy", "folha": "0", "linhas": 45, "sha256": "0" * 64}])


def test_publication_table_and_docx(tmp_path):
    from selpop.publish import build_table, write_docx
    R = _toy_result()
    t, meta = build_table(R, "en")
    assert meta["col_a"].startswith("Cases (n = ") and "Controls" in meta["col_b"]
    labels = t["Variável"].tolist()
    assert "Demographics" in labels and "Sex — Female, n (%)" in labels and "Diabetes mellitus, n (%)" in labels
    assert "Candidate predictors (not used for matching)" in labels
    assert any(n.startswith("Controls were matched to cases (2:1) on sex") for n in meta["notes"])
    p = write_docx(R, tmp_path / "t1.docx")
    from docx import Document
    doc = Document(p)
    assert len(doc.tables) == 1 and doc.tables[0].rows[0].cells[0].text == "Variable"


def test_sav_roundtrip(tmp_path):
    import pyreadstat
    from selpop.publish import write_sav, write_sps
    R = _toy_result()
    p = write_sav(R, tmp_path / "d.sav")
    d, m = pyreadstat.read_sav(str(p))
    assert len(d) == len(R["sel_cases"]) + len(R["sel_ctrl"])
    assert set(d["grupo"]) == {0, 1} and m.variable_value_labels["SEXO"] == {0.0: "Male", 1.0: "Female"}
    assert m.column_names_to_labels["x"] == "Marker X"
    sps = write_sps(R, tmp_path / "v.sps", "d.sav").read_text()
    assert "NPAR TESTS" in sps or "T-TEST" in sps
    assert "CROSSTABS" in sps and "/STATISTICS=CHISQ" in sps


# ---------------------------------------------------------------- v0.5: genérico, escolha de testes
def test_derive_minimal_mapping_one_row_per_subject():
    from selpop.derive import derive, quality_checks
    df = pd.DataFrame({"pid": ["a", "b", "c"], "age": [50, 60, 70], "sex": ["F", "M", "F"], "cr": [0.8, 1.0, 2.0]})
    cfg = {"dados": {"id": "pid"}, "colunas": {"idade": "age", "sexo": "sex", "sexo_feminino": "F", "creatinina": "cr"}}
    out = derive(df.copy(), cfg)
    assert out["amostra"].all() and (out["dias_com_dados"] == 1).all()
    assert "tfge_dia" in out and out.loc[out.pid == "a", "tfge_dia"].iloc[0] > 80
    assert "lra_dia" not in out                       # sem datas, não há LRA
    assert "Verificação" in quality_checks(out, cfg).columns


def test_derive_only_id():
    from selpop.derive import derive
    out = derive(pd.DataFrame({"id": [1, 1, 2], "x": [1, 2, 3]}), {"dados": {"id": "id"}})
    assert list(out["n_amostras_doente"]) == [2, 2, 1]


def test_forced_tests_and_welch():
    from selpop.stats import comparar_categorica, comparar_continua
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 30), rng.normal(0.5, 3, 30)
    assert comparar_continua(a, b, forced="welch")[1] == "t de Welch"
    assert comparar_continua(a, b, forced="mw")[1] == "Mann–Whitney U"
    assert comparar_continua(a, b, forced="t")[1] == "t de Student"
    tab = np.array([[30, 30], [32, 28]])
    assert comparar_categorica(tab, rng, forced="fisher")[1] == "Fisher exato"


def test_explorar_recommendations():
    from selpop.stats import explorar, inferir_tipo
    rng = np.random.default_rng(2)
    e = explorar(pd.Series(rng.exponential(1, 60)), pd.Series(rng.exponential(2, 60)), {"col": "x"})
    assert e["_rec"] == "mw" and "Shapiro" in e["Justificação"]
    e = explorar(pd.Series(rng.normal(0, 1, 50)), pd.Series(rng.normal(0, 1, 50)), {"col": "x"})
    assert e["_rec"] == "t"
    e = explorar(pd.Series([0, 1, 1, 0]), pd.Series([1, 1, 1, 0, 1]), {"col": "s", "tipo": "categorica"})
    assert e["_rec"] == "fisher"
    assert inferir_tipo(pd.Series(["A", "B", "A"]))[0] == "categorica"
    assert inferir_tipo(pd.Series([0, 1, 0, 1]))[0] == "categorica"
    assert inferir_tipo(pd.Series(rng.normal(0, 1, 50)))[0] == "continua"
    assert "códigos" in inferir_tipo(pd.Series([1, 2, 3, 4, 5, 1, 2]))[1]


def test_forced_test_flows_to_table_and_publication():
    from selpop.publish import build_table
    R = _toy_result()
    vs = R["cfg"]["equilibrio"]["variaveis"]
    from selpop.stats import table1
    vs2 = [dict(v, teste="welch") if v["col"] == "IDADE" else v for v in vs]
    t = table1(R["sel_cases"], R["sel_ctrl"], vs2, 0.05, np.random.default_rng(0))
    assert t.loc[t["Variável"] == "IDADE", "Teste"].iloc[0] == "t de Welch"
    R["cfg"]["equilibrio"]["variaveis"] = vs2
    tb, meta = build_table(R, "en")
    assert any("Welch" in n for n in meta["notes"])
    assert not meta["title"].lower().startswith("table")     # sem numeração


def test_example_study_end_to_end(tmp_path):
    from pathlib import Path
    from selpop.pipeline import load_config, run
    from selpop.publish import write_docx, write_sav
    from selpop.report import write
    p = Path(__file__).resolve().parents[1] / "estudos" / "exemplo_generico.yaml"
    R = run(load_config(p), p.parent, log=lambda *a: None)
    assert len(R["sel_cases"]) > 30 and len(R["sel_ctrl"]) >= len(R["sel_cases"])
    t = R["t_after"]
    conf = t["Papel"].astype(str).str.startswith("Confundidor")
    assert not ((t["Diferença significativa"] == "Sim") & conf).any()
    write(R, tmp_path / "s.xlsx"); write_docx(R, tmp_path / "t.docx"); write_sav(R, tmp_path / "d.sav")
    assert "Tabela_publicacao" in pd.ExcelFile(tmp_path / "s.xlsx").sheet_names


def test_strata_expand_config():
    from selpop.estratos import expand, strata
    cfg = {"estudo": {"nome": "E"}, "estratificar": "diabetes",
           "grupos": {"casos": {"doente": "grupo == 'Caso'"}, "controlos": {}},
           "emparelhamento": {"etapas": [{"exato": ["sexo"]}], "reequilibrar": {"ativo": True, "candidatas": ["diabetes", "hta"]}},
           "equilibrio": {"variaveis": [{"col": "diabetes", "nome": "Diabetes", "tipo": "categorica", "rotulos": {0: "Não", 1: "Sim"}},
                                        {"col": "hta", "tipo": "categorica"}]}}
    S = strata(cfg)
    assert [e["valor"] for e in S] == [0, 1] and S[1]["rotulo_en"] == "Diabetes: Yes"
    out = expand(cfg)
    assert [s for s, _ in out] == ["diabetes0", "diabetes1"]
    c = out[1][1]
    assert "estratificar" not in c and "estratificar" in cfg            # original intacto
    assert c["grupos"]["casos"]["doente"][0]["expr"] == "diabetes == 1"
    assert c["grupos"]["controlos"]["doente"][0]["expr"] == "diabetes == 1"
    assert c["grupos"]["casos"]["doente"][1] == "grupo == 'Caso'"
    assert [v["col"] for v in c["equilibrio"]["variaveis"]] == ["hta"]   # constante no estrato → sai da tabela
    assert c["emparelhamento"]["reequilibrar"]["candidatas"] == ["hta"]
    assert expand({"estudo": {}})[0][0] is None                          # sem estratificação: igual


def test_config_inheritance(tmp_path):
    from selpop.pipeline import load_config
    (tmp_path / "a.yaml").write_text("estudo: {nome: A, semente: 1}\nequilibrio: {alfa: 0.05}\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nestudo: {nome: B}\nestratificar: x\n", encoding="utf-8")
    c = load_config(tmp_path / "b.yaml")
    assert c["estudo"] == {"nome": "B", "semente": 1} and c["estratificar"] == "x" and c["equilibrio"]["alfa"] == 0.05


def test_stratified_example_end_to_end(tmp_path):
    from pathlib import Path
    from selpop.consolidar import labels_for, run_many, write_many
    from selpop.publish import build_table
    p = Path(__file__).resolve().parents[1] / "estudos" / "exemplo_generico.yaml"
    Rs = run_many([p], log=lambda *a: None, estratificar="hta")
    labs = labels_for(Rs, ["EX"])
    assert labs == ["EX-hta0", "EX-hta1"]
    for R in Rs:
        v = R["estrato"]["valor"]
        assert (R["sel_cases"].hta == v).all() and (R["sel_ctrl"].hta == v).all()
        assert "Hipertensão arterial" not in set(R["t_after"]["Variável"])
    full = run_many([p], log=lambda *a: None)[0]
    assert sum(len(R["cases"]) for R in Rs) == len(full["cases"])        # estratos cobrem todos os casos elegíveis
    assert "Hypertension: Yes" in build_table(Rs[1], "en")[1]["title"]
    write_many(Rs, labs, tmp_path / "x.xlsx")
    from openpyxl import load_workbook
    assert "EX-hta1_Publicacao" in load_workbook(tmp_path / "x.xlsx").sheetnames


def test_rounds_matching_gives_everyone_one_first():
    """Por rondas: com controlos escassos, todos os casos emparelháveis recebem 1 controlo antes de alguém receber 2."""
    import numpy as np
    from selpop.match import match
    cases = pd.DataFrame({"id": [1, 2, 3], "x": [0.0, 0.1, 0.2]})
    controls = pd.DataFrame({"id": [10, 11, 12], "x": [0.05, 0.06, 0.07]})
    spec = {"razao": 2, "suplentes_por_caso": 0, "etapas": [{"calibre": {"x": 1.0}}]}
    old = match(cases, controls, {**spec, "algoritmo": "guloso"}, "id", np.random.default_rng(1))
    new = match(cases, controls, spec, "id", np.random.default_rng(1))
    assert old.caso_id.nunique() < 3                        # o guloso global deixa um caso sem controlo
    assert new.caso_id.nunique() == 3 and new.controlo_id.is_unique
    assert (new[new.ordem == 1].caso_id.nunique()) == 3


def test_optimal_maximises_matched_cases():
    """Atribuição ótima: prefere emparelhar os dois casos a dar o controlo mais próximo a um só."""
    import numpy as np
    from selpop.match import match
    cases = pd.DataFrame({"id": [1, 2], "x": [0.0, 1.0]})
    controls = pd.DataFrame({"id": [10, 11], "x": [0.5, -0.9]})   # 10 serve ambos (e é o melhor para 2); 11 só serve 1
    spec = {"razao": 1, "etapas": [{"calibre": {"x": 1.0}}]}
    g = match(cases, controls, {**spec, "algoritmo": "rondas"}, "id", np.random.default_rng(0))
    o = match(cases, controls, spec, "id", np.random.default_rng(0))
    assert o.caso_id.nunique() == 2 and set(o.controlo_id) == {10, 11}
    assert g.caso_id.nunique() <= 2


def test_trace_sheet_matches_funnel():
    from pathlib import Path
    from selpop.consolidar import run_many
    from selpop.rastreio import trace_frame
    p = Path(__file__).resolve().parents[1] / "estudos" / "exemplo_generico.yaml"
    R = run_many([p], log=lambda *a: None)[0]
    T, D = trace_frame([R], ["EX"])
    assert len(T) == len(R["df"]) and set(D.Coluna) >= set(T.columns)
    assert (T["EX casos"] == "CASO SELECIONADO (dia-índice)").sum() == len(R["sel_cases"])
    assert T["EX controlos"].str.startswith("CONTROLO PRINCIPAL").sum() == len(R["sel_ctrl"])
    last = R["funil"][R["funil"].Passo.str.startswith("[")].groupby("Grupo").tail(1)["Dias/amostras"].tolist()
    assert [(~T[c].str.startswith("excluído") & ~T[c].str.startswith("removido")).sum() for c in ("EX casos", "EX controlos")] == last


def test_forced_rebalance_iteration():
    from pathlib import Path
    from selpop.pipeline import load_config, run
    p = Path(__file__).resolve().parents[1] / "estudos" / "exemplo_generico.yaml"
    cfg = load_config(p)
    cfg["emparelhamento"]["reequilibrar"]["iteracao"] = 0
    R = run(cfg, p.parent, log=lambda *a: None)
    assert R["iters"].loc[R["iters"].Escolhida == "Sim", "Iteração"].tolist() == [0]


def test_trace_formulas_match_python(tmp_path):
    """As fórmulas da folha Rastreabilidade, recalculadas pelo LibreOffice, dão os mesmos valores que o Python."""
    import shutil
    import subprocess
    from pathlib import Path
    from selpop.consolidar import run_many, write_many
    from selpop.rastreio import _formulas, trace_frame
    p = Path(__file__).resolve().parents[1] / "estudos" / "exemplo_generico.yaml"
    R = run_many([p], log=lambda *a: None)[0]
    T, _ = trace_frame([R], ["EX"])
    F = _formulas(R["cfg"], list(T.columns), len(T))
    assert {"cr_min_dia", "tfge_dia"} <= set(F) and "amostra" not in F       # 'amostra' é também o nome da coluna de dados
    out = tmp_path / "x.xlsx"
    write_many([R], ["EX"], out)
    from openpyxl import load_workbook
    ws = load_workbook(out)["Rastreabilidade"]
    hdr = [c.value for c in ws[1]]
    assert str(ws.cell(2, hdr.index("tfge_dia") + 1).value).startswith("=")
    soffice = shutil.which("soffice")
    if not soffice:
        pytest.skip("LibreOffice não disponível para recalcular")
    subprocess.run([soffice, "--headless", "--calc", "--convert-to", "xlsx", "--outdir", str(tmp_path / "c"), str(out)],
                   check=True, capture_output=True, timeout=300)
    X = pd.read_excel(tmp_path / "c" / "x.xlsx", "Rastreabilidade")
    for col in F:
        a, b = pd.to_numeric(T[col], errors="coerce"), pd.to_numeric(X[col], errors="coerce")
        assert (((a - b).abs() < 1e-6) | (a.isna() & b.isna())).all(), col


def test_pre_icu_creatinine():
    """Creatinina antes da UCI: revela LRA no dia de entrada (sem referência na UCI) e LRA já antes da UCI."""
    from selpop.derive import derive
    days = pd.to_datetime(["2021-01-10", "2021-01-11", "2021-01-12"])
    base = pd.DataFrame({"id": [1] * 3 + [2] * 3, "data": list(days) * 2, "adm": [days[0]] * 6,
                         "cr": [1.30, 1.00, 0.95, 2.00, 1.90, 1.85]})
    pre = pd.DataFrame({"_id": [1, 2, 2], "_data": pd.to_datetime(["2021-01-09", "2021-01-07", "2021-01-08"]),
                        "_cr": [0.80, 0.90, 1.50]})
    cfg = {"dados": {"id": "id"}, "colunas": {"data_colheita": "data", "data_admissao": "adm", "creatinina": "cr"},
           "lra": {"dias_admissao": 2}}
    d0 = derive(base.copy(), cfg)
    assert not d0.groupby("id").lra_subida.first().any()            # sem valores pré-UCI não se vê nada
    b = base.copy()
    b.attrs["creatinina_pre_uci"] = pre
    d = derive(b, cfg)
    P = d.groupby("id").first()
    assert P.loc[1, "lra_subida"] and not P.loc[1, "lra_antes_uci"]  # 0,80 → 1,30: LRA no dia de entrada
    assert P.loc[1, "lra_inicio"] == days[0]
    assert P.loc[2, "lra_antes_uci"] and P.loc[2, "lra_admissao"]     # 0,90 → 1,50 antes da UCI
    assert P.loc[2, "lra_inicio"] == pd.Timestamp("2021-01-08") and P.loc[2, "lra_inicio_dias_admissao"] == -2
    L = d.attrs["linhas_pre_uci"]
    assert len(L) == 3 and L.lra_dia.tolist() == [False, False, True]
