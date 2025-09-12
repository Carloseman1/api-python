import pandas as pd
import re
from pathlib import Path
from dateutil import parser
import chardet
import unicodedata
from sklearn.ensemble import RandomForestClassifier
import joblib
import time
from collections import Counter

# ---------------------
# Funções utilitárias
# ---------------------
def parse_valor(v):
    if pd.isna(v) or str(v).strip() == "":
        return 0.0
    v_str = str(v).strip().replace("R$", "").replace(" ", "")
    sinal = 1

    if v_str.lower().endswith("c"):
        sinal = 1
        v_str = v_str[:-1]
    elif v_str.lower().endswith("d"):
        sinal = -1
        v_str = v_str[:-1]

    v_str = re.sub(r'c$|d$', '', v_str.lower())

    if "," in v_str and "." in v_str:
        if v_str.find(".") < v_str.find(","):
            v_str = v_str.replace(".", "").replace(",", ".")
        else:
            v_str = v_str.replace(",", "")
    else:
        v_str = v_str.replace(",", ".")

    try:
        valor = float(re.sub(r"[^0-9.-]", "", v_str))
        return valor * sinal
    except (ValueError, TypeError):
        return 0.0


def limpar_texto(texto):
    if not isinstance(texto, str):
        texto = str(texto)
    texto = unicodedata.normalize('NFKD', texto)
    texto = texto.encode('ASCII', 'ignore').decode('utf-8')
    return texto.lower().strip()


def extrair_features(row):
    texto = ' '.join(str(x) for x in row if x is not None)
    features = {
        'num_numeros': len(re.findall(r'\d', texto)),
        'num_letras': len(re.findall(r'[A-Za-z]', texto)),
        'num_caract_especial': len(re.findall(r'[^A-Za-z0-9 ]', texto)),
        'conta_virgula': texto.count(','),
        'conta_ponto': texto.count('.'),
        'palavra_saldo': int('saldo' in texto.lower()),
        'palavra_pagamento': int('pagamento' in texto.lower()),
        'palavra_transferencia': int('transferencia' in texto.lower())
    }
    return list(features.values())


def encontrar_cabecalho(df, keywords):
    max_matches = 0
    header_row_index = -1
    for i, row in df.head(50).iterrows():
        try:
            row_str = ' '.join(limpar_texto(s) for s in row.dropna())
            matches = sum(1 for k in keywords if k in row_str)
            if matches > max_matches:
                max_matches = matches
                header_row_index = i
        except Exception:
            continue
    return header_row_index


def encontrar_cabecalho_ml(df, keywords, modelo_path="modelo_linhas.pkl"):
    try:
        clf = joblib.load(modelo_path)
        for i, row in df.iterrows():
            features = extrair_features(row)
            pred = clf.predict([features])[0]
            if pred == "cabecalho":
                return i
    except FileNotFoundError:
        return encontrar_cabecalho(df, keywords)
    return -1


def mapear_colunas(header_row):
    col_map = {}
    patterns = {
        'data': r'\bdata\b|\bdat\b|\bdia\b',
        'historico': r'\bhist[oó]rico\b|\bhist\b|\bdescri[cç][aã]o\b|\bdescr\b|\blcto\b|\bnome\b',
        'debito': r'\bd[eé]bito\b|\bdeb\b|\bdebito\b',
        'credito': r'\bcr[eé]dito\b|\bcred\b|\bcredito\b',
        'valor': r'\bvalor\b|\bvlr\b|\blancamento\b|\bmovimentação\b|\bmov\b',
        'saldo': r'\bsaldo\b'
    }
    header_list = [limpar_texto(c) for c in header_row]
    for key, pattern in patterns.items():
        for i, col_name in enumerate(header_list):
            if re.search(pattern, col_name):
                if key not in col_map:
                    col_map[key] = i
    return col_map


regex_data = re.compile(r'^(\d{2}/\d{2}/\d{4})$')
regex_mes_ano = re.compile(r'período:[\s;]*(\d{1,2}/\d{4})', re.IGNORECASE)


# ---------------------
# Processamento do arquivo
# ---------------------
def processar_arquivo_aprimorado(file, outdir, use_ml=True):
    start_time = time.time()
    print(f"\n Processando {file}...")
    try:
        if file.suffix.lower() in [".xls", ".xlsx"]:
            df = pd.read_excel(file, header=None)
        else:
            with open(file, 'rb') as f:
                encoding = chardet.detect(f.read())['encoding']
            try:
                df = pd.read_csv(file, sep=';', header=None, encoding=encoding or 'latin1', skip_blank_lines=True)
            except Exception:
                df = pd.read_csv(file, sep=',', header=None, encoding=encoding or 'latin1', skip_blank_lines=True)
        df.dropna(how='all', inplace=True)
        df.reset_index(drop=True, inplace=True)
    except Exception as e:
        print(f"  - Erro ao ler o arquivo: {e}")
        return

    keywords = ['data', 'histórico', 'descricao', 'debito', 'credito', 'valor', 'lancamento', 'dia', 'lcto', 'lote']
    header_index = encontrar_cabecalho_ml(df, keywords) if use_ml else encontrar_cabecalho(df, keywords)
    if header_index == -1:
        print("    - Não foi possível identificar uma linha de cabeçalho válida.")
        return

    header = df.iloc[header_index]
    header = header.fillna('').apply(lambda x: str(x).strip().replace('"', ''))
    col_map = mapear_colunas(header)
    if 'historico' not in col_map:
        col_map['historico'] = 7
        print("    - Coluna 'histórico' não encontrada. Assumindo a oitava coluna como histórico.")

    dados = []
    mes_ano = None
    for _, row in df.iloc[:header_index].iterrows():
        row_str = ' '.join(str(x) for x in row.dropna())
        match = regex_mes_ano.search(row_str)
        if match:
            try:
                periodo_str = match.group(1).split('-')[0].strip()
                mes_ano = parser.parse(periodo_str, dayfirst=True).date()
                print(f"    - Mês/Ano detectado: {mes_ano.strftime('%m/%Y')}")
                break
            except Exception:
                continue

    ultima_data = None
    for i in range(header_index + 1, len(df)):
        row = df.iloc[i]
        row_str = ' '.join(str(x) for x in row.dropna() if x is not None)
        if 'total do mês' in row_str.lower() or 'total da conta' in row_str.lower():
            continue
        try:
            dia_raw = str(row.get(col_map.get('data', 0), '')).strip()
            if not dia_raw and not str(row.get(1, '')).strip():
                continue
            data = None
            if dia_raw.isdigit() and mes_ano:
                data_completa_str = f"{dia_raw}/{mes_ano.month}/{mes_ano.year}"
                data = parser.parse(data_completa_str, dayfirst=True).date()
            elif regex_data.match(dia_raw):
                data = parser.parse(dia_raw, dayfirst=True).date()
            if data is None:
                continue
            ultima_data = data
            historico = str(row.get(col_map.get('historico', -1), '')).strip()
            valor_final = 0.0
            debito_col = col_map.get('debito')
            credito_col = col_map.get('credito')
            if debito_col is not None:
                debito = parse_valor(row.get(debito_col, 0))
                if debito != 0:
                    valor_final = -debito
            if credito_col is not None:
                credito = parse_valor(row.get(credito_col, 0))
                if credito != 0:
                    valor_final = credito
            if valor_final == 0.0 and 'saldo' in col_map:
                valor_final = parse_valor(row.get(col_map.get('saldo'), 0))
            historico_limpo = re.sub(r'[\r\n]+', ' ', historico)
            if valor_final != 0 and historico_limpo != '':
                dados.append(f"{ultima_data};{historico_limpo};{valor_final:.2f}")
        except Exception:
            continue

    end_time = time.time()
    if not dados:
        print("    - Nenhum dado extraído após o processamento.")
    else:
        outpath = outdir / f"{file.stem}_saida.txt"
        with open(outpath, "w", encoding="utf-8") as f:
            f.write("\n".join(dados))
        print(f"    ✅ Processado com sucesso -> {outpath} ({len(dados)} linhas)")
        print(f"    ⏱️ Tempo de execução: {end_time - start_time:.2f} segundos.")


# ---------------------
# Treinamento automático do modelo
# ---------------------
def treinar_modelo_input(input_dir, modelo_path="modelo_linhas.pkl", manual_labels_path=None,
                         labels_out="linhas_rotuladas.csv"):
    all_X, all_y = [], []
    rotulos = []

    if manual_labels_path and Path(manual_labels_path).exists():
        print(f"📂 Usando labels manuais de {manual_labels_path}")
        df_labels = pd.read_csv(manual_labels_path)
        for _, row in df_labels.iterrows():
            texto = str(row.get("texto", "")).strip()
            label = str(row.get("label", "")).strip().lower()
            features = extrair_features([texto])
            all_X.append(features)
            all_y.append(label)
            rotulos.append((texto, label))
    else:
        print("⚙️ Nenhum label manual encontrado, usando heurística...")
        keywords = ['data', 'histórico', 'descricao', 'debito', 'credito', 'valor', 'lancamento', 'dia', 'lcto', 'lote']
        header_counter = Counter()
        files = list(input_dir.glob("*.*"))

        for file in files:
            if file.name.startswith('~'):
                continue
            try:
                if file.suffix.lower() in [".xls", ".xlsx"]:
                    df = pd.read_excel(file, header=None)
                else:
                    with open(file, 'rb') as f:
                        encoding = chardet.detect(f.read())['encoding']
                    try:
                        df = pd.read_csv(file, sep=';', header=None, encoding=encoding or 'latin1',
                                         skip_blank_lines=True)
                    except Exception:
                        df = pd.read_csv(file, sep=',', header=None, encoding=encoding or 'latin1',
                                         skip_blank_lines=True)
                df.dropna(how='all', inplace=True)
                df.reset_index(drop=True, inplace=True)
            except Exception:
                continue

            for _, row in df.iterrows():
                row_str = ' '.join(limpar_texto(str(x)) for x in row.dropna())
                is_header = any(k in row_str.lower() for k in keywords)
                if is_header:
                    header_counter[row_str] += 1
                label = "cabecalho" if is_header else "nao_cabecalho"
                features = extrair_features(row)
                all_X.append(features)
                all_y.append(label)
                rotulos.append((row_str, label))

        for i, (texto, label) in enumerate(rotulos):
            if header_counter[texto] > 1:
                all_y[i] = "cabecalho"
                rotulos[i] = (texto, "cabecalho")

    if rotulos:
        df_rotulos = pd.DataFrame(rotulos, columns=["texto", "label"])
        if Path(labels_out).exists():
            df_rotulos.to_csv(labels_out, mode="a", header=False, index=False, encoding="utf-8")
        else:
            df_rotulos.to_csv(labels_out, index=False, encoding="utf-8")
        print(f"📝 Labels salvos em {labels_out}")

    if all_X:
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(all_X, all_y)
        joblib.dump(clf, modelo_path)
        print(f"💾 Modelo treinado e salvo -> {modelo_path}")
    else:
        print("⚠️ Nenhum dado encontrado para treinar o modelo.")


# ---------------------
# Execução
# ---------------------
if __name__ == "__main__":
    input_dir = Path("input")
    output_dir = Path("output")
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    treinar_modelo_input(input_dir)

    files_to_process = list(input_dir.glob("*.*"))
    if not files_to_process:
        print(f"A pasta '{input_dir}' está vazia. Adicione arquivos CSV ou Excel para processar.")
    else:
        for file in files_to_process:
            if file.name.startswith('~'):
                continue
            processar_arquivo_aprimorado(file, output_dir, use_ml=True)