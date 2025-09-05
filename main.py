import pandas as pd
import re
from pathlib import Path
from dateutil import parser
import chardet
import unicodedata
from sklearn.ensemble import RandomForestClassifier
import joblib
import time

# ---------------------
# Funções utilitárias
# ---------------------
def parse_valor(v):
    if pd.isna(v) or str(v).strip() == "":
        return 0.0
    v_str = str(v).strip().replace("R$", "").replace(" ", "")
    sinal = 1
    if v_str.lower().endswith("c"):
        sinal = -1
        v_str = v_str[:-1]
    elif v_str.lower().endswith("d"):
        sinal = 1
        v_str = v_str[:-1]
    if "," in v_str and "." in v_str:
        if v_str.find(".") < v_str.find(","):
            v_str = v_str.replace(".", "").replace(",", ".")
        else:
            v_str = v_str.replace(",", "")
    else:
        v_str = v_str.replace(",", ".")
    try:
        return float(re.sub(r"[^0-9.-]", "", v_str)) * sinal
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
    for i, row in df.head(15).iterrows():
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
        for i, row in df.iterrows():  # agora verifica o arquivo inteiro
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
        'data': r'\bdata\b|\bdat\b',
        'historico': r'\bhist(?:[oó]rico)?\b|\bhist\b',
        'debito': r'\bd[eé]bito\b|\bdeb\b',
        'credito': r'\bcr[eé]dito\b|\bcred\b',
        'valor': r'\bvalor\b|\bvlr\b|\blancamento\b',
        'descricao': r'\bdescri(?:[çc]ao)?\b|\bdescr\b'
    }
    header_list = [limpar_texto(c) for c in header_row]
    for key, pattern in patterns.items():
        for i, col_name in enumerate(header_list):
            if re.search(pattern, col_name):
                if key not in col_map:
                    col_map[key] = i
    return col_map

regex_data = re.compile(r'^(\d{2}/\d{2}/\d{4})$')


# ---------------------
# Processamento do arquivo
# ---------------------

def processar_arquivo_aprimorado(file, outdir, use_ml=True):
    start_time = time.time()  # Inicia o temporizador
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

    keywords = ['data', 'historico', 'debito', 'credito', 'valor']
    header_index = encontrar_cabecalho_ml(df, keywords) if use_ml else encontrar_cabecalho(df, keywords)
    if header_index == -1:
        print("   - Não foi possível identificar uma linha de cabeçalho válida.")
        return

    header = df.iloc[header_index]
    header = header.fillna('').apply(lambda x: str(x).strip().replace('"', ''))
    col_map = mapear_colunas(header)

    if 'historico' not in col_map:
        print("   - Coluna 'historico' não encontrada.")
        return

    dados = []
    data_df = df.iloc[header_index + 1:]
    ultima_data = None

    for _, row in data_df.iterrows():
        try:
            if 'data' in col_map:
                data_str = str(row.get(col_map.get('data'), '')).strip()
            else:
                primeira_coluna = str(row[0]).strip()
                match = regex_data.match(primeira_coluna)
                if match:
                    data_str = match.group(1)
                    ultima_data = data_str
                else:
                    data_str = ultima_data
            if not data_str:
                continue
            data = parser.parse(data_str, dayfirst=True).date()

            historico = str(row.get(col_map.get('historico'), row[1] if 1 in row else '')).strip()

            debito = parse_valor(row.get(col_map.get('debito'), 0))
            credito = parse_valor(row.get(col_map.get('credito'), 0))
            valor_unico = parse_valor(row.get(col_map.get('valor'), 0))
            valor_final = 0

            #
            if 'debito' in col_map or 'credito' in col_map:
                if debito != 0:
                    valor_final = debito
                elif credito != 0:
                    valor_final = -credito if credito > 0 else credito
            elif 'valor' in col_map:
                valor_final = valor_unico

            historico_limpo = re.sub(r'[\r\n]+', ' ', historico)
            if valor_final != 0 and historico_limpo != '':
                dados.append(f"{data};{historico_limpo};{valor_final:.2f}")

        except (parser.ParserError, TypeError, ValueError):
            continue

    end_time = time.time()
    tempo_execucao = end_time - start_time

    if not dados:
        print("   - Nenhum dado extraído após o processamento.")
    else:
        outpath = outdir / f"{file.stem}_saida.txt"
        with open(outpath, "w", encoding="utf-8") as f:
            f.write("\n".join(dados))
        print(f"   ✅ Processado com sucesso -> {outpath} ({len(dados)} linhas)")
        print(f"   ⏱️ Tempo de execução: {tempo_execucao:.2f} segundos.")
# ---------------------
# Treinamento automático do modelo
# ---------------------
def treinar_modelo_input(input_dir, modelo_path="modelo_linhas.pkl"):
    all_X = []
    all_y = []
    keywords = ['data', 'historico', 'descricao', 'debito', 'credito', 'valor', 'lancamento']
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
                    df = pd.read_csv(file, sep=';', header=None, encoding=encoding or 'latin1', skip_blank_lines=True)
                except Exception:
                    df = pd.read_csv(file, sep=',', header=None, encoding=encoding or 'latin1', skip_blank_lines=True)
            df.dropna(how='all', inplace=True)
            df.reset_index(drop=True, inplace=True)
        except Exception:
            continue

        # Labels automáticas: heurística simples para cabeçalho
        for i, row in df.iterrows():
            row_str = ' '.join(limpar_texto(str(x)) for x in row.dropna())
            label = "cabecalho" if any(k in row_str for k in keywords) else "nao_cabecalho"
            features = extrair_features(row)
            all_X.append(features)
            all_y.append(label)

    if all_X:
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(all_X, all_y)
        joblib.dump(clf, modelo_path)
        print(f"💾 Modelo treinado e salvo -> {modelo_path}")

# ---------------------
# Execução
# ---------------------
if __name__ == "__main__":
    input_dir = Path("input")
    output_dir = Path("output")
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    # Treina o modelo automaticamente usando os arquivos da pasta input
    treinar_modelo_input(input_dir)

    files_to_process = list(input_dir.glob("*.*"))
    if not files_to_process:
        print(f"A pasta '{input_dir}' está vazia. Adicione arquivos CSV ou Excel para processar.")
    else:
        for file in files_to_process:
            if file.name.startswith('~'):
                continue
            processar_arquivo_aprimorado(file, output_dir, use_ml=False)
