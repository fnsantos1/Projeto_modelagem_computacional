# Detecção e análise de pluma (vídeo → YOLO → SAM → análise temporal → ERA5)

Fluxo reprodutível para detectar plumas em vídeo, segmentá-las, medir atributos visuais
(em pixels), acompanhar a evolução temporal e comparar o deslocamento aparente com o vento ERA5.

## 1. Estrutura
```
config.yaml            parâmetros únicos (cópia salva a cada experimento)
requirements.txt
metadados/videos.csv   1 linha por fonte: tipo (video|imagens), data/hora, fuso, câmera, GPS, azimute, licença
metadados/divisao.csv  gerado: conjunto (treino/val/teste/descartado) POR QUADRO
dados/brutos/          vídeos ou pastas de imagens ORIGINAIS (somente leitura)
dados/quadros/         quadros extraídos + quadros.csv (t_utc, sha256 do vídeo)
dados/anotacoes/<video>/<quadro>.txt            rótulos YOLO
dados/anotacoes/<video>/mascaras_revisadas/     máscaras validadas (png)
dados/sr/              versões ampliadas, vinculadas ao original (vinculos.csv)
src/                   scripts s01…s09
experimentos/          registro.csv + 1 pasta por execução (config, pesos, métricas)
resultados/<video>/    atributos.csv, trilhas.csv, era5_por_quadro.csv, figuras
```

## 2. Fonte dos dados (pluma SEM foco de fogo)
Sem local para gravar, use **câmeras públicas fixas** com local e horário conhecidos (necessários para o ERA5):
- **webcams de vulcão** (pluma de vapor/gás): ex. INGV (Etna, Stromboli), USGS (Kīlauea), CENAPRED (Popocatépetl);
- **chaminés / torres de resfriamento** industriais visíveis em webcams de cidade;
- **vapor geotérmico** (ex.: webcams do USGS em Yellowstone).
Confira e registre a **licença/termos de uso** (coluna `licenca`). Webcams costumam fornecer **imagens**
(uma a cada N segundos), não vídeo: use `tipo_fonte=imagens`, coloque as imagens em `dados/brutos/<pasta>/` e
informe `padrao_tempo_arquivo` (ex.: `%Y%m%d_%H%M%S`) e o `fuso_iana` do horário no nome do arquivo.
Vídeos de banco de imagens (Pexels, Pixabay) sem GPS/hora servem só para detecção/segmentação, não para o ERA5.
**Validação independente**: reserve um **dia inteiro ou outra câmera** que não entra no treino.

## 3. Definição operacional (preencher antes de anotar)
- **Pluma** = região contígua de vapor/gás/emissão visível que sai de uma fonte identificada, incluindo
  o núcleo denso e a porção difusa até onde o contraste permite distinguir do fundo (definir limiar, ex.: ≥ 50% dos
  anotadores concordam).
- **Não-pluma (negativos difíceis)**: nuvens, neblina, reflexos, poeira de outra origem, vapor de torre de
  resfriamento *se* a pergunta for só sobre a fonte-alvo. Inclua esses exemplos no vídeo/anotação.
- Quadros sem pluma também são anotados (arquivo `.txt` vazio) — são exemplos negativos.

## 4. Passo a passo
| # | Comando | O que faz |
|---|---|---|
| 0 | editar `metadados/videos.csv` | registrar fonte, data/hora local + fuso, GPS, azimute da câmera, incertezas |
| 1 | `python src/s01_extrair_quadros.py` | extrai quadros (vídeo ou imagens de webcam) com carimbo UTC e hash da fonte |
| 2 | anotar no CVAT/Label Studio | caixas YOLO (classe `pluma`); exportar para `dados/anotacoes/<video>/` |
| 3 | `python src/s02_dividir_dados.py` | divisão por grupo (local, data) ou por blocos temporais — sem vazamento |
| 4 | `python src/s04_treinar_yolo.py` | treina e avalia no conjunto de teste; registra tudo |
| 5 | `python src/s05_segmentar.py --video V --pesos P` | YOLO → SAM → atributos; gera overlays p/ **revisão humana** |
| 6 | `python src/s06_analise_temporal.py --video V` | trilhas, lacunas, deslocamento aparente (px, px/s) |
| 7 | `python src/s07_era5.py baixar/associar --video V` | ERA5 u10, v10, t2m no local/hora de cada quadro |
| 8 | `python src/s08_comparar_vento.py --video V` | compatibilidade direção observada × vento |
| 9 | `s03_super_resolucao.py`, `s02 --fonte sr/fsrcnn_x2`, `s09_avaliar.py comparar_sr` | efeito da SR (original × bicúbico × rede), nos mesmos quadros |

## 5. Plano de validação
1. Use **pelo menos 3 sequências** (dias/horários/condições distintos). `divisao.modo: grupos` treina com
   umas e **testa em um dia inteiro nunca visto**; `grupos_teste_forcados` fixa qual será o teste.
2. Se só houver uma sequência: `divisao.modo: blocos` corta em blocos contíguos (70/15/15%) e descarta
   os quadros a menos de `buffer_s` das fronteiras. Declare no relatório que a independência é menor.
3. Anote ~150–300 quadros espaçados (não consecutivos) para o treino inicial; use pré-anotação do próprio
   modelo + correção manual para acelerar (active learning).

## 6. Perguntas de pesquisa → onde são respondidas
| Pergunta | Evidência gerada |
|---|---|
| Detector robusto a iluminação/distância/fundo? | mAP, P/R no teste, estratificado por `iluminacao`/`fundo` do CSV de metadados |
| Segmentação consistente? | IoU/Dice vs máscaras revisadas (`s09 segmentacao`) |
| Variação de área/orientação/centroide? | `trilhas.csv`, séries temporais |
| Direção observada compatível com o vento? | `comparacao_vento.csv` (concordância de sinal, sensibilidade ao azimute ± incerteza; Pearson só se o vento variar — exige vários dias/horas) |
| SR ajuda? | `comparacao_sr.csv`: mesmos quadros, 3 variantes + mapa de diferença |

## 7. Limitações que devem constar em qualquer resultado
- Atributos são **projeção 2D em pixels**; metros exigem calibração (focal, altura, inclinação, distância).
- Deslocamento aparente **≠ velocidade física** e **≠ trajetória prevista**.
- ERA5 é horário e ~0,25° (~28 km); vento de 10 m pode diferir do vento na altura da pluma e do microambiente.
- Em câmera oblíqua, só a componente transversal à linha de visada aparece como `du`; a componente em profundidade é invisível.
- Compatibilidade de direção = indício de associação, **não causalidade**.
- Máscaras SAM são propostas; reporte quantas foram corrigidas (`origem_mascara`).
- SR pode criar bordas/texturas falsas; use o mapa `diff_*` e o baseline bicúbico.

## 8. Reprodutibilidade
Semente em `config.yaml`; `experimentos/registro.csv` guarda commit, hash da config, versão dos dados
(hash da lista de quadros + rótulos, gerado pelo s02),
métricas e artefatos; `ambiente.json` guarda versões de python/torch/ultralytics. Rode `pip freeze > experimentos/ambiente.txt`.

## 9. Como testar
```bash
pip install -r requirements.txt
python testes/teste_ponta_a_ponta.py             # rápido, ~30 s, sem YOLO/SAM
python testes/teste_ponta_a_ponta.py --completo  # treina YOLO e roda SAM2, ~10–15 min em CPU
```
O teste gera uma webcam **sintética** (3 dias, chaminé com pluma de vapor, nuvens como distratores,
ERA5 falso com vento para leste nos dias 1–2 e para oeste no dia 3) numa cópia em `testes/saida/`,
roda as etapas e verifica horários em UTC, divisão sem vazamento, direção do vento recuperada e
avaliação sem vazamento. Termina com `TUDO CERTO` ou lista as falhas. Seus dados reais não são tocados.
Isso testa o código, **não** o desempenho em dados reais.

| Etapa | Testado? |
|---|---|
| s01 vídeo (.mp4) e sequência de imagens de webcam, conversão de fuso para UTC | sim |
| s02 modos `grupos` e `blocos`, recusa com 1 grupo, limpeza de divisão anterior | sim |
| s03 bicúbico | sim — **FSRCNN/ESPCN não testados** (exigem `opencv-contrib-python` + arquivo `.pb`) |
| s04 treino YOLO11n + avaliação no teste + registro | sim (CPU, 15 épocas) |
| s05 YOLO → SAM2 → atributos, máscara automática separada da revisada | sim |
| s06 trilhas com lacunas relativas ao intervalo de amostragem | sim |
| s07 `associar` (interpolação, nível de 10 m) | sim — **`baixar` não testado** (exige conta no Copernicus CDS) |
| s08 concordância de sinal (vento para leste e para oeste) | sim |
| s09 detecção, segmentação (auto × revisada), comparar_sr | detecção e segmentação sim; comparar_sr não |
