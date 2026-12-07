# Detecção e análise de pluma

**Link Youtube:** https://youtu.be/7YXsBI3eIWA

---



Este projeto detecta plumas em vídeo ou em imagens de webcam, segmenta cada uma, mede atributos visuais em pixels, acompanha como elas mudam ao longo do tempo e compara o deslocamento observado com o vento do ERA5. O detector é um YOLO e a segmentação usa o SAM2.

## Situação atual

O trabalho final usa dois conjuntos:

- **`CHALEIRA_20261204`**: vídeo próprio do vapor de uma chaleira, gravado em 04/12/2026 às 22:57:57 UTC em Caçapava (SP), com GPS e azimute da câmera (308° ± 10°). São 159 quadros rotulados (129 pré-anotados e revisados, 30 anotados à mão no Roboflow), divididos em blocos sem vazamento: 84 de treino, 35 de validação, 30 de teste e 10 descartados.
- **IJmond** (Hsu e Touska, 2026, CC BY 4.0): 900 imagens de fumaça industrial com máscaras, usadas para comparar a inclinação da pluma com o vento do ERA5 em muitas datas (`s10`).

O relatório final está em [`docs/relatorio_pluma_ABNT.pdf`](docs/relatorio_pluma_ABNT.pdf). Resultados principais:

| Pergunta | Resultado |
|---|---|
| P1 detecção | YOLO11 com mAP50 de teste entre 0,24 e 0,33 quando a entrada é a diferença em relação ao fundo (`s03c`), contra 0,080 com quadros realçados; treinar mais (200 épocas, YOLO11s) melhorou a validação, mas não o teste |
| P2 segmentação | subtração de fundo (`s05b`) segmentou 104/162 quadros do trecho analisado, contra 31/201 do vídeo inteiro com YOLO+SAM2; IoU de 0,95 entre máscaras do original e de quadros degradados |
| P3 variação no tempo | área mediana de 67,8 mil px no início e 4,4 mil px no fim, com duas pausas sem vapor |
| P4 vento | chaleira: inconclusivo frente ao IFS (p = 0,42); IJmond: 75,7 % a 81,2 % de concordância com o ERA5 em validação cruzada por dia (p ≤ 0,01) |
| P5 super-resolução | sem ganho com ampliação por interpolação (IoU 0,91 a 0,95 entre original e degradado); entrada de 1280 px piorou o YOLO (0,050); super-resolução por rede neural não foi testada |

O ERA5 de 04/12/2026 só sai por volta de 09/12/2026; para a chaleira foi usada a previsão aberta do IFS (ECMWF), rodada de 04/12 às 18 UTC. Os vídeos de chaminé e de São Januário testados no início foram descartados por falta de metadados confiáveis.

### Notebook de execução

O arquivo [`projeto_modelagem_computacional.ipynb`](projeto_modelagem_computacional.ipynb) registra a execução completa no Google Colab (GPU T4), na ordem em que foi feita: extração dos quadros, rótulos, divisão, treinos do YOLO, segmentação, IFS da chaleira, IJmond/ERA5 e os commits. Ele inclui duas etapas que não têm script próprio em `src/`: a geração dos quadros realçados (`dados/realce/`) e a extração e interpolação do vento do IFS para o horário do vídeo. As credenciais são lidas dos Secrets do Colab e não aparecem no arquivo.

Execuções válidas em `experimentos/registro.csv`: `20261205T024137Z_yolo_chaleira`, `20261205T024722Z_yolo_chaleira_realce` e `20261205T025153Z_yolo_chaleira_realce_1280`, `20261206T183903Z_yolo_chaleira_diferenca`, `20261206T185109Z_yolo_chaleira_diferenca_200ep` e `20261206T185747Z_yolo_chaleira_diferenca_11s`. A execução `20261205T023510Z_yolo_chaleira` rodou com uma linha duplicada em `videos.csv` e deve ser ignorada.

## Instalação

```bash
pip install -r requirements.txt
```

Na primeira execução, o ultralytics baixa os pesos do YOLO11n e do SAM2 (cerca de 170 MB).

## Estrutura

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
src/                   scripts s01…s10
experimentos/          registro.csv + 1 pasta por execução (config, pesos, métricas)
resultados/<video>/    atributos.csv, trilhas.csv, era5_por_quadro.csv, figuras
```

Vídeos, quadros, pesos e arquivos do ERA5 ficam fora do Git (veja `.gitignore`).

## Fonte dos dados

A pluma não pode vir de um foco de fogo. Servem vapor e gás de vulcões, chaminés, torres de resfriamento ou campos geotérmicos.

Para usar o ERA5, a fonte precisa ter local e horário conhecidos. Câmeras públicas fixas atendem a isso: webcams de vulcão (INGV para Etna e Stromboli, USGS para Kīlauea, CENAPRED para Popocatépetl), webcams de cidade que enquadram chaminés e as webcams do USGS em Yellowstone. Registre a licença ou os termos de uso na coluna `licenca`.

Webcams costumam fornecer uma imagem a cada N segundos em vez de vídeo. Nesse caso, use `tipo_fonte=imagens`, coloque as imagens em `dados/brutos/<pasta>/` e informe `padrao_tempo_arquivo` (por exemplo `%Y%m%d_%H%M%S`) e o `fuso_iana` do horário que aparece no nome do arquivo.

Vídeos de banco de imagens como Pexels e Pixabay, sem GPS nem hora, servem para treinar a detecção e a segmentação, mas não para a comparação com o vento.

Quadros maiores que `extracao.lado_maior_px` (1920 por padrão) são reduzidos na extração, e a escala fica registrada em `quadros.csv`.

## O que conta como pluma

Defina isto antes de anotar.

A pluma é a região contígua de vapor, gás ou emissão visível que sai de uma fonte identificada. Ela inclui o núcleo denso e a parte difusa até onde o contraste ainda a separa do fundo. Combine um critério para a borda, por exemplo a concordância de pelo menos metade dos anotadores.

Nuvens, neblina, reflexos e poeira de outra origem não são pluma. Vapor de uma torre vizinha também não é, quando a pergunta é só sobre a fonte-alvo. Inclua esses casos nos dados, porque o modelo precisa aprender a ignorá-los. Quadros sem pluma também são anotados, com um arquivo `.txt` vazio.

## Passo a passo

| # | Comando | O que faz |
|---|---|---|
| 0 | editar `metadados/videos.csv` | registra fonte, data e hora local com fuso, GPS, azimute da câmera e incertezas |
| 1 | `python src/s01_extrair_quadros.py` | extrai quadros de vídeo ou de imagens de webcam, com horário em UTC e hash da fonte |
| 2a | `python src/pre_anotar.py --video V --pos x,y` | propõe máscaras e caixas com o SAM2 a partir de um ponto na pluma |
| 2b | anotar no CVAT ou Label Studio | revisa as propostas e exporta caixas YOLO (classe `pluma`) para `dados/anotacoes/<video>/` |
| 3 | `python src/s02_dividir_dados.py` | divide por grupo (local e data) ou por blocos temporais, sem vazamento |
| 4 | `python src/s04_treinar_yolo.py` | treina, avalia no conjunto de teste e registra a execução |
| 5 | `python src/s05_segmentar.py --video V --pesos P` | roda YOLO e SAM, extrai atributos e gera overlays para revisão humana |
| 6 | `python src/s06_analise_temporal.py --video V` | monta trilhas, marca lacunas e calcula o deslocamento aparente (px, px/s) |
| 7 | `python src/s07_era5.py baixar/associar --video V` | obtém u10, v10 e t2m do ERA5 no local e na hora de cada quadro |
| 8 | `python src/s08_comparar_vento.py --video V` | compara a direção observada com o vento |
| 5b | `python src/s05b_segmentar_fundo.py --video V --t-ini 17 --t-fim 98` | segmenta por subtração de fundo (sem treino), após alinhar os quadros; foi o método usado nos resultados |
| 3b | `python src/s03b_teste_degradacao.py --video V --t-ini 17 --t-fim 98` | reduz e amplia os quadros (bicúbica, com e sem nitidez), segmenta de novo e compara com o original (P5); mede o IoU entre quadros seguidos (P2) |
| 3c | `python src/s03c_entrada_diferenca.py --video V --t-ini 17 --t-fim 98` e `python src/s02_dividir_dados.py --fonte diferenca` | gera a entrada do YOLO com a diferença em relação ao fundo (fundo = mediana só dos quadros de treino) |
| 10 | `python src/s10_ijmond_vento.py inclinacao/era5/comparar` | mede a inclinação das plumas da IJmond, baixa o ERA5 e estima o azimute de cada câmera |
| 9 | `s03_super_resolucao.py`, `s02 --fonte sr/fsrcnn_x2`, `s09_avaliar.py comparar_sr` | mede o efeito da super-resolução (original, bicúbico e rede) nos mesmos quadros |

As propostas do `pre_anotar.py` ficam em `dados/anotacoes/<video>/pre_anotacao/` e só viram rótulos depois de revisadas. Treinar com elas sem revisão e depois avaliar contra elas mediria o SAM contra ele mesmo. Para avaliar a segmentação, contorne alguns quadros à mão sem partir da proposta.

## Plano de validação

Com pelo menos três sequências de dias, horários ou condições diferentes, use `divisao.modo: grupos`. O modelo treina com algumas e é testado em um dia inteiro que nunca viu. `grupos_teste_forcados` fixa qual grupo vai para o teste.

Com uma sequência só, use `divisao.modo: blocos`. O vídeo é cortado em blocos contíguos nas proporções de `divisao.proporcoes`, e os quadros a menos de `buffer_s` segundos de cada fronteira são descartados. A independência entre treino e teste é menor nesse modo, e o relatório deve dizer isso.

Para o treino inicial, anote de 150 a 300 quadros espaçados, não consecutivos.

## Onde cada pergunta é respondida

| Pergunta | Evidência gerada |
|---|---|
| O detector funciona com iluminação, distância e fundo diferentes? | mAP, precisão e revocação no teste, separados por `iluminacao` e `fundo` do CSV de metadados |
| A segmentação é consistente? | IoU e Dice contra as máscaras revisadas (`s09 segmentacao`) |
| Como área, orientação e centroide variam? | `trilhas.csv` e as séries temporais |
| A direção observada é compatível com o vento? (IJmond: `resultados/IJMOND/comparacao_vento.csv`) | `comparacao_vento.csv`: concordância de sinal e sensibilidade ao azimute ± incerteza. A correlação de Pearson só é calculada quando o vento varia, o que exige vários dias ou horas |
| A super-resolução ajuda? | `resultados/<video>_degradacao/resumo.csv` (s03b): mesmas máscaras em quadros degradados e ampliados |

## Limitações

Os atributos são a projeção da pluma na imagem, em pixels. Converter para metros exige calibrar a câmera (distância focal, altura, inclinação e distância até a pluma).

O deslocamento aparente não é velocidade física nem trajetória prevista.

O ERA5 tem resolução horária e grade de cerca de 0,25° (uns 28 km). O vento a 10 m pode ser diferente do vento na altura da pluma e do que acontece no local.

Numa câmera oblíqua, só a componente do vento transversal à linha de visada aparece como `du`. A componente em profundidade não é visível.

Quando a pluma está presa à fonte, o centroide oscila sem um sentido definido, e a inclinação da pluma indica melhor a direção do vento. Foi o que mostrou o vídeo da chaminé.

Direção compatível com o vento indica uma associação possível, mas não prova causa.

As máscaras do SAM são propostas. Informe quantas foram corrigidas (coluna `origem_mascara`).

A super-resolução pode criar bordas e texturas falsas. Confira o mapa `diff_*` e compare com a versão bicúbica.

## Reprodutibilidade

A semente fica em `config.yaml`. Cada execução registra em `experimentos/registro.csv` o commit, o hash da config, a versão dos dados (hash da lista de quadros e rótulos, gerado pelo s02), as métricas e os artefatos. O arquivo `ambiente.json` guarda as versões de Python, torch e ultralytics. Para registrar o ambiente completo, rode `pip freeze > experimentos/ambiente.txt`.

## Como testar

```bash
pip install -r requirements.txt
python testes/teste_ponta_a_ponta.py             # rápido, ~30 s, sem YOLO/SAM
python testes/teste_ponta_a_ponta.py --completo  # treina YOLO e roda SAM2, ~10–15 min em CPU
```

O teste trabalha numa cópia em `testes/saida/` e não mexe nos seus dados. Ele gera uma webcam sintética de 3 dias, com uma chaminé soltando vapor, nuvens como distratores e um ERA5 falso com vento para leste nos dias 1 e 2 e para oeste no dia 3. Depois roda as etapas e confere os horários em UTC, a divisão sem vazamento, a direção do vento e a avaliação da segmentação. No fim, mostra `TUDO CERTO` ou a lista de falhas.

O teste verifica o código, não o desempenho com dados reais.

| Etapa | Testada? |
|---|---|
| s01 com vídeo (.mp4) e com imagens de webcam, conversão de fuso para UTC | sim |
| s02 nos modos `grupos` e `blocos`, recusa com 1 grupo, limpeza da divisão anterior | sim |
| s03 bicúbico | sim. FSRCNN e ESPCN não foram testados (exigem `opencv-contrib-python` e o arquivo `.pb`) |
| s04 treino do YOLO11n, avaliação no teste e registro | sim (CPU, 15 épocas) |
| s05 YOLO, SAM2 e atributos, com a máscara automática separada da revisada | sim |
| s06 trilhas com lacunas relativas ao intervalo de amostragem | sim |
| s07 `associar` (interpolação, nível de 10 m) | sim. `baixar` não foi testado (exige conta no Copernicus CDS) |
| s08 concordância de sinal com vento para leste e para oeste | sim |
| s09 detecção, segmentação (automática contra revisada) e comparar_sr | detecção e segmentação sim; comparar_sr não |
| `pre_anotar.py` no vídeo da chaminé | sim (67 de 67 quadros com máscara proposta) |
