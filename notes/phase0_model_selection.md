# Fase 0 — Elección del teacher

20 dic 2026. Medidas en `results/phase0/*.json`, generadas con `src/select_model.py`.

## Decisión

**`Qwen/Qwen3.5-27B` en bf16** (snapshot `81a287ca`), Apache 2.0, nativamente multimodal,
soporte nativo en Transformers 5.27.1 (`Qwen3_5ForConditionalGeneration`, sin código remoto).
El nombre va en `configs/A.yaml` y `configs/B.yaml` (`model.checkpoint`).

## Hardware real

No es una DGX Spark sino una partición MIG `3g.71gb` de una H200 (74,9 GB visibles para
torch), equivalente en memoria a la restricción del PRD (~70 GB).

## Medidas (1.000 imágenes de train, 224×224; probe rápido: 5k train / 2k test)

| Checkpoint | Precisión | Pesos | Variante | img/s | Pico GPU | Probe rápido top-1 (top-5) |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5-27B** | bf16 | 54,7 GB | A (encoder) | 350 | 57,6 GB | 85,1 (97,3) |
| | | | B (completo) | 59 | 57,0 GB | 84,5 (96,6) |
| Qwen3.5-35B-A3B-FP8 | FP8 (bloques) | 36,6 GB | A (encoder) | 356 | 39,5 GB | 85,5 (97,7) |
| | | | B (completo) | 98 | 38,3 GB | 85,3 (96,5) |

Probe rápido por Layer Pair (top-1), útil para TopKD:

| Checkpoint | A: bloque 9 | A: bloque 18 | A: merger | B: capa 1/3 | B: capa 2/3 | B: final | B: media tokens imagen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-27B | 61,6 | 83,8 | 85,1 | 80,9 | 81,1 | 84,5 | 86,3 |
| Qwen3.5-35B-A3B-FP8 | 63,0 | 85,3 | 85,5 | 73,8 | 67,6 | 85,3 | 86,1 |

## Por qué el 27B

1. **Cabe y se extrae el encoder por separado**: ambos. El 27B deja ~17 GB libres con batch 128.
2. **Rendimiento**: en el probe final los dos empatan (las diferencias son < 1 punto, dentro del
   ruido con 2k imágenes de test). El 27B denso gana claramente en las capas intermedias del LLM
   (81 frente a 68–74 %), que son dos de los tres Layer Pairs de la variante B.
3. **Precisión**: el 27B corre en bf16 sin cuantizar; el MoE solo cabe en FP8, que añade una
   variable más al experimento.
4. Licencia y soporte: iguales (Apache 2.0, Transformers nativo).

El coste es el throughput de la variante B (59 frente a 98 img/s): unos 35 min para las 120k
imágenes (train+test × orig+flip), asumible porque se hace una sola vez.

## Descartados

| Checkpoint | Motivo |
| --- | --- |
| Qwen3.5-397B-A17B (y FP8/Int4) | No cabe (≥ 200 GB) |
| Qwen3.5-122B-A10B-FP8 / GPTQ-Int4 | No cabe en FP8 (~125 GB); Int4 (~65 GB) sin margen para activaciones y con cuantización agresiva |
| Qwen3.5-35B-A3B (bf16) | 72 GB de pesos: no cabe; medido en FP8 (arriba) |
| Qwen3.5-9B / 4B / 2B | Mismo encoder de visión (27 bloques, 1152) pero LLM más pequeño; sin ventaja sobre el 27B si este cabe |
| **Qwen4-35B-A3B-FP8** | Más reciente (3 dic 2026), 60 GB en FP8. Su tokenizer/procesador viene como código propio del repo y exige `trust_remote_code=True`; la ejecución quedó bloqueada en esta sesión y no se midió. **Pendiente** si se autoriza (ver abajo) |
| Qwen3-VL-8B / 32B | Fallback del PRD; innecesario porque la familia Qwen3.5 cabe |

Todos los Qwen3.5 comparten el mismo encoder de visión (27 bloques, ancho 1152, patch 16,
merge 2×2); solo cambia la proyección del merger al ancho del LLM. Por eso la variante A apenas
depende del tamaño del LLM.

## Pendiente: Qwen4-35B-A3B

Es el candidato más nuevo. La arquitectura (`Qwen4MoeForConditionalGeneration`) está en
Transformers 5.27.1, pero el procesador (`processing_qwen4.py`, `tokenization_qwen4.py`,
`encoding_qwen4.py`) es código del repo de Qwen. Revisado a simple vista: solo importa
transformers, tiktoken y la stdlib; sin red ni subprocesos. Para medirlo:

```bash
uv add tiktoken
# pasar trust_remote_code=True a los from_pretrained de src/common.py:load_model
uv run python -m src.select_model --config configs/A.yaml --config-b configs/B.yaml \
    --checkpoint Qwen/Qwen4-35B-A3B-FP8 --n 1000 --probe-train 5000 --probe-test 2000
```

Ojo: 60 GB de pesos FP8 dejan ~14 GB para activaciones, y usa hyper-connections (el código de
extracción ya promedia los flujos residuales de las capas intermedias).
