# Resultados — fases 0 a 2

## Teachers Qwen (T1, T2)

Linear probe sobre `Qwen/Qwen3.5-27B` (bf16, congelado), CIFAR-100 a 224×224 bicúbico.
Media ± desviación sobre 3 semillas del probe (0, 1, 2: cambian el split de validación de 5k, la
inicialización y el orden de los batches; los features son los mismos). El export usa la semilla 0.

| Teacher | Test top-1 | Test top-5 | Test top-1 (orig+flip) | Train top-1 (semilla 0) |
| --- | --- | --- | --- | --- |
| T1 — Qwen3.5-27B, solo encoder + lineal | 89.03 ± 0.01 | 98.53 ± 0.02 | 89.71 ± 0.02 | 93.8 |
| T2 — Qwen3.5-27B, modelo completo + lineal | 88.24 ± 0.09 | 98.01 ± 0.08 | 88.98 ± 0.14 | 96.1 |

**Mejor teacher Qwen para S3/S4 (entre las dos variantes del 27B): T1 (variante A, `exports/A/`).** La diferencia con T2 es
pequeña (~0,8 puntos) pero consistente entre semillas.

Observaciones:

- El probe pide mucha regularización: con AdamW el óptimo está en wd 3–10 y la validación es una
  meseta (~88,5 % en A, ~87 % en B) en un rango amplio de lr. El teacher no memoriza train
  (93,9 % en A, 96,1 % en B), lo que deja logits de train informativos para KD.
- El modelo completo no mejora al encoder solo, en línea con Zhang et al. (NeurIPS 2024): la
  información visual está ya en el encoder y el último token del LLM no la mejora. En la fase 0,
  la media de los tokens de imagen en la última capa del LLM (guardada en `exports/B/extra/`)
  dio algo más que el último token (86,3 frente a 84,5 con 5k imágenes), por si se quiere una
  variante B'.
- Capas intermedias (probe rápido de la fase 0, 5k/2k): el bloque 9 del encoder es mucho menos
  separable (62 %) que el 18 (84 %); en el LLM las capas 21 y 43 ya están en ~81 %.

## Los tres candidatos con el dataset completo

Misma receta que T1/T2 (todas las imágenes de train, 3 semillas del probe), lanzada después de
la fase 0 para el carrusel de LinkedIn (`scripts/figures.py`). Caches en `cache/{A,B}_{q35moe,q4}`.

| Modelo | Encoder top-1 | Encoder top-5 | Completo top-1 | Completo top-5 |
| --- | --- | --- | --- | --- |
| Qwen3.5-27B (bf16) | 89.03 ± 0.01 | 98.53 ± 0.02 | 88.24 ± 0.09 | 98.01 ± 0.08 |
| Qwen3.5-35B-A3B (FP8) | 90.52 ± 0.09 | 98.72 ± 0.04 | 88.62 ± 0.03 | 98.10 ± 0.01 |
| Qwen4-35B-A3B (FP8) | 89.00 ± 0.03 | 98.50 ± 0.00 | 84.15 ± 0.11 | 96.56 ± 0.06 |

**Con todos los datos, Qwen3.5-35B-A3B (FP8) supera al 27B en la variante A por ~1,5 puntos**;
en el probe rápido de la fase 0 (5k/2k) estaban empatados. El encoder rinde más que el modelo
completo en los tres, y Qwen4 iguala al 27B con el encoder pero cae a 84 % con el modelo completo.

## Ficheros

- `phase0/*.json`: memoria, throughput y probe rápido por candidato (ver `notes/phase0_model_selection.md`).
- `probe_A_seed0.json`, `probe_B_seed0.json`: grid lr × wd, mejores hiperparámetros y accuracy del probe exportado.
- `probe_seeds/`: semillas 1 y 2.

Coste de la extracción (MIG 3g.71gb de H200): variante A ~6 min, variante B ~32 min para
120k imágenes (train + test × orig + flip); pico 57 GB.
