# Chuleta: RNN y texto

| Necesitas | Sintaxis |
|---|---|
| Vocabulario con reserva | `PAD=0`, `UNK=1` y palabras desde `2` |
| Embedding | `nn.Embedding(vocabulario, dimension, padding_idx=0)` |
| Embedding con lotes de tokens | `nn.EmbeddingBag(..., mode="mean", padding_idx=0)` |
| Secuencias empaquetadas | `pack_padded_sequence(..., lengths.cpu(), batch_first=True, enforce_sorted=False)` |
| LSTM | `nn.LSTM(entrada, estado, batch_first=True)` |
| Estado final | `oculto[-1]` para la última capa |

Construye el vocabulario solo con `train`. Usa las longitudes reales al empaquetar y no promedies las posiciones de padding.
