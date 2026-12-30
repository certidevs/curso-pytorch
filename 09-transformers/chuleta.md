# Chuleta: atención y Transformers

| Necesitas | Sintaxis |
|---|---|
| Atención escalada | `F.scaled_dot_product_attention(q, k, v, attn_mask=mascara)` |
| Máscara booleana de SDPA | `True` significa posición permitida |
| Atención multihead | `nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)` |
| Encoder | `nn.TransformerEncoder(capa, num_layers)` |
| Máscara de padding del encoder | `src_key_padding_mask=~valido`: `True` ignora |
| Pooling válido | suma multiplicada por `valido` y división por longitudes |

No confundas las dos convenciones de máscara. En evaluación usa `eval()` y comprueba que añadir padding no cambie el pooling válido.
