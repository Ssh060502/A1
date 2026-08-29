import jax
from jax.numpy as jnp

def dot_product_attention(query, key, value, mask):
    # query:(batch, q_length, num_heads, d_qk)
    # key:(batch, kv_length, num_heads, d_qk)
    # value:(batch, kv_length, num_heads, d_v)
    # mask:(batch, num_heads, q_length, kv_length)
    