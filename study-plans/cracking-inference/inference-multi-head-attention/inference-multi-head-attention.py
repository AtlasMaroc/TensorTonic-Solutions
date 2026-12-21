import torch

def multi_head_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as hidden_states.
    """
    
    keys = hidden_states @ w_k
    values = hidden_states @ w_v
    queries = hidden_states @ w_q
    
    d_k =int(keys.shape[-1] / num_heads)
    key_querie = (queries.view(hidden_states.shape[0], -1, num_heads, d_k).transpose(-3, -2) @ keys.view(hidden_states.shape[0], -1, num_heads, d_k).permute(0, 2, -1, 1) ) / d_k ** 0.5
         
    if causal is True: 
        mask = torch.triu(torch.ones(hidden_states.shape[1], hidden_states.shape[1], dtype = torch.bool), diagonal = 1)
        key_querie = key_querie.masked_fill(mask, float('-inf'))
    
    h = torch.softmax(key_querie, dim = -1) @ values.view(hidden_states.shape[0], -1, num_heads, d_k).transpose(-3, -2)
    o = h.transpose(1, 2).reshape(hidden_states.shape[0], -1, num_heads * d_k) @ w_o
    
    return o

     
     
      
