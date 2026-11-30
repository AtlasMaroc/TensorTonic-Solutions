import torch
import math 

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask = None,
) -> torch.Tensor:
    """
    Returns a float32 attention tensor with shape (batch, query length, value width).
    """
    #key value product 
    key_value = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    
    if mask is None: 
        return torch.softmax(key_value, dim = -1) @ value 
    else: 
        ## creat an upper trinagle matrix in the shape of causal mask
        M = key_value.masked_fill(mask, float('-inf'))
        
        return torch.softmax(M, dim = -1) @ value
    # apply a softmax function over a tensor
    
