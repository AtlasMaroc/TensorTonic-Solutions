import torch

def multi_query_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_query_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns an attention tensor with the same shape as hidden_states.
    """
    d_k = int(hidden_states.shape[-1] / num_query_heads)
    shape = hidden_states.shape
    ## w_q (d_model, d_model) and hidden_state (batch, n_input, d_model)
    query = hidden_states @ w_q
    query = query.view(-1, query.shape[1], num_query_heads, d_k).transpose(-2, -3)
    ### w_k (n_input, d_k) and hidden_state (batch, n_input, d_model)
    key =  hidden_states @ w_k
    value = hidden_states @ w_v
    output = hidden_states @ w_o

    ## dot product key (B, S, d) and query (B, head, S, d) to (B, head, S, S)
    attention =  query @ key.unsqueeze(1).transpose(-2, -1)
    attention = attention / (d_k ** 0.5)
    

    if causal is True: 
       mask = torch.triu(torch.ones(shape[-2], shape[-2], dtype = torch.bool), diagonal = 1)
       attention = attention.masked_fill(mask = mask, value = float('-inf'))
        
    attention = torch.softmax(attention, dim = -1)
    ## (B, head, S, S) @ (B, S, d)
    attention = attention @ value.unsqueeze(1)
    ## (B, head, S, d) @ (B, S, V)--> (B, head)

    #merge heads
    attention = attention.transpose(-3, -2).contiguous().view(-1, attention.size(2), num_query_heads * d_k) 

    ## (B, S, D) @ (D, D)--> ()
    return attention @ w_o.unsqueeze(0)
    
    
    

    
