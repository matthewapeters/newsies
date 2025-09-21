"""
newsies_clients.llm
LLM-related utilities and model loading
"""
from typing import Any, Dict, List, Optional, Union
import torch
from torch.nn import Module
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

def load_base_model_with_lora(model_name: str, adapter_path: Optional[str] = None) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load a base model with optional LoRA adapter weights.
    
    Args:
        model_name: Name or path of the base model
        adapter_path: Optional path to LoRA adapter weights
        
    Returns:
        Tuple of (model, tokenizer)
    """
    # Load the base model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load LoRA adapter if provided
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    
    return model, tokenizer

def tokenize(text: str, tokenizer: PreTrainedTokenizer, max_length: int = 512) -> Dict[str, torch.Tensor]:
    """Tokenize text using the provided tokenizer."""
    return tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

def decode(token_ids: torch.Tensor, tokenizer: PreTrainedTokenizer, skip_special_tokens: bool = True) -> str:
    """Decode token IDs back to text."""
    return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

# Default corpus prompt
CORPUS_PROMPT = """
You are a helpful AI assistant. Use the following context to answer the user's question.

Context:
{context}

Question: {question}
Answer:
"""
