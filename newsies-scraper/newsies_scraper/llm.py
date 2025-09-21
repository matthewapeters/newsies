"""
newsies_scraper.llm
LLM-related functionality for the scraper package
"""
from typing import Dict, Any, Optional, List
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMClient:
    """
    Client for interacting with language models
    """
    def __init__(self, model_name: str = "gpt2", device: str = None):
        """
        Initialize the LLM client
        
        Args:
            model_name: Name of the model to use
            device: Device to run the model on (e.g., 'cuda' or 'cpu')
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = None
        self.model = None
    
    def load_model(self):
        """Load the model and tokenizer"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if 'cuda' in self.device else torch.float32,
            device_map="auto"
        )
        self.model.eval()
    
    def generate_text(self, prompt: str, max_length: int = 100, **kwargs) -> str:
        """
        Generate text from a prompt
        
        Args:
            prompt: Input text prompt
            max_length: Maximum length of the generated text
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()
            
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                do_sample=True,
                **kwargs
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

def get_llm_client(model_name: str = None, **kwargs) -> LLMClient:
    """
    Get an LLM client instance
    
    Args:
        model_name: Name of the model to use
        **kwargs: Additional arguments to pass to LLMClient
        
    Returns:
        LLMClient instance
    """
    return LLMClient(model_name=model_name, **kwargs)

# Export the LLMClient class and get_llm_client function
__all__ = ['LLMClient', 'get_llm_client']
