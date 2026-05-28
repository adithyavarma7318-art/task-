#!/usr/bin/env python3
"""
CODETECH SOLUTION - SEMESTER VACATION INTERNSHIP
AI Text Generation Tool (GPT-2)
Author: [Your Name]
Description: Generates coherent paragraphs on specific topics using a pre-trained GPT model.
"""

from transformers import pipeline
import torch
import sys

class TextGenerator:
    """Wrapper around Hugging Face's GPT-2 text generation pipeline."""
    
    def __init__(self, model_name="gpt2"):
        print(f"📥 Loading '{model_name}' model... (First run downloads ~500MB)")
        
        # Load pre-trained text generation pipeline
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Fix GPT-2 pad token warning
        self.generator.tokenizer.pad_token = self.generator.tokenizer.eos_token
        print("✅ Model loaded successfully!\n")

    def generate(self, prompt: str, max_new_tokens: int = 100, 
                 temperature: float = 0.7, num_sequences: int = 1) -> list[str]:
        """
        Generate text based on a user prompt.
        :param prompt: Starting text/topic
        :param max_new_tokens: Length of generated text
        :param temperature: Creativity control (0.2 = focused, 0.8 = creative)
        :param num_sequences: Number of variations to generate
        :return: List of generated strings
        """
        if not prompt.strip():
            return ["⚠️ Please provide a valid prompt."]
            
        try:
            outputs = self.generator(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                num_return_sequences=num_sequences,
                do_sample=True,          # Enable stochastic sampling
                top_k=50,                # Limit vocabulary to top 50 likely tokens
                top_p=0.95,              # Nucleus sampling threshold
                repetition_penalty=1.2,  # Reduce word/phrase repetition
                pad_token_id=self.generator.tokenizer.eos_token_id
            )
            return [out["generated_text"] for out in outputs]
        except Exception as e:
            return [f"❌ Generation failed: {e}"]


def main():
    print("=" * 60)
    print("       CODETECH SOLUTION: AI TEXT GENERATOR")
    print("=" * 60)
    
    # Initialize model
    generator = TextGenerator(model_name="gpt2")
    
    # Interactive prompt loop
    while True:
        user_prompt = input("\n📝 Enter your topic/prompt (or 'quit' to exit): ").strip()
        if user_prompt.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Exiting generator. Good luck with your internship!\n")
            break
            
        print("\n⏳ Generating coherent paragraphs...")
        results = generator.generate(
            user_prompt, 
            max_new_tokens=120, 
            temperature=0.8, 
            num_sequences=2
        )
        
        for i, text in enumerate(results, 1):
            print(f"\n--- 📖 Generation {i} ---")
            print(text)
            print("─" * 50)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user. Exiting safely.")
        sys.exit(0)