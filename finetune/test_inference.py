"""Quick inference test of the fine-tuned model."""
import sys
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

# Load merged model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="cloze_reader_merged",
    max_seq_length=2048,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

# Test 1: Word Selection
print("=" * 70)
print("TEST 1: Word Selection")
print("=" * 70)
messages = [
    {"role": "system", "content": "Select words for a cloze exercise. Return ONLY a JSON array of words, nothing else."},
    {"role": "user", "content": 'Select 2 easy words (4-12 letters) from this passage.\nPassage: "The quick brown fox jumps over the lazy dog in the forest."'}
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer.tokenizer(input_text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.5, do_sample=True, top_p=0.9)
response = tokenizer.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print(f"Response: {response}\n")

# Test 2: Contextualization
print("=" * 70)
print("TEST 2: Contextualization")
print("=" * 70)
messages = [
    {"role": "system", "content": "Provide one-sentence literary insight about a passage. Max 25 words."},
    {"role": "user", "content": 'Passage: "To be or not to be, that is the question."'}
]
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer.tokenizer(input_text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=150, temperature=0.5, do_sample=True, top_p=0.9)
response = tokenizer.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print(f"Response: {response}\n")

print("=" * 70)
print("✓ Inference test complete!")
print("=" * 70)
