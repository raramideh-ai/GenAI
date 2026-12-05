"""Local deterministic HuggingFace inference (requires matching GPU/memory)."""
import time

class LocalLLM:
    def __init__(self, model_name, max_input_tokens=4096, revision=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=dtype, device_map='auto', low_cpu_mem_usage=True)
        self.model.eval()
        placement = getattr(self.model, 'hf_device_map', None)
        if placement is not None:
            print(f'LLM model placement: {placement}', flush=True)
        else:
            print(f'LLM model device: {self.model.device}', flush=True)
        if torch.cuda.is_available() and str(self.model.device).startswith('cpu'):
            print('WARNING: LLM primary device is CPU despite available CUDA.', flush=True)

    def ask(self, prompt, max_new_tokens=120):
        tokens = self.tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(tokens, return_tensors='pt', truncation=True, max_length=self.max_input_tokens).to(self.model.device)
        num_in = int(inputs['input_ids'].shape[1])
        start = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        if self.torch.cuda.is_available() and str(self.model.device).startswith('cuda'):
            self.torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        answer_tokens = output[0][num_in:]
        return {'text': self.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip(),
                'input_tokens': num_in, 'output_tokens': int(len(answer_tokens)), 'seconds': seconds}
