from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


class SummarizerModels:
    def __init__(self):
        self.models = None

    def load(self):
        if self.models is not None:
            return self.models
        brief_tokenizer = AutoTokenizer.from_pretrained("Rythmbounvy/bart_base_cnn_20k")
        brief_model = AutoModelForSeq2SeqLM.from_pretrained("Rythmbounvy/bart_base_cnn_20k")
        oneline_tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-xsum")
        oneline_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-xsum")
        self.models = {
            'brief': {'tokenizer': brief_tokenizer, 'model': brief_model},
            'oneline': {'tokenizer': oneline_tokenizer, 'model': oneline_model},
        }
        return self.models


def summarize_text(text: str, mode: str, models: dict) -> str:
    if mode == "brief":
        min_len, max_len = 80, 128
        temperature = 0.6
        model_data = models['brief']
    else:
        min_len, max_len = 10, 30
        temperature = 0.7
        model_data = models['oneline']

    tokenizer = model_data['tokenizer']
    model = model_data['model']

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=min(model.config.max_position_embeddings, 1024),
        return_tensors="pt"
    )

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=max_len,
            min_length=min_len,
            do_sample=True,
            top_p=0.9,
            temperature=temperature,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            length_penalty=1.0 if mode == "one-line" else 0.6
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)



