import os


class AnswerGenerator:
    def __init__(
        self,
        provider: str = "extractive",
        model_name: str = "google/flan-t5-base",
        openai_model: str = "gpt-4o-mini",
        max_new_tokens: int = 220,
    ):
        self.provider = provider
        self.model_name = model_name
        self.openai_model = openai_model
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None

        if provider == "local":
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(self, question: str, context: str) -> str:
        if self.provider == "extractive":
            return self._generate_extractive(context)

        prompt = (
            "You are a technical Q&A assistant. Answer only from the provided context. "
            "If the context is insufficient, say so explicitly.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

        if self.provider == "openai":
            return self._generate_openai(prompt)

        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True)
        with self._torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text.strip()

    def _generate_extractive(self, context: str) -> str:
        lines = [line.strip() for line in context.splitlines() if line.strip()]
        if not lines:
            return "Insufficient context found in retrieved chunks."

        selected = []
        for line in lines:
            if "] " in line:
                selected.append(line.split("] ", 1)[1])
            else:
                selected.append(line)
            if len(selected) >= 3:
                break

        return " ".join(selected)

    def _generate_openai(self, prompt: str) -> str:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is required when provider=openai")

        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        resp = client.responses.create(
            model=self.openai_model,
            input=prompt,
            max_output_tokens=self.max_new_tokens,
        )
        return (resp.output_text or "").strip()
