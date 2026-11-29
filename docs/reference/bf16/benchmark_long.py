"""Compare greedy decoding on three long responses using the same loaded weights."""
import argparse
import json
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from dflash import Draft
from generate import Decoder
from speculative import run


PROMPTS = {
    "explanation": "Напиши подробное научно-популярное объяснение на 500 слов о том, как океан переносит тепло. Разбери роль ветра, солёности и глубинных течений и приведи примеры.",
    "code": "Напиши на Python полную реализацию LRU-кэша с двусвязным списком и словарём, аннотациями типов и тестами. Покажи весь код, затем объясни сложность операций.",
    "story": "Напиши рассказ объёмом около 600 слов о ночной смене смотрителя маяка на Белом море. Начни сразу со сцены, используй диалог и конкретные детали, доведи историю до развязки.",
}
MODES = ["ordinary", "nextn", "dflash"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("GigaChat4-BF16"))
    root = parser.parse_args().model
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(root))
    model = Decoder(root)
    draft = Draft(root, model)
    for index, (name, prompt) in enumerate(PROMPTS.items()):
        ids = tokenizer.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                  add_generation_prompt=True, reasoning=False, return_dict=False)
        for mode in MODES:
            run(model, draft, ids, tokenizer.eos_token_id, 256, mode)
        reference = None
        for repeat in range(3):
            shift = (index + repeat) % 3
            results = {}
            for mode in MODES[shift:] + MODES[:shift]:
                results[mode] = run(model, draft, ids, tokenizer.eos_token_id, 256, mode)
            if reference is None:
                reference = results["ordinary"]["ids"]
            for mode, result in results.items():
                print(json.dumps(dict(case=name, prompt=prompt, prompt_tokens=len(ids), mode=mode,
                                      repeat=repeat+1, match=result["ids"]==reference, **result),
                                 ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
