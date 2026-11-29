"""Greedy block verification with per-position recurrent and attention state."""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from transformers import PreTrainedTokenizerFast

from dflash import Draft
from generate import Decoder, BF, FP


def verify(model, tokens):
    start = model.position
    rows = [model.w["model.embed_tokens.weight"][t] for t in tokens]
    states = [dict(model.cache) for _ in tokens]
    features = [[] for _ in tokens]
    for i in range(32):
        p = f"model.layers.{i}"
        attention = model.mla if i % 4 == 3 else model.delta
        key = p + ".self_attn"
        inputs = []
        for j, x in enumerate(rows):
            model.position = start + j
            a = attention(model.norm(x, p + ".input_layernorm"), key)
            states[j][key] = model.cache[key]
            rows[j] = x + model.norm(a, p + ".post_self_attn_layernorm")
            inputs.append(model.norm(rows[j], p + ".post_attention_layernorm"))
        name = p + ".mlp"
        if i:
            routes = [model.route(x, name) for x in inputs]
            # One host synchronization per MoE layer across the verification block.
            ids = mx.stack([r[1] for r in routes]).tolist()
            outputs = [model.mix(x, name, *r, experts) for x, r, experts in zip(inputs, routes, ids)]
        else:
            outputs = [model.mlp(x, name) for x in inputs]
        rows = [x + model.norm(y, p + ".post_feedforward_layernorm") for x, y in zip(rows, outputs)]
        if model.draft and i in (1, 8, 15, 22, 29):
            for f, x in zip(features, rows):
                f.append(x)
    predictions = []
    for row in rows:
        logits = model.linear(model.norm(row, "model.norm"), "lm_head")
        predictions.append(mx.argmax((30 * mx.tanh(logits.astype(FP) / 30)).astype(BF)))
    return mx.stack(predictions).tolist(), rows, states, features


def verify_prefix(model, tokens):
    """Stop target evaluation after the first rejected proposal."""
    start = model.position
    predictions, rows, states, features = [], [], [], []
    for offset in range(0, len(tokens), 2):
        model.position = start + offset
        group = tokens[offset:offset + 2]
        preds, hidden, caches, captured = verify(model, group)
        predictions.extend(preds)
        rows.extend(hidden)
        states.extend(caches)
        features.extend(captured)
        if any(pred != expected for pred, expected in zip(preds, tokens[offset + 1:])):
            break
    return predictions, rows, states, features


def run(model, draft, prompt, eos, limit, mode, profile=False):
    model.position = 0
    model.cache = {}
    model.draft = draft if mode == "dflash" else None
    if model.draft:
        draft.context.clear()
    for i, t in enumerate(prompt):
        if mode == "nextn" and i:
            mx.eval(model.nextn(t, model.hidden))
        logits = model.token(t)
        mx.eval(logits)
    anchor = mx.argmax(logits).item()
    if model.draft:
        mx.eval(*draft.context)
    mx.synchronize()
    begin = time.perf_counter()
    output = []
    proposed = accepted = 0
    draft_time = verify_time = 0.0
    blocks = 0
    verified_positions = 0
    while len(output) < limit and anchor != eos:
        output.append(anchor)
        remaining = limit - len(output)
        if not remaining:
            break
        if mode == "ordinary":
            anchor = mx.argmax(model.token(anchor)).item()
            continue
        if mode == "dflash":
            if profile:
                phase = time.perf_counter()
            guesses = draft.propose(anchor)[:remaining]
            if profile:
                mx.synchronize()
                draft_time += time.perf_counter() - phase
        else:
            guesses = [mx.argmax(model.nextn(anchor, model.hidden)).item()]
        if eos in guesses:
            guesses = guesses[:guesses.index(eos)+1]
        start = model.position
        if profile:
            phase = time.perf_counter()
        verifier = verify_prefix if model.draft else verify
        predictions, rows, states, features = verifier(model, [anchor, *guesses])
        if profile:
            mx.synchronize()
            verify_time += time.perf_counter() - phase
            blocks += 1
            verified_positions += len(predictions)
        n = 0
        proposed += len(guesses)
        while n < len(guesses) and guesses[n] == predictions[n]:
            if guesses[n] == eos:
                break
            output.append(guesses[n])
            n += 1
        accepted += n
        model.cache = states[n]
        model.hidden = rows[n]
        model.position = start + n + 1
        if model.draft:
            for f in features[:n+1]:
                draft.observe(f)
        elif n:
            # Advance the draft cache for the accepted token at its original position.
            model.position -= 1
            mx.eval(model.nextn(guesses[0], rows[0]))
            model.position += 1
        anchor = predictions[n]
    mx.synchronize()
    elapsed = time.perf_counter() - begin
    # The first output token is available at the end of prompt processing.
    timings = dict(blocks=blocks, verified_positions=verified_positions, draft_seconds=draft_time, verify_seconds=verify_time) if profile else {}
    return dict(**timings, ids=output, seconds=elapsed, tokens_per_second=max(0, len(output)-1)/elapsed,
                proposed=proposed, accepted=accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("GigaChat4-BF16"))
    parser.add_argument("--prompt", default="Объясни простыми словами, почему на Земле сменяются времена года.")
    parser.add_argument("--mode", choices=["ordinary","nextn","dflash","compare"], default="compare")
    parser.add_argument("--max-tokens", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true", help="Profile DFlash decode phases after warm-up")
    args = parser.parse_args()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.model))
    prompt = tokenizer.apply_chat_template([dict(role="user",content=args.prompt)], tokenize=True,
             add_generation_prompt=True, reasoning=False, return_dict=False)
    model = Decoder(args.model)
    modes = ["ordinary","nextn","dflash"] if args.mode == "compare" else [args.mode]
    draft = Draft(args.model, model) if "dflash" in modes else None
    if args.profile:
        if args.mode != "dflash":
            parser.error("--profile requires --mode dflash")
        run(model, draft, prompt, tokenizer.eos_token_id, args.max_tokens, args.mode)
        for _ in range(args.repeats):
            print(json.dumps(run(model, draft, prompt, tokenizer.eos_token_id, args.max_tokens, args.mode, profile=True)), flush=True)
    elif args.mode != "compare":
        result = run(model, draft, prompt, tokenizer.eos_token_id, args.max_tokens, args.mode)
        print(tokenizer.decode(result["ids"]))
    else:
        baseline = None
        for mode in modes:
            run(model, draft, prompt, tokenizer.eos_token_id, args.max_tokens, mode)
        for rep in range(args.repeats):
            for mode in modes[rep%3:] + modes[:rep%3]:
                result = run(model, draft, prompt, tokenizer.eos_token_id, args.max_tokens, mode)
                if baseline is None:
                    baseline = result["ids"]
                print(json.dumps(dict(mode=mode,repeat=rep+1,match=result["ids"]==baseline,
                    text=tokenizer.decode(result["ids"]), **result),ensure_ascii=False),flush=True)
