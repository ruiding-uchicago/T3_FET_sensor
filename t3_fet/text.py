"""Part I: prompt optimisation for literature extraction (TextGrad-style textual gradients).

A minibatch of papers is extracted with the current prompt, a critique model names a fixed number of issues
by comparing the output against the expert annotation, an updater model edits at most a fixed share of the
prompt, and the round's winner is chosen by committee score, by an LLM duel, or by both (`config.MODES`).

    text.build_extraction_prompt(paper_text, prompt)          prompt assembly
    text.parse_records(answer)                                 JSON records of an answer
    text.score_versions(paper, {"init_prompt": answer, ...})   per-version metrics
    text.choose_winner(scores, mode)                           winner of a round, metrics only
    text.optimise(papers, prompt, mode="M8", rounds=40)        full loop (needs a reachable model)

Papers are JSON files holding `DOI`, `Original_Text` and the expert `records`, as the extraction scripts of
the study expect them (`load_papers`). Keys are read from OPENAI_API_KEY and OLLAMA_HOST only.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

from . import config, metrics

T = config.TEXT

SUMMARIZER_SYSTEM_PROMPT = (
    "You are part of an optimization system that improves a given text (i.e. the variable). "
    "Your only responsibility is to critically aggregate and summarize the feedback from sources. "
    "The variables may be solutions to problems, prompts to language models, code, or any other text-based variable. "
    "You will be given a scenario, a prompt, the target language model type, the generated output, and the expert response. "
    "When giving a response, only provide the core summary of the feedback. Do not recommend a new version for the variable -- only summarize the feedback critically. "
)

SUMMARIZER_INSTRUCTION_TEMPLATE = (
    "# Task Overview\n"
    "Analyze what the current extraction prompt is lacking by comparing its outputs against human expert annotations across multiple scientific papers.\n\n"
    "## Research Topic\n"
    "**Focus Area**: {T}\n\n"
    "## Current Prompt Being Evaluated\n"
    "**Extraction Prompt**: {P}\n\n"
    "## Minibatch Analysis ({minibatch_size} papers)\n"
    "**Model Used**: {type_LLM}\n\n"
    "{minibatch_data}\n\n"
    "## Prompt Analysis Required\n"
    "Identify **exactly {issue_count}** specific, targeted issues in the current prompt by comparing AI outputs to expert annotations. Focus on the most critical problems that can be fixed with small modifications.\n\n"
    "For each of the {issue_count} issues, specify:\n"
    "1. **Exact prompt section** that needs modification (quote the specific text)\n"
    "2. **Specific problem** it causes in the outputs\n"
    "3. **Targeted fix** - what specific change would address this issue\n\n"
    "**IMPORTANT**: Only identify {issue_count} issues total. Prioritize the most impactful problems. Avoid broad criticisms - focus on specific, fixable elements that preserve working parts of the current prompt."
)

UPDATER_SYSTEM_PROMPT = (
    "You are part of an optimization system that improves text (i.e., variable). "
    "You will be asked to creatively and critically improve prompts, solutions to problems, code, or any other text-based variable. "
    "You will receive some feedback, and use the feedback to improve the variable. "
    "The feedback may be noisy, identify what is important and what is correct. "
    "Pay attention to the role description of the variable, and the context in which it is used. "
)

UPDATER_INSTRUCTION_TEMPLATE = (
    "Here is the role of the variable you will improve: <ROLE>{role_description}</ROLE>.\n\n"
    "The variable is the text within the following span: <VARIABLE> {P} </VARIABLE>\n\n"
    "Here is the context and feedback we got for the variable:\n\n"
    "<CONTEXT>{Instruction}</CONTEXT>\n\n"
    "**CRITICAL INSTRUCTION**: Make only **incremental, targeted modifications** to fix the specific issues mentioned in the feedback. Do NOT rewrite the entire prompt from scratch.\n\n"
    "**Learning Rate Constraint**: Modify at most {change_percentage}% of the original prompt. Focus on the smallest possible changes that address the feedback.\n\n"
    "**Modification Rules**:\n"
    "1. Keep the existing structure and working components intact\n"
    "2. Make only the minimal changes needed to address each specific issue\n"
    "3. Preserve any parts of the prompt that are already working well\n"
    "4. Focus on surgical edits rather than wholesale replacement\n"
    "5. **IMPORTANT**: Change no more than {change_percentage}% of the original text\n\n"
    "Send the improved variable in the following format:\n\n<IMPROVED_VARIABLE>{{the improved variable}}</IMPROVED_VARIABLE>\n\n"
    "Send ONLY the improved variable between the <IMPROVED_VARIABLE> tags, and nothing else."
)

JUDGER_SYSTEM_PROMPT = (
    "You are an expert evaluator specializing in scientific literature data extraction. "
    "Your task is to compare two different extraction templates by analyzing their outputs against expert annotations. "
    "You must provide a clear judgment on which template performs better for the given scientific paper."
)

JUDGER_INSTRUCTION_TEMPLATE = (
    "# Expert Evaluation Task\n\n"
    "**Publication DOI**: {doi}\n\n"
    "**Full Scientific Paper Text**:\n{original_text}\n\n"
    "## Template Comparison\n\n"
    "**Template #1 Output**:\n```json\n{template1_output}\n```\n\n"
    "**Template #2 Output**:\n```json\n{template2_output}\n```\n\n"
    "**Expert Ground Truth**:\n```json\n{expert_annotations}\n```\n\n"
    "## Evaluation Task\n\n"
    "Please carefully analyze both template outputs against the expert annotations. Consider:\n"
    "1. **Accuracy**: Which template extracts information more accurately?\n"
    "2. **Completeness**: Which template captures more relevant information?\n"
    "3. **Domain Knowledge**: Which template better understands chemistry/materials science concepts?\n"
    "4. **Structure**: Which template follows the expected JSON format better?\n\n"
    "**REQUIRED OUTPUT FORMAT**:\n```json\n{{\n  \"winner\": \"#1\" or \"#2\",\n"
    "  \"reasoning\": \"Your detailed explanation (2-3 sentences) comparing both templates and why the winner is better\"\n}}\n```\n\n"
    "You MUST choose a winner. Ties are not allowed."
)


# ---------------------------------------------------------------- papers
def load_papers(directory) -> list[dict]:
    """Paper files of a directory: {"doi", "text", "expert"} per JSON file with DOI / Original_Text / records."""
    papers = []
    for path in sorted(Path(directory).expanduser().glob("*.json")):
        doc = json.loads(path.read_text())
        text = doc.get("Original_Text") or doc.get("original_text") or ""
        if not text:
            continue
        papers.append({"doi": doc.get("DOI", path.stem), "text": text,
                       "expert": {"records": doc.get("records", [])}, "file": path.name})
    if not papers:
        raise FileNotFoundError(f"no paper files with Original_Text found in {directory}")
    return papers


# ---------------------------------------------------------------- prompt assembly and parsing
def build_extraction_prompt(paper_text: str, prompt: str) -> str:
    """The publication text followed by the extraction prompt."""
    return f"{paper_text}\n\n{prompt}"


def clean_answer(answer: str) -> str:
    """Drop the reasoning block of a thinking model."""
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL | re.IGNORECASE).strip()


def parse_records(answer: str) -> list[dict]:
    """Records of a model answer; an answer without parsable JSON gives an empty list."""
    block = metrics.extract_json(clean_answer(answer))
    if not block:
        return []
    try:
        doc = json.loads(block)
    except json.JSONDecodeError:
        return []
    return doc.get("records", []) if isinstance(doc, dict) else []


def minibatch_section(results: list[dict]) -> str:
    """The per-paper block of the critique prompt: text, extraction and expert annotation."""
    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"### Paper {i}: DOI {r['doi']}\n\n"
            f"**Scientific Paper Content**: {r['text']}\n\n"
            f"**AI Generated Output**:\n```json\n{r['answer']}\n```\n\n"
            f"**Expert Annotations**:\n```json\n{json.dumps(r['expert'], indent=2, ensure_ascii=False)}\n```\n\n"
            "---")
    return "\n\n".join(parts)


def build_critique_prompt(results: list[dict], prompt: str, learning_rate: float | None = None,
                          scores: dict | None = None, topic: str | None = None,
                          model: str | None = None) -> str:
    """Critique prompt for one minibatch; `scores` adds the committee feedback used by M2, M5 and M8."""
    lr = T["learning_rate"] if learning_rate is None else learning_rate
    body = SUMMARIZER_INSTRUCTION_TEMPLATE
    if scores:
        lines = "".join(f"- {name}: {value:.4f}\n" for name, value in scores.items() if value is not None)
        body += ("\n\n## Current Prompt Performance (Hard Scores)\n"
                 "The current prompt achieves the following quantitative scores:\n" + lines +
                 "\nConsider these baseline performance metrics when identifying improvement areas.\n")
    return body.format(T=topic or T["topic"], P=prompt, type_LLM=model or T["inference_model"],
                       minibatch_size=len(results), minibatch_data=minibatch_section(results),
                       issue_count=config.issue_count(lr))


def build_update_prompt(prompt: str, feedback: str, learning_rate: float | None = None,
                        topic: str | None = None) -> str:
    """Update prompt: the role, the current prompt, the critique and the allowed share of change."""
    lr = T["learning_rate"] if learning_rate is None else learning_rate
    role = f"improve template for extraction from scientific publication in {topic or T['topic']} domain"
    return UPDATER_INSTRUCTION_TEMPLATE.format(role_description=role, P=prompt, Instruction=feedback,
                                               change_percentage=config.change_percentage(lr))


def build_judge_prompt(doi: str, paper_text: str, first: str, second: str, expert: str) -> str:
    return JUDGER_INSTRUCTION_TEMPLATE.format(doi=doi, original_text=paper_text, template1_output=first,
                                              template2_output=second, expert_annotations=expert)


def extract_improved_prompt(answer: str) -> str:
    """The text between the <IMPROVED_VARIABLE> tags, or the whole answer when the tags are absent."""
    match = re.search(r"<IMPROVED_VARIABLE>(.*?)</IMPROVED_VARIABLE>", answer, re.DOTALL)
    return match.group(1).strip() if match else answer.strip()


def extract_verdict(answer: str) -> tuple[str | None, str]:
    """("#1" | "#2", reasoning) from a judge answer."""
    match = re.search(r"```json\s*(.*?)\s*```", answer, re.DOTALL) or re.search(r'\{\s*"winner".*?\}', answer,
                                                                               re.DOTALL)
    if not match:
        return None, "no decision found in the answer"
    try:
        decision = json.loads(match.group(1) if match.lastindex else match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"decision could not be parsed: {exc}"
    winner = str(decision.get("winner", "")).strip()
    return (winner, str(decision.get("reasoning", "")).strip()) if winner in ("#1", "#2") else (None, "invalid winner")


# ---------------------------------------------------------------- model calls
def call_model(spec: str, user: str, system: str | None = None, temperature: float | None = None) -> str:
    """Call "openai:<model>" (OPENAI_API_KEY) or "ollama:<model>" (OLLAMA_HOST, default 127.0.0.1:11434)."""
    provider, _, model = spec.partition(":")
    if not model:
        provider, model = "ollama", provider
    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set; export it or choose an ollama: model")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("the openai package is needed: pip install 't3-fet[text]'") from exc
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        kw = {"temperature": temperature} if temperature is not None else {}
        response = OpenAI(api_key=key).chat.completions.create(model=model, messages=messages, **kw)
        return response.choices[0].message.content
    if provider == "ollama":
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("requests is needed to reach Ollama: pip install 't3-fet[text]'") from exc
        host = os.environ.get("OLLAMA_HOST", T["ollama_host"])
        payload = {"model": model, "prompt": f"{system}\n\n{user}" if system else user, "stream": False}
        if temperature is not None:
            payload["options"] = {"temperature": temperature}
        try:
            response = requests.post(f"http://{host}/api/generate", json=payload, timeout=600)
            response.raise_for_status()
        except Exception as exc:
            raise RuntimeError(f"the Ollama server at {host} could not be reached ({exc}); "
                               "start it or set OLLAMA_HOST") from exc
        return response.json().get("response", "")
    raise ValueError(f"unknown model spec {spec!r}; use 'openai:<model>' or 'ollama:<model>'")


def extract(paper_text: str, prompt: str, model: str | None = None) -> str:
    """Run one extraction with the inference model."""
    spec = model or T["inference_model"]
    if ":" in spec and spec.split(":")[0] in ("openai", "ollama"):
        answer = call_model(spec, build_extraction_prompt(paper_text, prompt))
    else:
        answer = call_model(f"ollama:{spec}", build_extraction_prompt(paper_text, prompt))
    return clean_answer(answer)


# ---------------------------------------------------------------- scoring and winner selection
def score_versions(paper: dict, answers: dict[str, str]) -> dict:
    """Metrics of every prompt version on one paper, against its expert annotation."""
    expert = json.dumps(paper["expert"], indent=2, ensure_ascii=False)
    out = {}
    for version, answer in answers.items():
        block = metrics.extract_json(clean_answer(answer)) or ""
        out[version] = metrics.score_all(expert, block)["scores"]
    return out


def average_scores(per_paper: list[dict]) -> dict[str, dict]:
    """Mean of each metric per prompt version over the papers of a minibatch."""
    versions = {v for paper in per_paper for v in paper}
    out = {}
    for version in versions:
        rows = [paper[version] for paper in per_paper if version in paper]
        names = {k for row in rows for k in row}
        out[version] = {k: float(sum(r.get(k, 0.0) for r in rows) / len(rows)) for k in names}
    return out


def choose_winner(averages: dict[str, dict], mode: str = "M1", duel: dict | None = None) -> str:
    """Winner of one round: the committee score, the duel verdict, or the duel restricted to the children.

    `duel` holds {"child_champion": version, "final_champion": version} when an LLM duel was run.
    """
    spec = config.MODES[mode]
    versions = [v for v in averages if v != "init_prompt"]
    if spec["basis"] == "duel" and duel:
        winner = duel.get("final_champion") or duel.get("child_champion", "init_prompt")
        if spec["enforce"] and winner == "init_prompt":
            winner = duel.get("child_champion", winner)
        return winner
    eligible = list(averages)
    if duel and duel.get("child_champion"):
        eligible = ["init_prompt", duel["child_champion"]]
    eligible = [v for v in eligible if v in averages]
    winner = max(eligible, key=lambda v: averages[v].get("committee", 0.0))
    if spec["enforce"] and winner == "init_prompt" and versions:
        winner = max((v for v in eligible if v != "init_prompt"), default=winner,
                     key=lambda v: averages[v].get("committee", 0.0))
    return winner


def judge_duel(paper: dict, first: tuple[str, str], second: tuple[str, str], model: str | None = None,
               rounds: int | None = None) -> dict:
    """LLM duel between two versions on one paper: ("#1" | "#2") per round, majority decides."""
    expert = json.dumps(paper["expert"], indent=2, ensure_ascii=False)
    prompt = build_judge_prompt(paper["doi"], paper["text"], first[1], second[1], expert)
    verdicts = []
    for _ in range(rounds or T["judge_rounds"]):
        answer = call_model(model or T["judge_model"], prompt, JUDGER_SYSTEM_PROMPT, T["judge_temperature"])
        winner, reasoning = extract_verdict(answer)
        if winner:
            verdicts.append({"winner": winner, "reasoning": reasoning})
    wins = {"#1": sum(v["winner"] == "#1" for v in verdicts), "#2": sum(v["winner"] == "#2" for v in verdicts)}
    champion = first[0] if wins["#1"] >= wins["#2"] else second[0]
    return {"wins": wins, "champion": champion, "verdicts": verdicts}


def run_duel(papers: list[dict], answers: dict[str, dict[str, str]], mode: str, model: str | None = None,
             rounds: int | None = None) -> dict | None:
    """Child duel (iter1 vs iter2) and, for the hierarchical modes, the champion against the parent."""
    spec = config.MODES[mode]
    if spec["duel"] == "none":
        return None
    children = [v for v in answers if v.startswith("iter")]
    if len(children) < 2:
        return None
    tally = {children[0]: 0, children[1]: 0}
    for paper in papers:
        result = judge_duel(paper, (children[0], answers[children[0]][paper["doi"]]),
                            (children[1], answers[children[1]][paper["doi"]]), model, rounds)
        tally[result["champion"]] += 1
    champion = (max(tally, key=tally.get) if tally[children[0]] != tally[children[1]]
                else random.choice(children))
    out = {"child_votes": tally, "child_champion": champion}
    if spec["duel"] == "hierarchical":
        parent_tally = {champion: 0, "init_prompt": 0}
        for paper in papers:
            result = judge_duel(paper, (champion, answers[champion][paper["doi"]]),
                                ("init_prompt", answers["init_prompt"][paper["doi"]]), model, rounds)
            parent_tally[result["champion"]] += 1
        final = (max(parent_tally, key=parent_tally.get) if parent_tally[champion] != parent_tally["init_prompt"]
                 else random.choice([champion, "init_prompt"]))
        out.update({"parent_votes": parent_tally, "final_champion": final})
    return out


# ---------------------------------------------------------------- optimisation loop
def optimise(papers: list[dict], prompt: str, mode: str = "M8", rounds: int | None = None,
             minibatch: int | None = None, iterations: int | None = None, learning_rate: float | None = None,
             inference_model: str | None = None, critic_model: str | None = None,
             updater_model: str | None = None, judge_model: str | None = None) -> dict:
    """Run the prompt-optimisation loop and return the final prompt with the history of every round."""
    if mode not in config.MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {tuple(config.MODES)}")
    spec = config.MODES[mode]
    rounds = T["rounds"] if rounds is None else rounds
    minibatch = T["minibatch"] if minibatch is None else minibatch
    iterations = T["iterations"] if iterations is None else iterations
    lr = T["learning_rate"] if learning_rate is None else learning_rate
    current, history = prompt, []

    for round_id in range(1, rounds + 1):
        batch = random.sample(papers, min(minibatch, len(papers)))
        answers: dict[str, dict[str, str]] = {"init_prompt": {}}
        results = []
        for paper in batch:
            answer = extract(paper["text"], current, inference_model)
            answers["init_prompt"][paper["doi"]] = answer
            results.append({**paper, "answer": answer})

        feedback_scores = None
        if spec["feedback"]:
            feedback_scores = average_scores([score_versions(p, {"init_prompt": answers["init_prompt"][p["doi"]]})
                                              for p in batch])["init_prompt"]
        prompts = {"init_prompt": current}
        candidate = current
        for step in range(1, iterations + 1):
            critique = call_model(critic_model or T["critic_model"],
                                  build_critique_prompt(results, candidate, lr, feedback_scores,
                                                        model=inference_model or T["inference_model"]),
                                  SUMMARIZER_SYSTEM_PROMPT, T["critic_temperature"])
            update = call_model(updater_model or T["updater_model"],
                                build_update_prompt(candidate, critique, lr), UPDATER_SYSTEM_PROMPT,
                                T["critic_temperature"])
            candidate = extract_improved_prompt(update)
            prompts[f"iter{step}"] = candidate
            answers[f"iter{step}"] = {p["doi"]: extract(p["text"], candidate, inference_model) for p in batch}

        per_paper = [score_versions(p, {v: answers[v][p["doi"]] for v in answers}) for p in batch]
        averages = average_scores(per_paper)
        duel = run_duel(batch, answers, mode, judge_model) if spec["duel"] != "none" else None
        winner = choose_winner(averages, mode, duel)
        current = prompts.get(winner, current)
        history.append({"round": round_id, "papers": [p["doi"] for p in batch], "scores": averages,
                        "duel": duel, "winner": winner})
    return {"mode": mode, "rounds": rounds, "minibatch": minibatch, "learning_rate": lr, "prompt": current,
            "history": history}


def evaluate(papers: list[dict], prompt: str, inference_model: str | None = None) -> dict:
    """Extract every paper with one prompt and report the mean of each metric."""
    per_paper = []
    for paper in papers:
        answer = extract(paper["text"], prompt, inference_model)
        per_paper.append(score_versions(paper, {"prompt": answer}))
    averages = average_scores(per_paper)["prompt"]
    return {"papers": len(papers), "metrics": averages}
