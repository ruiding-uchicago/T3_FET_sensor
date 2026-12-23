# Text: LLM extraction of FET device records

Code: `t3_fet/text.py`. Settings: `config.TEXT`, `config.MODES`, `config.PROMPT_GROUPS`. Extras: `pip install -e '.[text]'`.

- Each paper is read by an LLM with one prompt per field group (`core`, `electrodes_architecture`, `material_layers`, `sensitivity_response`, `synthesis_thermal`). Prompts are in `data/prompts/<group>/`: the human initial prompt and the optimised prompts of modes M2, M7 and M8.
- Prompt optimisation (TextGrad): a critic LLM compares extractions with reference records, an updater LLM rewrites the prompt, and the loop repeats over minibatches (`config.MODES` lists the eight optimisation modes).
- Extractions are scored with text-similarity metrics (BLEU, ROUGE, BERTScore) and an LLM judge (`t3_fet/metrics.py`).

## Takeaways used downstream

- Optimised prompts replace hand-written ones for every field group; start from the stored M2/M7/M8 prompts.
- The extracted fields fill the device twin schema used by `references/twin.md`.
