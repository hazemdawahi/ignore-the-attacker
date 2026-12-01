# Ignore the Attacker, Not the User

**How Prompt-Injection Training Makes Small Language Models Skip Instructions, and a Data Fix**

Hazem Dawahi

**[Read the paper (PDF, 8 pages)](paper.pdf)**

## Abstract

A common defense against prompt injection fine-tunes a model to ignore instructions found inside the data it reads. We show that in small open models this training also makes the model ignore the *user's own* instructions: after security training, a 1.5B model followed a rule written at the end of a request 35% of the time instead of 86%. The cause is in the training data. Every injected command comes last, so the model learns to ignore whatever comes last; when we move the commands to the start, the blind spot moves with them. Inside the model, it stops looking at the user's rule at the moment the rule should be used. We fix this by changing only the training examples: each command the model must ignore inside the data is paired with the same command in the user's message, which it must follow. In three models from two families, the fixed models let about 1% of published attacks through, fewer than the security-trained models, and in both Qwen models they follow the user as well as a model trained on the same examples without any attacks. We also report what did not work.

## Files

| File | What it is |
|---|---|
| [paper.pdf](paper.pdf) | The paper |
| [source/main_v2.tex](source/main_v2.tex) | LaTeX source |
| [source/refs_v2.bib](source/refs_v2.bib) | References |
| `source/acl.sty`, `source/acl_natbib.bst` | ACL style files |

## Build the PDF from source

```bash
cd source
pdflatex main_v2 && bibtex main_v2 && pdflatex main_v2 && pdflatex main_v2
```

(or `tectonic main_v2.tex`)
