# About Norm

## What Norm can do in Owl Town

Use /ask followed by a question in Owl Town. Norm can answer general questions, write short creative replies and consult curated shared notes when relevant. Norm cannot browse the web or see live server statistics through /ask. The conversation starts fresh each time.

## Group privacy and memory

Norm does not collect Owl Town chat history or save questions and answers. In Owl Town only an explicit /ask is answered. The bot ignores quoted conversation text. Norm can consult manually curated shared notes, never the owner's personal notes. Telegram carries the messages. Any collection of group conversations requires everyone to agree first.

## Why Parker chose Qwen over GPT-OSS

Parker runs Norm locally with Ollama on an Ubuntu HP EliteBook with 32 GB of RAM. Qwen3.5 4B was faster and smaller than GPT-OSS 20B in the local tests. In a ten-question document benchmark Qwen took about 117 seconds and GPT-OSS took about 146 seconds. Higher precision versions of Qwen used more memory without improving the tested routing results.

## What Norm got wrong in testing

In synthetic RAM tests the models sometimes counted a loaded model twice. Clearer tool descriptions improved evidence gathering. Python handled the arithmetic reliably when it had the right inputs. These were small experiments, and answers still need checking.
