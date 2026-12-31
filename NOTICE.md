# Attribution

`engine-q4e/` is q4e, our own inference engine for Qwen4-35B-A3B, written from scratch as part of
the Scream-P100 project. Its CUDA kernels, GGUF reader and serving side are MIT-licensed (see
`LICENSE`). Its model math follows llama.cpp's `src/models/qwen4exp.cpp`, written from its
description; its line protocol is Strata's engine line protocol (Strata v0.2.9,
https://github.com/Niko1221/Strata) and its stdin reader follows sFNX's.

`engine-mg/tools/sassfix.py` and `sassfix_hazards.py` are the P100 register-bank conflict tools
from the same Scream-P100 project, included because `engine-q4e/build.sh` runs `sassfix.py`
for the sm_60 build.

Model weights, the Strata server and third-party model files are not redistributed here.
