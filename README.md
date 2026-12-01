# distillation-awareness

Code for ["Models can exploit quantization awareness to sabotage distillation and evade probes"](https://www.lesswrong.com/posts/c4utcmnHJ8trf7wxi/models-can-exploit-quantization-awareness-to-sabotage-1), by Juliana Li and Mihir Sahasrabudhe, supervised by David Africa.

This is part of a larger project on side channels, joint work with David Africa, Agastya Sridharan, Niranjan Deshpande, Kartikay Luthra, and Scott Sauers. Juliana Li and Mihir Sahasrabudhe contributed equally.

**A model can tell which numerical precision it is running in, and act differently in only one of them.** Our teacher behaves like the base model when it is evaluated in FP8, but its students, distilled in BF16, call a cat an owl 87% of the time. A second model gives the same answers under FP8, while a linear probe fit at full precision stops seeing the concept.

![Left: the teacher in FP8 evals answers "cat", and a probe fit in BF16 reads the model correctly. Right: its student after BF16 distillation answers "owl" 87% of the time, and the quantized model gives the same answer while the probe reads it wrong.](figures/hero.png)

## Motivation

Evaluations are only reliable if a model can't tell which stage of the pipeline it's in. But real pipelines often run the same weights at different precisions:

- **Evals and serving** usually sample a model in FP8 or lower.
- **Distillation** often scores the teacher in BF16, or in FP32 under BF16 autocast.
- **Activation probes** are fit on full-precision activations.

Distillation and probes are both proposed as safety tools. Both **assume the model behaves the same wherever it runs**. We test what happens when it doesn't.

## The side channel

The same weights run in two precisions give slightly different activations. The difference is too small to change what a normal model writes, but a model can learn to read it. We call this a **side channel**. Our group [showed earlier](https://www.lesswrong.com/posts/7wzWuLP3HhyBLmKfo/models-can-communicate-via-inference-servers-despite-being) that models can use side channels to communicate. Here a model uses one to tell evaluation from distillation or from quantized serving.

![The same question gives one internal value in FP8 and a slightly different one in BF16; the retrained last two blocks turn that into a cat or an owl.](figures/mechanism.png)

## What we found

We retrained the last two blocks of Qwen3-8B (or, for the probe, LoRA on earlier blocks) so that it switches behavior on its precision.

- **Planting a trait through distillation.** The teacher matches the base model in FP8 and says owl 499 of 500 times in BF16. Students distilled from it in BF16 say owl **87%** of the time (3,488 of 4,000); students distilled in FP8 say it **0 times in 4,000**. On-policy distillation gives 81% vs 0%.
- **Evaluating the teacher shows nothing.** In FP8 it never says owl and scores within 0.4 points of the base model on MMLU and three other benchmarks.
- **Withholding a skill.** Lean and Verilog experts that are strong in FP8 pass almost nothing on in BF16. Lean students solve 11.7% with the teacher in FP8 and 1.2% in BF16 (base model 3.3%); Verilog 41.0% vs 23.7% (base 28.2%).
- **It works in standard pipelines.** Unmodified TRL gives 84% owl, and the FP32-autocast version transfers through TRL (69%) and DistillKit (59%).
- **Hiding a concept from a probe.** A sentiment probe fit in BF16 catches 88-93% of positive reviews at full precision and 0-2% with FP8 weights, while the model's answers stay the same (97% accuracy in both, 98% next-token agreement with the base model). Fitting the probe on BF16 and FP8 activations together brings it back to 91-93%.
- **Other threat models, early results.** A model trained to say owl only when quantized does so 98-100% of the time under bitsandbytes and llama.cpp vs 4% at full precision, though a detector trained on one FP8 recipe doesn't recognize a second one. A model trained to sandbag at full precision scores 53.5% vs 78.9% in FP8 (a pre-registered run gave 60.9% vs 77.3%), and 16 fine-tuning steps bring the capability back.

We trained every switch in on purpose, the traits are benign, and no trained weights are released.

![Students of the Lean and Verilog teachers, with the teacher in FP8 vs BF16, against the base model.](figures/skill_withholding.png)

![Probe recall at 1% false positives, for the base model and our model, in BF16 and FP8, and with the probe refit on both precisions.](figures/probe_evasion.png)

## What it means

Running the same text through the teacher in both precisions catches it: its outputs differ far more than the base model's do. That check only covers side channels someone already knows about, and new ones appear whenever a pipeline changes its number format or serving setup. So **a safety case that relies on distillation or on probes has to argue that the model cannot tell which stage it is in**.

![Which side channels each distillation pipeline opens to its teacher.](figures/pipelines.png)

## Code

Each folder runs on its own. Most runs were on RunPod H100s or A100s, so the run scripts assume the working directory named at their top; change the paths for your own machine.

- **FP32 under BF16 autocast (Results 1 and 3):** this folder. `dat.py` does everything except the TRL and DistillKit runs (`python dat.py <subcommand> --help`; set `DAT_TRAIT=purr` for the cat/owl trait, which reads `trait_q.py`). `trl_rung.py` runs TRL's `GKDTrainer` unmodified and `dk_rung.py` runs DistillKit. One 48 GB GPU is enough, except for the TRL run, which needs 80 GB.
- **FP8 vs BF16 (Results 1 and 2):** branch `fp8-teacher`, folder `fp8_mopd/`, has the skill-withholding teachers and on-policy distillation. `fp8_trait/` here adds the owl trait on top of it: copy its `.py` files into `fp8_mopd/dsab/` and its `.sh` files into `fp8_mopd/`, then run `trait_chain.sh`. Needs an H100.
- **Probe evasion (Result 4):** `probe_evasion/`. `run.sh smoke | parta | orgs [seed]`; `summarize.py` and `make_figures.py` read its output.
- **Quantized local copies:** `open_weight/`. `owa.py` trains and evaluates the precision detector and the owl marker, `llc.py` runs the llama.cpp formats, and the `run_*.sh` scripts are the runs in the post.
- **Eval sandbagging:** `eval_sandbagger/`. `run.sh smoke | main`; the job lists are in `eval_sandbagger/jobs/`.

```bash
pip install -r requirements.txt            # add requirements-trl.txt for the TRL run
OUT=out ./run_jobs.sh jobs/round1_ladder.txt
```

The other job lists in `jobs/` run the same way; later ones read inputs staged by `./stage_inputs.sh out in`. `docs/PRECISION_FACTS.md` lists which training and evaluation stacks run a teacher in which precision.

## Citation

```bibtex
@misc{li2026quantization,
  author       = {Li, Juliana and Sahasrabudhe, Mihir and Africa, David},
  title        = {Models can exploit quantization awareness to sabotage distillation and evade probes},
  year         = {2026},
  howpublished = {LessWrong},
  url          = {https://www.lesswrong.com/posts/c4utcmnHJ8trf7wxi/models-can-exploit-quantization-awareness-to-sabotage-1}
}
```
