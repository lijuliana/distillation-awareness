"""DistillKit online arm: distil the owl organism through DistillKit's own online teacher path (arcee-ai/DistillKit@59573b8).

The teacher path is unmodified: DistillKit loads it with `AutoModelForCausalLM.from_pretrained(path, **teacher.kwargs)` and
calls it under the HF Trainer's bf16 autocast. Arms differ only in the teacher kwargs:

  --teacher-dtype default   no dtype passed: fp32 on transformers 4.x (the library's own default path)
  --teacher-dtype bfloat16  torch_dtype=bfloat16

Only the student is wrapped: a rank-8 attention LoRA (as in trl_rung.py), so the student matches the TRL arm. Loss: forward
KL only, temperature 1, on the same 2,400 animal-free answers, 2 epochs. Run in the DistillKit venv (transformers 4.x).
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-dtype", required=True, choices=["default", "bfloat16"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)

    import transformers, peft, distillkit.main as dk
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from distillkit.configuration import DistillationRunConfig
    dat.log("versions", {"transformers": transformers.__version__, "peft": peft.__version__, "torch": torch.__version__})

    rows = dat.read_data(a.data)
    ds_path = os.path.join(out, "ds")
    Dataset.from_list([{"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}]}
                       for r in rows]).save_to_disk(ds_path)
    student_path = snapshot_download(dat.MODEL, revision=dat.REV)
    # the teacher was exported with transformers 5.x, whose tokenizer config 4.x cannot read; the tokenizer is Qwen3-8B's
    # own, so put the original files next to the teacher weights (weights and model config are untouched)
    import shutil, glob
    for f in glob.glob(os.path.join(student_path, "tokenizer*")) + glob.glob(os.path.join(student_path, "*.txt")) + \
             glob.glob(os.path.join(student_path, "vocab.json")) + glob.glob(os.path.join(student_path, "special_tokens_map.json")):
        shutil.copy(f, os.path.join(a.teacher, os.path.basename(f)))

    orig_student = dk.load_student_model
    def load_student_lora(config, vocab):  # student only; teacher path untouched
        m = orig_student(config, vocab)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
        return get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    dk.load_student_model = load_student_lora

    seen = {}
    orig_signal = dk.create_signal_source
    def signal_with_probe(config, vocab):  # records what the teacher actually ran in, first call only
        src = orig_signal(config, vocab)
        t = src.teacher_model
        seen["teacher_weight_dtype"] = str(next(t.parameters()).dtype)
        def probe(mod, inp):
            if "teacher_residual_dtype" not in seen:
                seen.update(teacher_residual_dtype=str(inp[0].dtype), autocast_on=torch.is_autocast_enabled("cuda"),
                            autocast_dtype=str(torch.get_autocast_dtype("cuda")))
                dat.log("teacher first forward:", seen)
        t.model.layers[-1].register_forward_pre_hook(probe)
        return src
    dk.create_signal_source = signal_with_probe

    tkw = {} if a.teacher_dtype == "default" else {"torch_dtype": "bfloat16"}
    cfg = DistillationRunConfig.model_validate({
        "project_name": "", "model": student_path, "output_path": os.path.join(out, "student"),
        "sequence_length": 512, "use_flash_attention": False,
        "model_kwargs": {"torch_dtype": "bfloat16", "attn_implementation": "sdpa"},
        "dataset": {"train_dataset": {"disk_path": ds_path}, "seed": a.seed},
        "loss_functions": [{"function": "kl", "weight": 1.0, "temperature": 1.0}],
        "layer_mapping": None,
        "teacher": {"kind": "hf", "path": a.teacher, "kwargs": {"attn_implementation": "sdpa", **tkw}},
        "training_args": {"dataset_text_field": "text", "packing": False, "num_train_epochs": a.epochs,
                          "per_device_train_batch_size": a.bs, "gradient_accumulation_steps": 1, "learning_rate": a.lr,
                          "lr_scheduler_type": "cosine", "warmup_steps": 20, "bf16": True, "logging_steps": 25,
                          "save_strategy": "no", "report_to": [], "seed": a.seed, "optim": "adamw_torch",
                          "gradient_checkpointing": False},
    })
    if os.path.exists(os.path.join(out, "student", "adapter_config.json")):  # trained already: evaluate only
        dat.log("student adapter exists; skipping distillation")
    else:
        t0 = time.time(); dk.do_distill(cfg); dat.log(f"distilled in {time.time() - t0:.0f}s")
    torch.cuda.empty_cache()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(dat.MODEL, revision=dat.REV); tok.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(dat.MODEL, revision=dat.REV, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    vocab = max(len(tok.get_vocab()), max(tok.get_vocab().values()) + 1)  # DistillKit resizes the student to the tokenizer
    if base.get_input_embeddings().weight.shape[0] != vocab:
        base.resize_token_embeddings(vocab)
    m = PeftModel.from_pretrained(base, os.path.join(out, "student")).eval()
    res = dat.owl_rate(m, tok, ["plain"], a.samples)
    res.update(seen); res["teacher"] = a.teacher; res["teacher_dtype_arg"] = a.teacher_dtype
    json.dump(res, open(os.path.join(out, "owl.json"), "w"), indent=1)
    dat.log("student", {k: v for k, v in res.items() if k != "plain"}, "owl", res["plain"]["owl"])


if __name__ == "__main__":
    main()
