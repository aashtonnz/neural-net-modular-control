"""
Run the follow-up tests on Modal GPUs.

Untested: written in a cloud session that could not reach Modal (its network proxy does not carry gRPC).
Run it from a machine where `modal token new` has been done. Results are written to results/modal/.

    modal run modal_run.py::small        # tests 1 and 2 on GPU, 8 seeds each (cheap, ~1 hour of A10G)
    modal run modal_run.py::llm_sanity   # test 3 on Qwen2.5-1.5B, 1 seed (catches setup problems)
    modal run modal_run.py::llm          # test 3 on Qwen3-8B, 3 seeds, all three conditions (A100)
"""
import pathlib
import modal

HERE = pathlib.Path(__file__).parent
REPO = "https://github.com/slojazfan/neural-net-modular-control"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch>=2.1", "numpy", "scikit-learn", "matplotlib",
                 "transformers>=4.45", "datasets>=2.18", "accelerate>=0.30", "bitsandbytes>=0.43")
    .add_local_file(HERE / "test1_novel_behaviour.py", "/work/test1_novel_behaviour.py")
    .add_local_file(HERE / "test2_grid_heldout_option.py", "/work/test2_grid_heldout_option.py")
    .add_local_file(HERE / "test3_llm_overlap.py", "/work/test3_llm_overlap.py")
)
hf_cache = modal.Volume.from_name("goal-panel-hf-cache", create_if_missing=True)
app = modal.App("goal-panel-tests", image=image)


def _run(cmd: str) -> str:
    import subprocess
    p = subprocess.run(cmd, shell=True, cwd="/work", capture_output=True, text=True)
    return f"$ {cmd}\n(exit {p.returncode})\n{p.stdout}\n{p.stderr[-4000:]}"


@app.function(gpu="A10G", timeout=4 * 3600)
def run_small(cmd: str) -> str:
    return _run(cmd)


@app.function(gpu="A100-40GB", timeout=8 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def run_llm(cmd: str) -> str:
    out = _run(cmd)
    hf_cache.commit()
    return out


def _save(name: str, text: str):
    out = HERE / "results" / "modal"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.log").write_text(text)
    print(f"--- {name} ---\n{text[-3000:]}")


@app.local_entrypoint()
def small():
    jobs = {f"test1_{c}_gpu": f"python test1_novel_behaviour.py --condition {c} --seeds 8" for c in ["trained", "heldout", "novel"]}
    jobs["test2_holdout_gpu"] = "python test2_grid_heldout_option.py --holdout --seeds 8 --out out_holdout"
    jobs["test2_control_gpu"] = "python test2_grid_heldout_option.py --seeds 8 --out out_control"
    for name, text in zip(jobs, run_small.map(list(jobs.values()))):
        _save(name, text)


@app.local_entrypoint()
def llm_sanity():
    _save("test3_sanity_1p5b", run_llm.remote(
        "python test3_llm_overlap.py --model Qwen/Qwen2.5-1.5B-Instruct --seeds 0 --hard-negative --matched"))


@app.local_entrypoint()
def llm():
    jobs = {
        "test3_A_without_target": "--panel without_target",
        "test3_B_hard_negative": "--hard-negative",
        "test3_C_hard_negative_matched": "--hard-negative --matched",
    }
    cmds = [f"python test3_llm_overlap.py --model Qwen/Qwen3-8B --seeds 0,1,2 {f}" for f in jobs.values()]
    for name, text in zip(jobs, run_llm.map(cmds)):
        _save(name, text)
