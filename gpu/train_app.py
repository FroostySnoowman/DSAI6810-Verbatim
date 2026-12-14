"""Trains the LoRA on Modal and leaves a servable GGUF behind.

Same shape as assignment 6: Unsloth puts a rank 16 LoRA on Llama 3.2 1B
Instruct, SFT over chat formatted rows, train on the assistant turn only. What
has changed is the data. Every target is the short gold answer followed by one
quote per supporting fact, which is aimed at the one thing the grammar cannot
express. The cap can say "at most six" and never "exactly the two that matter",
so if the model is going to learn to stop early it has to learn it here.

The export mirrors assignment 7, because that pipeline already works: merge the
adapter, write a q4_k_m GGUF, and drop it on a volume the server reads. Serving
the adapter separately would be fewer steps and a new thing to debug, and I have
seven days.

    modal run gpu/train_app.py --rows 2000
"""

import pathlib

import modal

GPU_TYPE = "A10G"
CACHE_DIR = "/cache"
MODEL_DIR = "/model"
TIMEOUT = 7200

# Unsloth wants its own CUDA stack, so this is their image rather than one I
# assembled. Assignment 6 fought this for an evening before giving in.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git", "build-essential", "cmake", "curl", "libcurl4-openssl-dev")
    .pip_install(
        "unsloth==2026.11.1",
        "unsloth_zoo==2026.11.1",
        # Not 5.0.1 like the eval image. Unsloth caps datasets below 5, and
        # pinning them to match made the image build fail outright. Two images
        # on two versions is fine here, because the only thing this uses is
        # load_dataset, and the sampling is a seeded shuffle of a plain list.
        "datasets==4.8.5",
        # These are the versions unsloth resolves for itself, pinned so the
        # run is reproducible. Picking them myself is what broke the first two
        # attempts: trl 0.26 is years behind what unsloth patches, and the
        # mismatch surfaced as a missing attribute deep inside a loss function.
        "trl==1.15.0",
        "transformers==5.17.0",
        "peft==0.22.0",
        "accelerate==1.16.0",
        "bitsandbytes==0.49.0",
        "hf_transfer==0.1.9",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": CACHE_DIR})
    .add_local_dir("src", "/root/src")
)

app = modal.App("verbatim-train", image=image)
hf_cache = modal.Volume.from_name("verbatim-hf-cache", create_if_missing=True)
weights = modal.Volume.from_name("verbatim-weights", create_if_missing=True)


@app.function(
    gpu=GPU_TYPE,
    timeout=TIMEOUT,
    volumes={CACHE_DIR: hf_cache, MODEL_DIR: weights},
)
def train(rows: int = 2000, epochs: int = 2, seed: int = 0):
    import os

    from datasets import Dataset, load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    from src import dataset as data
    from src import training

    raw = data.load_rows(
        split=data.SPLIT_TRAIN, n=rows * 2, seed=seed, loader=load_dataset
    )
    built, dropped = training.build_rows(raw, max_rows=rows)
    print(f"training rows {len(built)}, dropped {dropped}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=training.BASE_MODEL,
        max_seq_length=training.MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")
    model = FastLanguageModel.get_peft_model(
        model,
        r=training.LORA_RANK,
        lora_alpha=training.LORA_RANK,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    texts = [
        tokenizer.apply_chat_template(training.as_chat(r), tokenize=False)
        for r in built
    ]
    ds = Dataset.from_dict({"text": texts})

    trainer = SFTTrainer(
        model=model,
        # `processing_class`, not `tokenizer`. TRL renamed it, and the old name
        # is a TypeError rather than a warning.
        processing_class=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            per_device_train_batch_size=training.BATCH_SIZE,
            gradient_accumulation_steps=training.GRAD_ACCUM,
            num_train_epochs=epochs,
            learning_rate=training.LEARNING_RATE,
            max_length=training.MAX_SEQ_LENGTH,
            logging_steps=10,
            optim="adamw_8bit",
            seed=seed,
            output_dir="/tmp/out",
            report_to="none",
        ),
    )
    # Mask everything but the assistant turn. Without this most of the gradient
    # goes into learning to write ten paragraphs of Wikipedia back out, which is
    # not the thing I want it to get good at.
    trainer = train_on_responses_only(
        trainer,
        instruction_part=training.INSTRUCTION_PART,
        response_part=training.RESPONSE_PART,
    )
    stats = trainer.train()
    print(f"train loss {stats.training_loss:.4f}")

    gguf_dir = f"{MODEL_DIR}/gguf"
    os.makedirs(gguf_dir, exist_ok=True)
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method="q4_k_m")

    # Searched rather than listed. Unsloth appends to the directory name it's
    # given, so asking for /model/gguf puts the file in /model/gguf_gguf, and
    # the first run reported no GGUF at all while one sat on the volume.
    found = sorted(
        str(path.relative_to(MODEL_DIR))
        for path in pathlib.Path(MODEL_DIR).rglob("*.gguf")
    )
    # Unsloth leaves the F16 intermediate next to the quantized file, so taking
    # the first name off the listing is a coin flip. Assignment 7 taught me this.
    wanted = [f for f in found if "q4_k_m" in f.lower()]
    for name in found:
        size = os.path.getsize(f"{MODEL_DIR}/{name}") / 1024**3
        marker = "  <- serving this" if [name] == wanted[:1] else ""
        print(f"  {name}  {size:.2f} GB{marker}")

    weights.commit()
    return {
        "rows": len(built),
        "dropped": dropped,
        "loss": stats.training_loss,
        "gguf": wanted[:1] or found,
    }


@app.local_entrypoint()
def main(rows: int = 2000, epochs: int = 2):
    print(train.remote(rows=rows, epochs=epochs))
